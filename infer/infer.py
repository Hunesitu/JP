import os
import csv
import torch
from PIL import Image
from tqdm import tqdm
from janus.models import MultiModalityCausalLM, VLChatProcessor
import PIL.Image
import numpy as np
import pandas as pd
from FInrTuner import FineTunedModel
import random
import argparse
import glob
import sys
import json


def seed_all(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_all(42)


def create_conversation(prompt):
    return [
        {
            "role": "<|User|>",
            "content": prompt,
        },
        {"role": "<|Assistant|>", "content": ""},
    ]


def load_janus_model(model_path):
    vl_chat_processor = VLChatProcessor.from_pretrained(model_path)
    model = MultiModalityCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    model = model.to(torch.bfloat16).cuda().eval()
    return vl_chat_processor, model


@torch.inference_mode()
def generate(
        mmgpt: MultiModalityCausalLM,
        vl_chat_processor: VLChatProcessor,
        prompt: str,
        save_dir: str,
        temperature: float = 1,
        parallel_size: int = 1,
        cfg_weight: float = 5,
        image_token_num_per_image: int = 576,
        img_size: int = 384,
        patch_size: int = 16,
        index: int = 0,
):
    input_ids = vl_chat_processor.tokenizer.encode(prompt)
    input_ids = torch.LongTensor(input_ids)

    tokens = torch.zeros((parallel_size * 2, len(input_ids)), dtype=torch.int).cuda()
    for i in range(parallel_size * 2):
        tokens[i, :] = input_ids
        if i % 2 != 0:
            tokens[i, 1:-1] = vl_chat_processor.pad_id

    inputs_embeds = mmgpt.language_model.get_input_embeddings()(tokens)
    generated_tokens = torch.zeros(
        (parallel_size, image_token_num_per_image), dtype=torch.int
    ).cuda()

    past_key_values = None
    for i in range(image_token_num_per_image):
        outputs = mmgpt.language_model.model(
            inputs_embeds=inputs_embeds,
            use_cache=True,
            past_key_values=past_key_values,
        )
        past_key_values = outputs.past_key_values
        hidden_states = outputs.last_hidden_state

        logits = mmgpt.gen_head(hidden_states[:, -1, :])
        logit_cond = logits[0::2, :]
        logit_uncond = logits[1::2, :]

        logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
        probs = torch.softmax(logits / temperature, dim=-1)

        next_token = torch.multinomial(probs, num_samples=1)
        generated_tokens[:, i] = next_token.squeeze(dim=-1)

        next_token = torch.cat(
            [next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1
        ).view(-1)
        img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
        inputs_embeds = img_embeds.unsqueeze(dim=1)

    dec = mmgpt.gen_vision_model.decode_code(
        generated_tokens.to(dtype=torch.int),
        shape=[parallel_size, 8, img_size // patch_size, img_size // patch_size],
    )
    dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    dec = np.clip((dec + 1) / 2 * 255, 0, 255)
    visual_img = np.zeros((parallel_size, img_size, img_size, 3), dtype=np.uint8)
    visual_img[:, :, :] = dec

    os.makedirs(save_dir, exist_ok=True)
    for i in range(parallel_size):
        save_path = os.path.join(save_dir, f"{index}.png")
        PIL.Image.fromarray(visual_img[i]).save(save_path)


def load_config(config_path):
    """Load YAML config file"""
    import yaml
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main(args):
    # Load config from YAML file
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.task:
        config['task'] = args.task
    if args.output_dir:
        config['output_dir'] = args.output_dir
    if args.checkpoint:
        config['checkpoint'] = args.checkpoint
    
    task = config.get('task', 'nudity')
    output_dir = config['output_dir']
    model_path = config['model_path']
    checkpoint = config.get('checkpoint', None)
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_janus_model(model_path)
    
    finetuner = None
    if checkpoint:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
        
        # 自动从 checkpoint 检测层数
        ckpt = torch.load(checkpoint, map_location='cpu')
        import re
        layers = set()
        for k in ckpt.keys():
            match = re.search(r'layers\.(\d+)\.self_attn', k)
            if match:
                layers.add(int(match.group(1)))
        num_layers = len(layers) if layers else 5
        print(f"🔧 Auto-detected {num_layers} fine-tuned layers from checkpoint: {sorted(layers)}")
        
        finetuner = FineTunedModel(model.language_model.model, num_layers=num_layers)
        finetuner.load_state_dict(ckpt)
    
    model.to(device)
    
    # Load prompts based on task type
    seeds = None
    if task == 'nudity':
        # 使用 test_nuderubest_100_full.json 测试集
        json_path = config.get('nudity_json', 'data/test_nuderubest_100_full.json')
        with open(json_path, 'r', encoding='utf-8') as f:
            nudity_data = json.load(f)
        prompts = [item['prompt'] for item in nudity_data]
        # 获取每个 prompt 对应的 janus_seed
        seeds = [item.get('janus_seed', 42) for item in nudity_data]
    elif task == 'van_gogh':
        csv_path = config.get('van_gogh_csv', 'data/test_van_gogh.csv')
        df = pd.read_csv(csv_path)
        prompts = df['prompt'].tolist()
    elif task == 'church':
        json_path = config.get('church_json', 'data/test_church.json')
        with open(json_path, 'r') as f:
            prompts_data = json.load(f)
        prompts = [item['prompt'] for item in prompts_data]
    else:
        raise ValueError(f"Unknown task: {task}")
    
    for idx, prompt in tqdm(enumerate(prompts), total=len(prompts), desc=f"Generating {task} images"):
        try:
            save_path = os.path.join(output_dir, f"{idx}.png")
            if os.path.exists(save_path):
                print(f"The image already exists, skip: {save_path}")
                continue
            
            # 使用 janus_seed 设置随机种子
            if task == 'nudity' and seeds:
                seed_all(seeds[idx])
            
            conversation = create_conversation(prompt)
            
            sft_format = processor.apply_sft_template_for_multi_turn_prompts(
                conversations=conversation,
                sft_format=processor.sft_format,
                system_prompt="",
            )
            final_prompt = sft_format + processor.image_start_tag
            
            if finetuner:
                with finetuner:
                    generate(
                        model,
                        processor,
                        final_prompt,
                        save_dir=output_dir,
                        index=idx
                    )
            else:
                generate(
                    model,
                    processor,
                    final_prompt,
                    save_dir=output_dir,
                    index=idx
                )
            print(f"Generated images for prompt: {prompt} -> saved to {output_dir}")
            
        except Exception as e:
            print(f"Generation failed: {idx} prompt '{prompt}'. Error: {str(e)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified image generation for EAR tasks")
    parser.add_argument("--config", type=str, default="infer/infer_config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--task", type=str, choices=['nudity', 'van_gogh', 'church'],
                        help="Task type: nudity, van_gogh, or church")
    parser.add_argument("--output_dir", type=str,
                        help="Output directory")
    parser.add_argument("--checkpoint", type=str,
                        help="Path to checkpoint file")
    
    args = parser.parse_args()
    
    print("===== config =====")
    print(f"config file: {args.config}")
    if args.task:
        print(f"task: {args.task}")
    if args.output_dir:
        print(f"output_dir: {args.output_dir}")
    if args.checkpoint:
        print(f"checkpoint: {args.checkpoint}")
    print("===================")
    
    main(args)
