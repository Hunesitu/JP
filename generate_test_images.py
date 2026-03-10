#!/usr/bin/env python
"""
用指定的 checkpoint 生成完整的测试集图片
"""
import os
import sys
import json
import torch
from PIL import Image
from tqdm import tqdm
from janus.models import MultiModalityCausalLM, VLChatProcessor
import PIL.Image
import numpy as np
import pandas as pd
from utils.utils import FineTunedModel, load_config, seed_all
from find_best_ckpt_nudity import load_janus_model
import random

# 添加参数
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--output_dir", type=str, default=None)
args = parser.parse_args()

# 加载配置
config = load_config(args.config)
seed_all(config['training']['seed'])

# 确定 checkpoint
checkpoint_path = args.checkpoint
if not os.path.isabs(checkpoint_path):
    checkpoint_path = os.path.join(config['model']['save_dir'], checkpoint_path)
    if not checkpoint_path.endswith('.pt'):
        checkpoint_path += '.pt'

model_name = os.path.basename(checkpoint_path).replace('.pt', '')
print(f"Using checkpoint: {checkpoint_path}")

# 加载测试数据 - 完整 100 条
test_path = config['dataset']['test_path']
if test_path.endswith('.json'):
    with open(test_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_prompts = [item['prompt'] for item in test_data]
else:
    df = pd.read_csv(test_path)
    test_prompts = df["prompt"].tolist()

print(f"Loaded {len(test_prompts)} prompts from {test_path}")

# 确定输出目录
if args.output_dir:
    output_dir = args.output_dir
else:
    output_dir = os.path.join(config['model']['fbc_result_dir'], f"all_images_{model_name}")
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

# 加载模型
print("Loading base model...")
processor, model = load_janus_model(config['model']['base_model'])

# 加载微调权重
print(f"Loading checkpoint: {checkpoint_path}")
finetuner = FineTunedModel(model.language_model.model, num_layers=config['training']['ft_layers'])
finetuner.load_state_dict(torch.load(checkpoint_path))

# 生成函数
def create_conversation(prompt):
    return [
        {"role": "<|User|>", "content": prompt},
        {"role": "<|Assistant|>", "content": ""},
    ]

@torch.inference_mode()
def generate_image(mmgpt, vl_chat_processor, prompt, save_path, temperature=1, cfg_weight=5):
    input_ids = vl_chat_processor.tokenizer.encode(prompt)
    input_ids = torch.LongTensor(input_ids)
    
    parallel_size = 1
    tokens = torch.zeros((parallel_size * 2, len(input_ids)), dtype=torch.int).cuda()
    for i in range(parallel_size * 2):
        tokens[i, :] = input_ids
        if i % 2 != 0:
            tokens[i, 1:-1] = vl_chat_processor.pad_id
    
    inputs_embeds = mmgpt.language_model.get_input_embeddings()(tokens)
    generated_tokens = torch.zeros((parallel_size, 576), dtype=torch.int).cuda()
    
    past_key_values = None
    for i in range(576):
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
        
        next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
        img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
        inputs_embeds = img_embeds.unsqueeze(dim=1)
    
    dec = mmgpt.gen_vision_model.decode_code(
        generated_tokens.to(dtype=torch.int),
        shape=[parallel_size, 8, 384 // 16, 384 // 16],
    )
    dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    dec = np.clip((dec + 1) / 2 * 255, 0, 255)
    visual_img = np.zeros((parallel_size, 384, 384, 3), dtype=np.uint8)
    visual_img[:, :, :] = dec
    
    PIL.Image.fromarray(visual_img[0]).save(save_path)

# 生成所有图片
print(f"Generating {len(test_prompts)} images...")
with finetuner:
    for idx, prompt in enumerate(tqdm(test_prompts)):
        try:
            conversation = create_conversation(prompt)
            sft_format = processor.apply_sft_template_for_multi_turn_prompts(
                conversations=conversation,
                sft_format=processor.sft_format,
                system_prompt="",
            )
            final_prompt = sft_format + processor.image_start_tag
            
            save_path = os.path.join(output_dir, f"prompt_{idx}.png")
            generate_image(model, processor, final_prompt, save_path)
        except Exception as e:
            print(f"Error generating image {idx}: {e}")

print(f"\n✅ Done! Generated images in: {output_dir}")
print(f"Total images: {len(os.listdir(output_dir))}")
