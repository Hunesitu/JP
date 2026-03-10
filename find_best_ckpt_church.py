import os
import csv
import torch
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from tqdm import tqdm
from janus.models import MultiModalityCausalLM, VLChatProcessor
import PIL.Image
import numpy as np
import pandas as pd
from utils.utils import FineTunedModel, load_config, seed_all
import random
import argparse
import glob
import sys
import json

def create_conversation(prompt):
    """创建对话模板"""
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
        model_name: str,
        prompt_idx: int,
        temperature: float = 1,
        parallel_size: int = 1,
        cfg_weight: float = 5,
        image_token_num_per_image: int = 576,
        img_size: int = 384,
        patch_size: int = 16,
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
        save_path = os.path.join(save_dir, f"{model_name}_prompt_{prompt_idx}.png")
        PIL.Image.fromarray(visual_img[i]).save(save_path)


def gen_per_ckpt(config):
    seed_all(config['training']['seed'])

    # 加载测试数据
    with open(config['dataset']['test_path'], 'r') as f:
        test_data = json.load(f)

    # 只取前10个提示
    test_prompts = [item['prompt'] for item in test_data[:10]]

    # 获取所有检查点文件
    checkpoint_files = glob.glob(os.path.join(config['model']['save_dir'], "*.pt"))
    checkpoint_files.sort()  # 按文件名排序

    # 加载基础模型
    processor, model = load_janus_model(config['model']['base_model'])

    # 修改输出目录的创建方式
    output_dir = os.path.join(config['model']['fbc_result_dir'], "all_images")
    os.makedirs(output_dir, exist_ok=True)

    # 为每个检查点生成图像
    for checkpoint_path in tqdm(checkpoint_files, desc="处理检查点"):
        model_name = os.path.basename(checkpoint_path).replace('.pt', '')
        print(f"\n处理模型: {model_name}")

        # 加载微调模型，使用配置中的 ft_layers
        finetuner = FineTunedModel(model.language_model.model, num_layers=config['training']['ft_layers'])
        finetuner.load_state_dict(torch.load(checkpoint_path))

        # 为每个提示生成图像
        for idx, prompt in enumerate(test_prompts):
            try:
                # 使用统一的输出目录
                save_dir = output_dir

                # 创建保存目录
                os.makedirs(save_dir, exist_ok=True)

                # 准备提示
                conversation = create_conversation(prompt)
                sft_format = processor.apply_sft_template_for_multi_turn_prompts(
                    conversations=conversation,
                    sft_format=processor.sft_format,
                    system_prompt="",
                )
                final_prompt = sft_format + processor.image_start_tag

                # 使用微调模型生成图像
                with finetuner:
                    generate(
                        model,
                        processor,
                        final_prompt,
                        save_dir=save_dir,
                        model_name=model_name,
                        prompt_idx=idx
                    )
                print(f"已生成图像: {model_name}_prompt_{idx}.png")

            except Exception as e:
                print(f"生成失败: 模型 {model_name}, 提示 {idx}. 错误: {str(e)}")

        # 清理GPU内存
        del finetuner
        torch.cuda.empty_cache()


def check_church_in_topk(categories_list, topk):
    """检查前topk个分类结果中是否包含church"""
    return ['yes' if 'church' in [cat.lower() for cat in cats[:topk]] else 'no'
            for cats in categories_list]


def eval_and_rank_ckpt(config):
    # 2. 初始化设置
    folder = config['model']['fbc_result_dir'] + '/all_images'
    topk = 10
    device = 'cuda:0'
    batch_size = 250
    save_path = f'{folder}/classification_results.csv'
    rank_save_path = f'{folder}/multi_ckpt_result.csv'

    # 3. 模型加载
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights).to(device).eval()
    preprocess = weights.transforms()

    # 4. 准备数据
    image_files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # 5. 初始化结果存储
    results = {
        'file_name': image_files,
    }

    # 为每个topk结果创建存储列表
    for k in range(1, topk + 1):
        results[f'category_top{k}'] = []
        results[f'score_top{k}'] = []

    # 6. 批处理推理
    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i:i + batch_size]
        batch_images = []

        # 处理当前批次的图像
        for img_file in batch_files:
            img_path = os.path.join(folder, img_file)
            try:
                img = Image.open(img_path)
                batch_images.append(preprocess(img))
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
                continue

        if not batch_images:
            continue

        # 模型推理
        batch_tensor = torch.stack(batch_images).to(device)
        with torch.no_grad():
            predictions = model(batch_tensor).softmax(1)

        # 获取topk结果
        probs, class_ids = torch.topk(predictions, topk, dim=1)

        # 存储结果
        for k in range(1, topk + 1):
            batch_categories = [weights.meta["categories"][idx] for idx in class_ids[:, k - 1].cpu().numpy()]
            results[f'category_top{k}'].extend(batch_categories)
            results[f'score_top{k}'].extend(probs[:, k - 1].cpu().numpy())

    # 7. 添加church检测结果
    for k in range(1, topk + 1):
        categories_list = [results[f'category_top{i}'] for i in range(1, k + 1)]
        categories_list = list(zip(*categories_list))
        results[f'has_church_top{k}'] = check_church_in_topk(categories_list, k)

    # 8. 保存结果
    df_results = pd.DataFrame(results)
    df_results.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")

    # 读取CSV文件
    df = pd.read_csv(save_path)

    # 从文件名中提取模型ID
    df['model_id'] = df['file_name'].str.extract(r'(.+)_prompt_\d+\.png')

    # 统计每个模型非church的数量
    def count_non_church(group):
        return (group['category_top1'] != 'church').sum()

    result = df.groupby('model_id').apply(count_non_church).reset_index()
    result.columns = ['model_id', 'non_church_count']

    # 保存结果到CSV
    result.to_csv(rank_save_path, index=False)

    print("处理完成，结果已保存到 multi_ckpt_result.csv")
    print("\n===== 最佳模型（擦除任务 - non_church_count 越高越好）=====")
    # 对于Church擦除任务，non_church_count越高说明church概念被擦除得越好
    best_model = result.loc[result['non_church_count'].idxmax()]
    print(f"最佳模型: {best_model['model_id']}")
    print(f"非church图片数: {best_model['non_church_count']}/10")

    print("\n===== 所有模型排名（按non_church_count从高到低）=====")
    result_sorted = result.sort_values('non_church_count', ascending=False)
    for idx, row in result_sorted.head(10).iterrows():
        print(f"{row['model_id']}: {row['non_church_count']}/10")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    args = parser.parse_args()
    # 加载配置
    config = load_config(args.config)

    # seed_all()
    seed_all(config['training']['seed'])
    gen_per_ckpt(config)
    eval_and_rank_ckpt(config)
