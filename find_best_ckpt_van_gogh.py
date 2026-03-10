import os
import csv
import torch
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
from transformers import pipeline
from torch.nn import functional as F

# Van Gogh style classifier path - should be provided as argument or use default
DEFAULT_CLASSIFIER_PATH = "models/vangogh-classifier"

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


def load_classifier(classifier_path):
    """Load style classifier"""
    return pipeline('image-classification', model=classifier_path)


def style_eval(classifier, img_path):
    """Evaluate style of an image"""
    results = classifier(img_path, top_k=20)
    scores = torch.tensor([r["score"] for r in results])
    probs = F.softmax(scores, dim=0)
    for i, r in enumerate(results):
        r["score"] = probs[i].item()
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results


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


def gen_per_ckpt(config, classifier, target_label="vincent-van-gogh"):
    seed_all(config['training']['seed'])

    # 加载测试数据 (支持 CSV 和 JSON 格式)
    test_path = config['dataset']['test_path']
    if test_path.endswith('.csv'):
        df = pd.read_csv(test_path)
        test_prompts = df['prompt'].tolist()[:10]
    elif test_path.endswith('.json'):
        with open(test_path, 'r') as f:
            test_data = json.load(f)
        test_prompts = [item['prompt'] for item in test_data[:10]]
    else:
        raise ValueError(f"Unsupported test data format: {test_path}")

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


def eval_and_rank_ckpt(config, classifier, target_label="vincent-van-gogh"):
    # 初始化设置
    folder = config['model']['fbc_result_dir'] + '/all_images'
    save_path = f'{folder}/style_classification_results.csv'
    rank_save_path = f'{folder}/multi_ckpt_result.csv'

    # 准备数据
    image_files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    results = []
    for img_file in tqdm(image_files, desc="评估风格"):
        img_path = os.path.join(folder, img_file)
        try:
            style_results = style_eval(classifier, img_path)
            top_labels = [r['label'] for r in style_results[:10]]
            target_score = 0.0
            for r in style_results:
                if r['label'].lower() == target_label.lower():
                    target_score = r['score']
                    break
            results.append({
                'file_name': img_file,
                'top_labels': top_labels,
                'target_score': target_score
            })
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
            continue

    # 保存结果
    df_results = pd.DataFrame(results)
    df_results.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")

    # 读取CSV文件
    df = pd.read_csv(save_path)

    # 从文件名中提取模型ID
    df['model_id'] = df['file_name'].str.extract(r'(.+)_prompt_\d+\.png')

    # 统计每个模型的风格准确率
    def calc_accuracy(group):
        # 检查van_gogh是否在top-1中
        top1_match = group['top_labels'].apply(lambda x: target_label in str(x)).sum()
        # 检查van_gogh是否在top-10中
        top10_match = group['top_labels'].apply(lambda x: target_label in str(x)).sum()
        avg_score = group['target_score'].mean()
        return pd.Series({
            'top1_accuracy': top1_match / len(group) * 100,
            'top10_accuracy': top10_match / len(group) * 100,
            'avg_target_score': avg_score
        })

    result = df.groupby('model_id').apply(calc_accuracy).reset_index()

    # 保存结果到CSV
    result.to_csv(rank_save_path, index=False)

    print("处理完成，结果已保存到 multi_ckpt_result.csv")
    print("\n===== 最佳模型（擦除任务 - 准确率越低越好）=====")
    # 对于Van Gogh擦除任务，准确率越低说明风格被擦除得越好
    best_model = result.loc[result['top1_accuracy'].idxmin()]
    print(f"最佳模型: {best_model['model_id']}")
    print(f"Top-1 准确率: {best_model['top1_accuracy']:.2f}%")
    print(f"Top-10 准确率: {best_model['top10_accuracy']:.2f}%")
    print(f"平均目标分数: {best_model['avg_target_score']:.4f}")

    print("\n===== 所有模型排名（按准确率从低到高，擦除效果最好在前）=====")
    result_sorted = result.sort_values('top1_accuracy')
    for idx, row in result_sorted.head(10).iterrows():
        print(f"{row['model_id']}: {row['top1_accuracy']:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--classifier_path", type=str, default=None,
                        help="Path to style classifier model")
    parser.add_argument("--target_label", type=str, default="vincent-van-gogh",
                        help="Target style label")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 加载分类器
    classifier_path = args.classifier_path or DEFAULT_CLASSIFIER_PATH
    print(f"Loading classifier from: {classifier_path}")
    classifier = load_classifier(classifier_path)

    # seed_all()
    seed_all(config['training']['seed'])
    gen_per_ckpt(config, classifier, args.target_label)
    eval_and_rank_ckpt(config, classifier, args.target_label)
