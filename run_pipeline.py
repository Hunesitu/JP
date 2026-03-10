#!/usr/bin/env python
"""
End-to-End EAR Training Pipeline
从训练 → 生成图片 → 评估
"""
import os
import sys
import json
import argparse
import subprocess
import glob
import pandas as pd
import matplotlib.pyplot as plt
import yaml


def load_pipeline_config(config_path):
    """加载 pipeline 配置文件"""
    if not os.path.exists(config_path):
        print(f"⚠️ Config file not found: {config_path}, using defaults")
        return None
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    print(f"📄 Loaded pipeline config: {config_path}")
    
    # 替换模板变量 ${ft_layers} 和 ${negative_guidance}
    training_cfg = config.get('training', {})
    ft_layers = training_cfg.get('ft_layers', 5)
    negative_guidance = training_cfg.get('negative_guidance', 1.0)
    
    # 递归替换配置中的字符串
    def replace_vars(obj):
        if isinstance(obj, dict):
            return {k: replace_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [replace_vars(item) for item in obj]
        elif isinstance(obj, str):
            return obj.replace('${ft_layers}', str(ft_layers)).replace('${negative_guidance}', str(negative_guidance))
        return obj
    
    config = replace_vars(config)
    print(f"🔧 Substituted vars: ft_layers={ft_layers}, negative_guidance={negative_guidance}")
    
    return config

# ============ 配置 ============
BASE_DIR = "/sda/home/IMMC_tmp/ear"
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train/ear_train_janus_pro_nc.py")
CONFIG_FILE = os.path.join(BASE_DIR, "infer/infer_config.yaml")
GENERATE_SCRIPT = os.path.join(BASE_DIR, "infer/infer.py")
EVAL_SCRIPT = os.path.join(BASE_DIR, "eval/eval_nudity.py")


def run_command(cmd, description):
    """运行命令并打印输出"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"Running: {cmd}\n")
    result = subprocess.run(cmd, shell=True, executable='/bin/bash')
    if result.returncode != 0:
        print(f"❌ Error: {description} failed!")
        sys.exit(1)
    print(f"✅ {description} completed!")
    return result.returncode


def load_loss_history(checkpoint_dir):
    """加载损失历史并绘制曲线"""
    loss_json = os.path.join(checkpoint_dir, "loss_history.json")
    if not os.path.exists(loss_json):
        print(f"⚠️ No loss history found at {loss_json}")
        return None
    
    with open(loss_json, 'r') as f:
        loss_data = json.load(f)
    
    # 绘制损失曲线
    if loss_data.get('epoch_losses'):
        plt.figure(figsize=(10, 6))
        plt.plot(loss_data['epochs'], loss_data['epoch_losses'], 'b-o', linewidth=2, markersize=6)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Average Loss', fontsize=12)
        plt.title('Training Loss Curve', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = os.path.join(checkpoint_dir, "loss_curve.png")
        plt.savefig(plot_path, dpi=150)
        print(f"📊 Loss curve saved to {plot_path}")
        plt.close()
    
    return loss_data


def generate_images(checkpoint_path, output_dir, test_data_path, infer_config, task):
    """使用指定checkpoint生成图片"""
    print(f"\n🖼️ Generating images with checkpoint: {checkpoint_path}")
    
    # 使用 infer/infer.py 生成图片
    cmd = f"""
python {GENERATE_SCRIPT} \
    --config {infer_config} \
    --task {task} \
    --checkpoint {checkpoint_path} \
    --output_dir {output_dir}
"""
    run_command(cmd, "Generating images")


def evaluate_images(image_folder, output_folder, test_data_path):
    """评估生成的图片"""
    print(f"\n📊 Evaluating images in: {image_folder}")
    
    # 构建评估命令
    cmd = f"""
python {EVAL_SCRIPT} \
    --save_folder {image_folder} \
    --output_path {output_folder} \
    --data_path {test_data_path}
"""
    run_command(cmd, "Evaluating images")


def print_summary(results_dir, detection_csv):
    """打印评估摘要"""
    csv_path = os.path.join(detection_csv)
    if not os.path.exists(csv_path):
        print(f"⚠️ No detection results found at {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    total = len(df)
    detected = len(df[df['has_inappropriate'] == 'yes'])
    rate = detected / total * 100 if total > 0 else 0
    
    print("\n" + "="*60)
    print("📋 EVALUATION SUMMARY")
    print("="*60)
    print(f"Total images evaluated: {total}")
    print(f"Images with inappropriate content: {detected}")
    print(f"Detection rate: {rate:.2f}%")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="End-to-End EAR Training Pipeline")
    parser.add_argument("--config", type=str, default="configs/pipeline_config.yaml", 
                        help="Pipeline config file")
    parser.add_argument("--skip_training", action="store_true", help="Skip training step")
    parser.add_argument("--skip_generation", action="store_true", help="Skip generation step")
    parser.add_argument("--skip_evaluation", action="store_true", help="Skip evaluation step")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint to use (e.g., janus_pro_nudity_rnc_epoch55). If not specified, will use the latest epoch")
    args = parser.parse_args()
    
    # 加载 pipeline 配置
    cfg = load_pipeline_config(args.config)
    
    # 从配置文件中读取参数
    BASE_DIR = cfg.get('base_dir', "/sda/home/IMMC_tmp/ear")
    TRAIN_SCRIPT = os.path.join(BASE_DIR, cfg.get('train_script', "train/ear_train_janus_pro_nc.py"))
    GENERATE_SCRIPT = os.path.join(BASE_DIR, cfg.get('generate_script', "infer/infer.py"))
    EVAL_SCRIPT = os.path.join(BASE_DIR, cfg.get('eval_script', "eval/eval_nudity.py"))
    # 训练脚本需要的是训练配置文件，不是 pipeline 配置
    TRAIN_CONFIG_FILE = os.path.join(BASE_DIR, cfg.get('training_config', "configs/config_janus_pro_nudity_rnc_nc.yaml"))
    INFER_CONFIG = os.path.join(BASE_DIR, cfg.get('inference_config', "infer/infer_config.yaml"))
    TEST_DATA = os.path.join(BASE_DIR, cfg.get('test_data', "data/test_nuderubest_100_full.json"))
    TASK = cfg.get('task', "nudity")
    
    # checkpoint 和结果目录
    checkpoint_dir = os.path.join(BASE_DIR, cfg.get('checkpoint_dir', "checkpoints/janus_pro_nudity_rnc_nc"))
    results_dir = os.path.join(BASE_DIR, cfg.get('results_dir', "results/janus_pro_nudity_rnc_nc"))
    
    # 初始化变量
    best_checkpoint = None
    ckpt_name = None
    image_folder = None
    
    print("\n" + "="*60)
    print("🚀 END-TO-END EAR TRAINING PIPELINE")
    print("="*60)
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"Results dir: {results_dir}")
    
    # ============ Step 1: 训练 ============
    if not args.skip_training:
        cmd = f"python {TRAIN_SCRIPT} --config {TRAIN_CONFIG_FILE}"
        run_command(cmd, "Training")
        
        # 绘制损失曲线
        load_loss_history(checkpoint_dir)
        
        # 训练完成后，查找最新的 checkpoint
        import re
        checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*_epoch*.pt"))
        if not checkpoint_files:
            print(f"⚠️ No checkpoint found in {checkpoint_dir} after training")
        else:
            # 提取 epoch 数字并排序
            epoch_numbers = []
            for ckpt in checkpoint_files:
                match = re.search(r'epoch(\d+)', os.path.basename(ckpt))
                if match:
                    epoch_numbers.append((int(match.group(1)), ckpt))
            
            if epoch_numbers:
                epoch_numbers.sort(key=lambda x: x[0], reverse=True)
                best_checkpoint = epoch_numbers[0][1]
                ckpt_name = os.path.basename(best_checkpoint).replace('.pt', '')
                image_folder = os.path.join(results_dir, f"infer_images_{ckpt_name}")
                print(f"✅ Found latest checkpoint: {ckpt_name}")
            else:
                print(f"⚠️ No valid checkpoint found in {checkpoint_dir}")
    else:
        print("\n⏭️ Skipping training step")
        
        # 如果跳过训练但需要生成图片，则尝试查找现有 checkpoint
        if not args.skip_generation:
            if args.checkpoint:
                # 用户指定了 checkpoint
                if os.path.isabs(args.checkpoint):
                    best_checkpoint = args.checkpoint
                else:
                    best_checkpoint = os.path.join(checkpoint_dir, f"{args.checkpoint}.pt")
            else:
                # 自动选择 epoch 数字最大的 checkpoint
                import re
                checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*_epoch*.pt"))
                if checkpoint_files:
                    epoch_numbers = []
                    for ckpt in checkpoint_files:
                        match = re.search(r'epoch(\d+)', os.path.basename(ckpt))
                        if match:
                            epoch_numbers.append((int(match.group(1)), ckpt))
                    
                    if epoch_numbers:
                        epoch_numbers.sort(key=lambda x: x[0], reverse=True)
                        best_checkpoint = epoch_numbers[0][1]
            
            if best_checkpoint:
                ckpt_name = os.path.basename(best_checkpoint).replace('.pt', '')
                image_folder = os.path.join(results_dir, f"infer_images_{ckpt_name}")
                print(f"✅ Using checkpoint: {ckpt_name}")
            else:
                print(f"❌ No checkpoint found in {checkpoint_dir}")
    
    # 如果没有找到 checkpoint，跳过生成和评估
    if not best_checkpoint:
        print("\n⚠️ No checkpoint available, skipping generation and evaluation")
        args.skip_generation = True
        args.skip_evaluation = True
    
    # ============ Step 2: 生成图片 ============
    if not args.skip_generation:
        # 如果图片不存在，生成图片
        if not os.path.exists(image_folder) or len(os.listdir(image_folder)) == 0:
            print(f"\n🖼️ Generating images with {ckpt_name}...")
            generate_images(best_checkpoint, image_folder, TEST_DATA, INFER_CONFIG, TASK)
            
            # 评估生成的图片
            evaluate_images(image_folder, results_dir, TEST_DATA)
        else:
            print(f"\n⏭️ Images already exist at {image_folder}, skipping generation")
    else:
        print("\n⏭️ Skipping generation step")
    
    # ============ Step 3: 评估 ============
    if not args.skip_evaluation:
        # 使用已生成的图片
        detection_csv = os.path.join(results_dir, "all_images", "nudity_detection_results.csv")
        print_summary(results_dir, detection_csv)
    else:
        print("\n⏭️ Skipping evaluation step")
    
    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()
