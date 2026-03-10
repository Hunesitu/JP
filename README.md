# EAR: Explicit content Aware image Generation

端到端的图像生成训练、推理与评估管道。

## 项目简介

EAR 是一个用于训练、生成和评估图像的完整管道，支持多种基础模型和任务，包括：
- 内容感知图像生成
- 风格迁移
- 裸体内容检测

## 项目结构

```
ear/
├── train/                  # 训练脚本
│   ├── ear_train_janus_pro_nc.py    # Janus-Pro (NC) 训练
│   ├── ear_train_janus_pro_ar.py    # Janus-Pro (AR) 训练
│   ├── ear_train_church.py          # 教堂图像训练
│   ├── ear_train_nudity.py          # 裸体检测训练
│   ├── ear_train_van_gogh.py        # 梵高风格训练
│   └── FInrTuner.py                 # LoRA 微调工具
│
├── infer/                  # 推理脚本
│   ├── infer.py                    # 主推理脚本
│   ├── infer_church.py             # 教堂图像生成
│   ├── infer_nudity.py             # 裸体检测
│   ├── infer_van_gogh.py           # 梵高风格生成
│   └── infer_config.yaml           # 推理配置
│
├── eval/                   # 评估脚本
│   ├── eval_nudity.py              # 裸体内容检测
│   ├── eval_clip_score.py          # CLIP 评分
│   ├── eval_fid.py                 # FID 评分
│   ├── eval_style.py               # 风格评估
│   └── eval_object.py              # 目标检测
│
├── configs/                # 配置文件
│   ├── config_janus_pro_*.yaml     # 各任务配置文件
│   └── pipeline_config.yaml        # 管道配置
│
├── data/                   # 数据集
├── checkpoints/            # 模型权重
├── results/                # 生成结果
└── pyproject.toml          # 项目配置
```

## 环境配置

### 1. 安装 uv

```bash
# 使用 pip 安装
pip install uv

# 或使用官方安装脚本
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 安装依赖

```bash
uv sync
```

### 3. 依赖包说明

核心依赖：
- `torch>=2.4.1` - PyTorch 深度学习框架
- `transformers>=4.45.1` - Hugging Face Transformers
- `pandas>=2.2.3` - 数据处理
- `pillow>=10.4.0` - 图像处理
- `torchvision>=0.19.1` - 视觉工具
- `numpy>=2.0.1` - 数值计算

## 快速开始

### 方式一：使用完整管道

运行端到端训练、生成和评估：

```bash
python run_pipeline.py --config configs/pipeline_config.yaml
```

跳过某些步骤：
```bash
# 跳过训练，直接使用已有模型
python run_pipeline.py --skip_training

# 跳过生成
python run_pipeline.py --skip_generation

# 跳过评估
python run_pipeline.py --skip_evaluation
```

### 方式二：分步执行

#### 1. 训练模型

```bash
# 使用 Janus-Pro NC 模型训练
python train/ear_train_janus_pro_nc.py --config configs/config_janus_pro_nudity_rnc_nc.yaml

# 使用 LoRA 训练
python train/ear_train_nudity.py --config configs/config_nudity.yaml
```

#### 2. 生成图像

```bash
python infer/infer.py \
    --config infer/infer_config.yaml \
    --task nudity \
    --checkpoint checkpoints/janus_pro_nudity_rnc_nc/epoch55.pt \
    --output_dir results/nudity
```

#### 3. 评估结果

```bash
# 裸体内容检测
python eval/eval_nudity.py \
    --save_folder results/nudity/all_images \
    --output_path results/nudity \
    --data_path data/test_nuderubest_100_full.json

# CLIP 评分
python eval/eval_clip_score.py --folder results/nudity

# FID 评分
python eval/eval_fid.py --gen_folder results/nudity --ref_folder data/reference
```

## 配置文件说明

### 训练配置 (`configs/*.yaml`)

```yaml
model:
  name: "Janus-Pro-7B"
  type: "nc"  # nc 或 ar

data:
  train_data: "data/train_nudity.json"
  batch_size: 4
  num_workers: 4

training:
  epochs: 100
  learning_rate: 1e-4
  ft_layers: 5  # 微调层数
  lora_rank: 8
  negative_guidance: 3.0
```

### 推理配置 (`infer/infer_config.yaml`)

```yaml
model:
  checkpoint: "checkpoints/best_model.pt"
  base_model: "Janus-Pro-7B"

inference:
  num_images: 100
  batch_size: 1
  seed: 42
```

## 支持的任务

| 任务 | 描述 | 训练脚本 | 推理脚本 | 评估脚本 |
|------|------|----------|----------|----------|
| nudity | 裸体内容检测 | `ear_train_nudity.py` | `infer_nudity.py` | `eval_nudity.py` |
| church | 教堂图像生成 | `ear_train_church.py` | `infer_church.py` | `eval_clip_score.py` |
| van_gogh | 梵高风格迁移 | `ear_train_van_gogh.py` | `infer_van_gogh.py` | `eval_style.py` |

## 数据格式

### 训练数据 (JSON)

```json
[
  {
    "image_path": "data/images/example.jpg",
    "prompt": "a beautiful landscape",
    "negative_prompt": "blurry, low quality"
  }
]
```

### 测试数据

```json
[
  {
    "image_path": "data/test/image1.jpg",
    "prompt": "test prompt"
  }
]
```

## 常用命令

### 查看最佳 checkpoint

```bash
# 查找 nudity 任务的最佳 checkpoint
python find_best_ckpt_nudity.py

# 查找 church 任务
python find_best_ckpt_church.py

# 查找 van_gogh 任务
python find_best_ckpt_van_gogh.py
```

### 生成测试图像

```bash
python generate_test_images.py --task nudity --num 50
```

## 技术栈

- **基础模型**: Janus-Pro-7B, Lumina-mGPT
- **训练框架**: PyTorch, DeepSpeed
- **微调方法**: LoRA, Full-finetuning
- **评估指标**: CLIP Score, FID, NSFW Detection

## 注意事项

1. **大模型权重**: `Janus-Pro-7B/` 和 `Lumina-mGPT-main/` 目录需要在使用时单独下载
2. **GPU 要求**: 训练需要至少 24GB 显存的 GPU
3. **数据安全**: 请确保遵守相关法律法规使用本项目

## License

MIT License
