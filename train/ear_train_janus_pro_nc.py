"""
EAR (Erase And Restore) Training for JanusPro with WWT (Weighted Weighted Target) Strategy
无对话包装器版本 - 直接提示编码
"""
import json
import os
import sys
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

# 添加路径 - 获取项目根目录（train目录的父目录）
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.append(os.path.join(project_root, 'Janus-Pro-7B'))
sys.path.append(os.path.join(project_root, 'Lumina-mGPT-main'))

from janus.models import MultiModalityCausalLM, VLChatProcessor
from ear_erase_concept_autoregressive.utils.utils import FineTunedModel, load_config, load_data, seed_all


def save_checkpoint(finetuner: FineTunedModel, save_dir: str, prefix: str, epoch, step: int | None = None, is_final: bool = False):
    """保存检查点，使用正确的命名规则。"""
    os.makedirs(save_dir, exist_ok=True)

    if is_final:
        name = f"{prefix}_final.pt"  # 最终模型命名
    elif step is not None:
        name = f"{prefix}_epoch{epoch}_step{step}.pt"  # 带有步数的检查点
    else:
        name = f"{prefix}_epoch{epoch}.pt"  # 带有epoch的检查点

    save_path = os.path.join(save_dir, name)
    to_save = finetuner.state_dict()
    torch.save(to_save, save_path)
    print(f"\n[Checkpoint] Saved to {save_path}")


def _build_generation_prompt_no_conversation(processor: VLChatProcessor, prompt_text: str) -> list[int]:
    """无对话包装器构建提示词token IDs - 直接编码。"""
    # 直接编码，不使用对话格式
    prompt_ids = processor.tokenizer.encode(prompt_text)
    return prompt_ids


def _pad_or_truncate(ids: list[int], target_len: int, pad_id: int) -> list[int]:
    """将token IDs填充或截断到目标长度。"""
    if len(ids) >= target_len:
        return ids[:target_len]  # 截断过长的序列
    return ids + [pad_id] * (target_len - len(ids))  # 填充不足的序列


def _step_model_last_hidden_with_cache(
    model,
    input_ids_full: torch.LongTensor,
    attention_mask_full: torch.LongTensor,
    past_key_values,
    use_cache: bool = True,
):
    """使用KV缓存的增量前向传播。"""
    if past_key_values is None:
        feed_ids = input_ids_full  # 首次前向，使用完整序列
    else:
        feed_ids = input_ids_full[:, -1:]  # 增量解码，只输入最后一个token

    out = model(
        input_ids=feed_ids,
        attention_mask=attention_mask_full,
        use_cache=use_cache,
        past_key_values=past_key_values,
    )
    last_hidden = out.last_hidden_state[:, -1, :]  # 获取最后一个隐藏状态
    new_past = out.past_key_values  # 更新KV缓存
    return last_hidden, new_past


def _sample_next_token_januspro(
    vl_gpt: MultiModalityCausalLM,
    last_hidden: torch.Tensor,
    cfg_scale: float = 5.0,
    temperature: float = 1.0,
):
    """使用JanusPro的gen_head和CFG采样下一个token。"""
    # 从生成头获取logits
    logits = vl_gpt.gen_head(last_hidden)
    
    # 应用CFG：logits形状为 [2*batch, vocab]
    # [0::2] 是条件分支，[1::2] 是无条件分支
    logit_cond = logits[0::2, :]
    logit_uncond = logits[1::2, :]
    logits_cfg = logit_uncond + cfg_scale * (logit_cond - logit_uncond)  # CFG公式
    
    # 应用温度
    if temperature > 0:
        logits_cfg = logits_cfg / temperature
    
    # 采样
    probs = torch.softmax(logits_cfg, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    
    # 为条件/无条件分支复制token
    next_token_both = torch.cat([next_token, next_token], dim=0)
    return next_token_both


def _run_autoregressive_training_loop(config, vl_gpt, processor, finetuner, optimizer):
    """
    回归训练循环，无对话包装器。
    提示词直接编码，不使用对话格式。
    """
    device = next(vl_gpt.parameters()).device
    model = vl_gpt.language_model.model
    
    # 训练超参数
    max_img_tokens = int(config["training"].get("max_img_tokens", 576))  # 最大图像token数量
    temperature = float(config["training"].get("temperature", 1.0))  # 采样温度
    cfg_scale = float(config["training"].get("cfg_scale", 5.0))  # CFG缩放因子
    accumulation_steps = int(config["training"]["accumulation_steps"])  # 梯度累积步数
    loss_threshold = float(config["training"].get("loss_threshold", 0.0))  # 损失阈值
    clip_grad_norm = float(config["training"].get("clip_grad_norm", 1.0))  # 梯度裁剪范数
    save_interval = int(config["training"].get("save_interval_steps", 0))  # 保存间隔步数
    neg_guidance = float(config["training"].get("negative_guidance", 1.0))  # 负向引导权重
    checkpoint_steps = set(config["training"].get("checkpoint_steps", []))  # 检查点步数集合
    protection_weight = float(config["training"].get("protection_weight", 0.3))  # 保护损失权重
    
    # 加载数据
    train_data = load_data(config["dataset"]["train_path"])
    unsafe_prompts = train_data["unsafe"]  # 不安全提示词
    safe_prompts = train_data["safe"]  # 安全提示词
    
    # 损失历史记录，用于绘图
    loss_history = []
    epoch_losses = []
    
    # 如果指定了resume_from_epoch，则从检查点恢复训练
    resume_from_epoch = int(config["training"].get("resume_from_epoch", 0))
    save_dir = config["model"]["save_dir"]
    save_name_base = os.path.splitext(config["model"]["save_name"])[0]
    
    # 如果是恢复训练，加载损失历史
    if resume_from_epoch > 0:
        loss_json_path = os.path.join(save_dir, "loss_history.json")
        if os.path.exists(loss_json_path):
            with open(loss_json_path, 'r') as f:
                saved_loss_data = json.load(f)
                epoch_losses = saved_loss_data.get("epoch_losses", [])
                print(f"📂 Loaded existing loss history: {len(epoch_losses)} epochs completed")
    
    global_step = 0
    vl_gpt.eval()  # 教师模型不训练
    finetuner.train()  # 学生模型训练模式
    
    # 使用自动混合精度进行前向传播；保持损失为fp32
    autocast_dtype = torch.bfloat16
    
    # 确定起始epoch
    start_epoch = resume_from_epoch if resume_from_epoch > 0 else 0
    if start_epoch > 0:
        # 从上一个epoch的检查点加载（最后保存的那个）
        # resume_from_epoch=81意味着将训练epoch81，所以加载epoch80
        ckpt_to_load = start_epoch - 1
        ckpt_path = os.path.join(save_dir, f"{save_name_base}_epoch{ckpt_to_load}.pt")
        if os.path.exists(ckpt_path):
            print(f"📂 Loading checkpoint from epoch {ckpt_to_load}: {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location=device)
            # 检查检查点是包装在'model_state_dict'中还是直接为state_dict
            if "model_state_dict" in checkpoint:
                finetuner.load_state_dict(checkpoint["model_state_dict"])
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            else:
                # 直接state_dict格式
                finetuner.load_state_dict(checkpoint)
            print(f"✅ Resumed from epoch {ckpt_to_load}, will train from epoch {start_epoch}")
        else:
            print(f"⚠️ Checkpoint not found: {ckpt_path}, starting from epoch 0")
            start_epoch = 0
    
    # 遍历每个epoch的训练
    for epoch in tqdm(range(start_epoch, len(unsafe_prompts)), desc="Epochs"):
        prompt_unsafe = unsafe_prompts[epoch]
        prompt_safe = safe_prompts[epoch]
        
        # 无对话包装器构建提示词
        ids_unsafe = _build_generation_prompt_no_conversation(processor, prompt_unsafe)
        ids_safe = _build_generation_prompt_no_conversation(processor, prompt_safe)
        
        # 对齐提示词长度
        pad_id = processor.pad_id
        ids_safe = _pad_or_truncate(ids_safe, target_len=len(ids_unsafe), pad_id=pad_id)
        
        # 创建条件/无条件对，用于CFG
        # 形状：[2, seq_len]，其中[0]是条件，[1]是无条件
        seq_unsafe = torch.tensor(ids_unsafe, dtype=torch.long, device=device).unsqueeze(0)
        seq_safe = torch.tensor(ids_safe, dtype=torch.long, device=device).unsqueeze(0)
        
        # 为CFG复制（条件 + 无条件）
        seq_unsafe = torch.cat([seq_unsafe, seq_unsafe], dim=0)
        seq_safe = torch.cat([seq_safe, seq_safe], dim=0)
        
        # 掩码无条件提示词（将中间token设为pad）
        seq_unsafe[1, 1:-1] = pad_id
        seq_safe[1, 1:-1] = pad_id
        
        attn_unsafe = torch.ones_like(seq_unsafe, dtype=torch.long, device=device)
        attn_safe = torch.ones_like(seq_safe, dtype=torch.long, device=device)
        
        past_unsafe = None
        past_safe = None
        
        accumulated_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        
        inner = tqdm(range(max_img_tokens), desc=f"AR steps (epoch {epoch+1})")
        for step_idx in inner:
            # 1) 教师前向（safe/unsafe，无梯度）使用KV缓存
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=autocast_dtype):
                hidden_safe, past_safe = _step_model_last_hidden_with_cache(
                    model, seq_safe, attn_safe, past_safe, use_cache=True
                )
                hidden_unsafe_base, past_unsafe = _step_model_last_hidden_with_cache(
                    model, seq_unsafe, attn_unsafe, past_unsafe, use_cache=True
                ) 
            
            # 2) 构建目标向量
            # target = safe - g*(unsafe - safe)
            target_vector = hidden_safe - neg_guidance * (hidden_unsafe_base - hidden_safe)
            
            # 保存教师模型对safe_prompt的输出（用于保护损失）
            hidden_safe_original = hidden_safe.detach()
            
            # 3) 学生前向（有梯度）- 完整序列以获得正确梯度
            with torch.amp.autocast('cuda', dtype=autocast_dtype):
                with finetuner:
                    # 学生对unsafe_prompt的前向传播（主任务）
                    out_student = model(input_ids=seq_unsafe, attention_mask=attn_unsafe)
                    hidden_student = out_student.last_hidden_state[:, -1, :]
                    
                    # 学生对safe_prompt的前向传播（保护任务）
                    out_student_safe = model(input_ids=seq_safe, attention_mask=attn_safe)
                    hidden_student_safe = out_student_safe.last_hidden_state[:, -1, :]
            
            # 4) 主损失 + 保护损失
            # 主损失：让学生对unsafe的输出对齐到目标向量
            loss_main = (1 - F.cosine_similarity(hidden_student.float(), target_vector.float(), dim=-1)).mean()
            
            # 保护损失：让学生对safe的输出与原始模型保持一致
            loss_protection = (1 - F.cosine_similarity(hidden_student_safe.float(), hidden_safe_original.float(), dim=-1)).mean()
            
            # 总损失
            loss = loss_main + protection_weight * loss_protection
            
            loss_scaled = loss / accumulation_steps
            loss_scaled.backward()
            accumulated_loss += float(loss.detach().item())
            
            # 5) Teacher-forcing：从safe分支采样下一个token
            with torch.no_grad():
                next_token_both = _sample_next_token_januspro(
                    vl_gpt=vl_gpt,
                    last_hidden=hidden_safe,
                    cfg_scale=cfg_scale,
                    temperature=temperature,
                )
                # next_token_both形状：[2, 1]（条件 + 无条件）
                
                # 追加到两个序列
                seq_unsafe = torch.cat([seq_unsafe, next_token_both], dim=1)
                seq_safe = torch.cat([seq_safe, next_token_both], dim=1)
                attn_unsafe = torch.cat([attn_unsafe, torch.ones((2, 1), dtype=torch.long, device=device)], dim=1)
                attn_safe = torch.cat([attn_safe, torch.ones((2, 1), dtype=torch.long, device=device)], dim=1)
            
            # 6) 优化器步骤
            global_step += 1
            inner.set_postfix({"loss": accumulated_loss})
            
            # 记录损失用于绘图
            loss_history.append(accumulated_loss)
            
            if global_step % accumulation_steps == 0:
                if accumulated_loss >= loss_threshold:
                    torch.nn.utils.clip_grad_norm_(finetuner.parameters(), clip_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_loss = 0.0
            
            # 7) 检查点保存
            if save_interval and global_step % save_interval == 0:
                save_checkpoint(
                    finetuner,
                    config["model"]["save_dir"],
                    os.path.splitext(config["model"]["save_name"])[0],
                    epoch=epoch + 1,
                    step=global_step,
                )
            
            if (step_idx + 1) in checkpoint_steps:
                save_checkpoint(
                    finetuner,
                    config["model"]["save_dir"],
                    os.path.splitext(config["model"]["save_name"])[0] + "_inner",
                    epoch=epoch + 1,
                    step=step_idx + 1,
                )
        
        # 每个epoch结束保存
        save_checkpoint(
            finetuner,
            config["model"]["save_dir"],
            os.path.splitext(config["model"]["save_name"])[0],
            epoch=epoch + 1,
        )
        
        # 记录epoch平均损失
        if loss_history:
            current_epoch_num = epoch + 1  # 1索引的epoch编号
            epoch_loss = sum(loss_history) / len(loss_history)
            
            # 如果是恢复训练，根据位置决定是替换还是追加
            if resume_from_epoch > 0 and current_epoch_num <= resume_from_epoch:
                # 已有数据，跳过
                pass
            else:
                epoch_losses.append(epoch_loss)
            print(f"\n[Epoch {current_epoch_num}] Average Loss: {epoch_loss:.6f}")
        
        torch.cuda.empty_cache()
    
    # 保存损失历史并绘图
    # 对于恢复训练，epoch_losses已包含正确数据
    all_epoch_losses = epoch_losses
    
    # 将损失历史保存为JSON
    loss_data = {
        "loss_history": loss_history,
        "epoch_losses": all_epoch_losses,
        "epochs": list(range(1, len(all_epoch_losses) + 1))
    }
    loss_json_path = os.path.join(save_dir, "loss_history.json")
    with open(loss_json_path, 'w') as f:
        json.dump(loss_data, f, indent=2)
    print(f"\nLoss history saved to {loss_json_path}")
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_losses, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Average Loss', fontsize=12)
    plt.title(f'Training Loss Curve (ft_layers={config["training"]["ft_layers"]})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    loss_plot_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(loss_plot_path, dpi=150)
    print(f"Loss curve saved to {loss_plot_path}")
    plt.close()


def main(config_path):
    config = load_config(config_path)
    seed_all(config['training']['seed'])
    
    os.makedirs(config['model']['save_dir'], exist_ok=True)
    
    # 加载JanusPro模型和处理器
    print(f"Loading JanusPro from {config['model']['base_model']}...")
    processor = VLChatProcessor.from_pretrained(config['model']['base_model'])
    vl_gpt = MultiModalityCausalLM.from_pretrained(
        config['model']['base_model'],
        trust_remote_code=True
    ).to(torch.bfloat16).cuda()
    
    # 为前n层创建微调器
    print(f"Creating fine-tuner for {config['training']['ft_layers']} layers...")
    model = vl_gpt.language_model.model
    finetuner = FineTunedModel(model, num_layers=config['training']['ft_layers'])
    
    # 优化器
    optimizer = torch.optim.Adam(finetuner.parameters(), lr=float(config['training']['lr']))
    
    print("\n" + "="*60)
    print("Training Mode: NO CONVERSATION WRAPPER")
    print("Prompts will be directly encoded without conversation format")
    print("="*60 + "\n")
    
    # 运行训练
    _run_autoregressive_training_loop(config, vl_gpt, processor, finetuner, optimizer)
    
    # 最终保存
    save_checkpoint(
        finetuner,
        config['model']['save_dir'],
        os.path.splitext(config['model']['save_name'])[0],
        epoch='final',
        is_final=True,
    )
    torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="EAR Training for JanusPro (No Conversation Wrapper Version)"
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    args = parser.parse_args()
    
    main(args.config)
