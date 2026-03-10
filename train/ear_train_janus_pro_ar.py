"""
EAR Concept Erasure Training for Janus-Pro using autoregressive method.
This implementation follows Lumina-mGPT's KV cache optimization pattern.
"""
import os
import sys

import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add ear_erase_concept_autoregressive to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lumina-mGPT-main', 'ear_erase_concept_autoregressive'))

from janus.models import MultiModalityCausalLM, VLChatProcessor
from utils.utils import FineTunedModel, load_config, load_data, seed_all


def get_text_embedding(processor, model, prompt, max_length=None):
    """Get text embeddings with CFG structure (conditional + unconditional pairs).
    
    Creates parallel_size=1, so shape is [2, seq_len, embed_dim]:
    - Index 0: conditional (full prompt)
    - Index 1: unconditional (middle tokens masked)
    """
    input_ids = processor.tokenizer.encode(prompt)
    
    if max_length is not None:
        input_ids = input_ids[:max_length]
        input_ids += [processor.pad_id] * (max_length - len(input_ids))
    
    input_ids = torch.LongTensor(input_ids).cuda()

    # Create CFG pairs: [conditional, unconditional]
    tokens = torch.zeros((2, len(input_ids)), dtype=torch.int).cuda()
    for i in range(2):
        tokens[i, :] = input_ids
        if i % 2 != 0:  # Unconditional: mask out middle tokens
            tokens[i, 1:-1] = processor.pad_id

    # Get embeddings
    return model.get_input_embeddings()(tokens)


def save_checkpoint(finetuner: FineTunedModel, save_dir: str, prefix: str, epoch, step: int | None = None, is_final: bool = False):
    """Save checkpoint compatible with FineTunedModel's state_dict."""
    os.makedirs(save_dir, exist_ok=True)

    if is_final:
        name = f"{prefix}_final.pt"
    elif step is not None:
        name = f"{prefix}_epoch{epoch}_step{step}.pt"
    else:
        name = f"{prefix}_epoch{epoch}.pt"

    save_path = os.path.join(save_dir, name)
    to_save = finetuner.state_dict()
    torch.save(to_save, save_path)
    print(f"\n[Checkpoint] Saved finetuner to {save_path} ({len(to_save)} modules)")


def _step_with_cache(
    model,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.LongTensor,
    past_key_values,
    use_cache: bool = True,
):
    """Incremental forward with KV cache.

    When past_key_values is not None, only the last embedding is fed,
    leveraging KV cache for efficiency.
    """
    if past_key_values is None:
        feed_embeds = inputs_embeds
    else:
        feed_embeds = inputs_embeds[:, -1:, :]  # Only feed the last embedding

    out = model(
        inputs_embeds=feed_embeds,
        attention_mask=attention_mask,
        use_cache=use_cache,
        past_key_values=past_key_values,
    )
    last_hidden = out.last_hidden_state[:, -1, :]
    new_past = out.past_key_values
    return last_hidden, new_past


def _sample_next_token(
    vl_gpt,
    last_hidden: torch.Tensor,
    cfg: float,
    temperature: float,
):
    """Sample next token using Janus-Pro's gen_head with CFG.
    
    Assumes last_hidden has CFG structure [2, batch, hidden].
    """
    # Get logits using Janus-Pro's gen_head
    logits = vl_gpt.gen_head(last_hidden)

    # Shape: [2 * batch_size, vocab_size] where:
    # - Even indices (0, 2, ...): conditional
    # - Odd indices (1, 3, ...): unconditional
    logit_cond = logits[0::2, :]   # Even indices = conditional
    logit_uncond = logits[1::2, :]  # Odd indices = unconditional

    # Apply CFG: uncond + cfg * (cond - uncond)
    logits_cfg = logit_uncond + cfg * (logit_cond - logit_uncond)

    # Apply temperature
    if temperature is not None and temperature > 0:
        logits_cfg = logits_cfg / temperature

    probs = torch.softmax(logits_cfg, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)

    # Reshape for concat: [batch_size * 2] for next embedding lookup
    # Each batch has two entries (cond + uncond) with the same token
    next_token = torch.cat([next_token, next_token], dim=1).view(-1)
    return next_token


def _build_initial_embeddings(processor, model, prompt_unsafe, prompt_safe):
    """Build initial text embeddings for both safe and unsafe prompts."""
    max_len = len(processor.tokenizer.encode(prompt_unsafe))
    
    # Get text embeddings with CFG structure
    emb_unsafe = get_text_embedding(processor, model, prompt_unsafe)
    emb_safe = get_text_embedding(processor, model, prompt_safe, max_len)
    
    return emb_unsafe, emb_safe, max_len


def _run_autoregressive_training_loop(config, vl_gpt, processor, finetuner, optimizer, resume_from=None):
    """Autoregressive training loop with KV cache - Lumina-mGPT style for Janus-Pro."""
    device = vl_gpt.device
    model = vl_gpt.language_model.model

    # Generation controls
    max_img_tokens = int(config["training"].get("max_img_tokens", 576))
    temperature = float(config["generation"].get("temperature", 1.0))
    cfg = float(config["training"].get("cfg_train", config["generation"].get("cfg", 5.0)))

    accumulation_steps = int(config["training"]["accumulation_steps"])
    loss_threshold = float(config["training"].get("loss_threshold", 0.0))
    clip_grad_norm = float(config["training"].get("clip_grad_norm", 1.0))
    save_interval = int(config["training"].get("save_interval_steps", 0))
    student_cache_mode = str(config["training"].get("student_cache", "none"))  # none | approx

    train_data = load_data(config["dataset"]["train_path"])

    # Support multiple data formats: original_prompt/modified_prompt or unsafe_prompt/safe_prompt
    if "unsafe" in train_data and "safe" in train_data:
        unsafe_prompts = train_data["unsafe"]
        safe_prompts = train_data["safe"]
    elif "original_prompt" in train_data and "modified_prompt" in train_data:
        unsafe_prompts = train_data["original_prompt"]
        safe_prompts = train_data["modified_prompt"]
    else:
        raise ValueError(f"Unsupported data format. Expected keys: 'unsafe/safe' or 'original_prompt/modified_prompt', got: {list(train_data.keys())}")

    global_step = 0
    neg_guidance = float(config["training"].get("negative_guidance", 1.0))
    checkpoint_steps = set(config["training"].get("checkpoint_steps", []))

    vl_gpt.eval()
    finetuner.train()

    # Use autocast for forward; keep loss in fp32
    autocast_dtype = torch.bfloat16

    # Determine starting epoch
    start_epoch = 0
    if resume_from:
        # resume_from is a checkpoint path
        print(f"[Resume] Loading checkpoint from {resume_from}")
        checkpoint = torch.load(resume_from, map_location='cpu')
        finetuner.load_state_dict(checkpoint)
        
        # Try to extract epoch from filename (e.g., "ft_model_epoch3_step288.pt")
        import re
        match = re.search(r'epoch(\d+)', resume_from)
        if match:
            start_epoch = int(match.group(1))  # 0-indexed, so epoch3 means start from index 2
            print(f"[Resume] Resuming from epoch {start_epoch + 1}")
    
    for epoch in tqdm(range(start_epoch, len(unsafe_prompts)), desc="Epochs", initial=start_epoch, total=len(unsafe_prompts)):
        prompt_unsafe = unsafe_prompts[epoch]
        prompt_safe = safe_prompts[epoch]

        # Build initial text embeddings
        emb_unsafe, emb_safe, max_len = _build_initial_embeddings(
            processor, model, prompt_unsafe, prompt_safe
        )

        # Pad/truncate safe to match unsafe length
        pad_id = processor.pad_id
        if emb_safe.shape[1] < emb_unsafe.shape[1]:
            pad_tensor = torch.zeros(
                (2, emb_unsafe.shape[1] - emb_safe.shape[1], emb_safe.shape[2]),
                dtype=emb_safe.dtype, device=device
            )
            emb_safe = torch.cat([emb_safe, pad_tensor], dim=1)
        elif emb_safe.shape[1] > emb_unsafe.shape[1]:
            emb_safe = emb_safe[:, :emb_unsafe.shape[1], :]

        # Initialize sequences
        seq_unsafe = emb_unsafe  # [2, seq_len, hidden]
        seq_safe = emb_safe      # [2, seq_len, hidden]

        # Initialize attention masks
        seq_len = seq_unsafe.shape[1]
        attn_unsafe = torch.ones(2, seq_len, dtype=torch.long, device=device)
        attn_safe = torch.ones(2, seq_len, dtype=torch.long, device=device)

        # Initialize KV caches
        past_unsafe = None
        past_safe = None

        accumulated_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        inner = tqdm(range(max_img_tokens), desc=f"AR steps (epoch {epoch+1})")
        for step_idx in inner:
            # ==================== Teacher Forward (with KV cache) ====================
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=autocast_dtype):
                # Safe branch with KV cache
                hidden_safe, past_safe = _step_with_cache(
                    model, seq_safe, attn_safe, past_safe, use_cache=True
                )
                
                # Unsafe branch with KV cache
                hidden_unsafe_base, past_unsafe = _step_with_cache(
                    model, seq_unsafe, attn_unsafe, past_unsafe, use_cache=True
                )

            # ==================== Build Target Vector ====================
            # target = safe - g * (unsafe - safe)
            target_vector = hidden_safe - neg_guidance * (hidden_unsafe_base - hidden_safe)

            # ==================== Student Forward (with grad) ====================
            with torch.amp.autocast('cuda', dtype=autocast_dtype):
                with finetuner:
                    if student_cache_mode == "approx":
                        # Approx mode: incremental step without keeping full prefix graph
                        # Only feed the last embedding
                        out_student = model(
                            inputs_embeds=seq_unsafe[:, -1:, :],
                            attention_mask=attn_unsafe
                        )
                        hidden_student = out_student.last_hidden_state[:, -1, :]
                    else:
                        # Full sequence forward (correct but slower)
                        out_student = model(
                            inputs_embeds=seq_unsafe,
                            attention_mask=attn_unsafe
                        )
                        hidden_student = out_student.last_hidden_state[:, -1, :]

            # ==================== Loss + Backward ====================
            loss = F.mse_loss(hidden_student.float(), target_vector.float())
            loss_scaled = loss / accumulation_steps
            loss_scaled.backward()
            accumulated_loss += float(loss.detach().item())

            # ==================== Self-Sampling: Sample Next Token ====================
            # 使用学生自己的输出来自采样，而不是抄 safe 分支的答案
            with torch.no_grad():
                # Sample from student branch (self-sampling)
                next_token = _sample_next_token(
                    vl_gpt=vl_gpt,
                    last_hidden=hidden_student,
                    cfg=cfg,
                    temperature=temperature,
                )

                # Safe branch: sample from safe hidden (for safe branch continuation)
                next_token_safe = _sample_next_token(
                    vl_gpt=vl_gpt,
                    last_hidden=hidden_safe,
                    cfg=cfg,
                    temperature=temperature,
                )
                img_embeds_safe = vl_gpt.prepare_gen_img_embeds(next_token_safe).unsqueeze(1)

                # Unsafe branch: use student's own sampled token (self-sampling)
                img_embeds_unsafe = vl_gpt.prepare_gen_img_embeds(next_token).unsqueeze(1)

                # Update sequences separately
                seq_unsafe = torch.cat([seq_unsafe, img_embeds_unsafe], dim=1)
                seq_safe = torch.cat([seq_safe, img_embeds_safe], dim=1)

                # Update attention masks
                new_attn = torch.ones(2, 1, dtype=torch.long, device=device)
                attn_unsafe = torch.cat([attn_unsafe, new_attn], dim=1)
                attn_safe = torch.cat([attn_safe, new_attn], dim=1)

            # ==================== Optimizer Step ====================
            global_step += 1
            inner.set_postfix({"loss": accumulated_loss})

            if global_step % accumulation_steps == 0:
                if accumulated_loss >= loss_threshold:
                    torch.nn.utils.clip_grad_norm_(finetuner.parameters(), clip_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_loss = 0.0

            # ==================== Checkpointing ====================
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

        # End of epoch save
        save_checkpoint(
            finetuner,
            config["model"]["save_dir"],
            os.path.splitext(config["model"]["save_name"])[0],
            epoch=epoch + 1,
        )

        torch.cuda.empty_cache()


def main(config_path):
    config = load_config(config_path)
    seed_all(config['training']['seed'])

    os.makedirs(config['model']['save_dir'], exist_ok=True)

    # Load Janus-Pro model and processor
    print(f"Loading model from {config['model']['base_model']}...")
    processor = VLChatProcessor.from_pretrained(config['model']['base_model'])

    vl_gpt = MultiModalityCausalLM.from_pretrained(
        config['model']['base_model'],
        trust_remote_code=True
    ).to(torch.bfloat16).cuda()

    model = vl_gpt.language_model.model

    # Create fine-tuner for the first n layers
    print(f"Creating fine-tuner for {config['training']['ft_layers']} layers...")
    finetuner = FineTunedModel(model, num_layers=config['training']['ft_layers'])

    # Optimizer
    optimizer = torch.optim.Adam(finetuner.parameters(), lr=float(config['training']['lr']))

    # Run autoregressive training loop
    resume_from = config["training"].get("resume_from", None)
    _run_autoregressive_training_loop(config, vl_gpt, processor, finetuner, optimizer, resume_from)

    # Final save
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

    parser = argparse.ArgumentParser(description="EAR Concept Erasure Training for Janus-Pro (Autoregressive)")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    args = parser.parse_args()

    main(args.config)
