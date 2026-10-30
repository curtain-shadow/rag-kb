# -*- coding: utf-8 -*-
"""DPO（Direct Preference Optimization）训练：在 SFT 基础上做偏好对齐。

与 train.py 的手写 SFT 循环同源，延续「8GB 显存可训 1.5B」的三条关键手段：
- 只对 LoRA 参数求梯度（policy 从 SFT adapter 继续训，reference 冻结）。
- bf16 autocast + 分块 log-softmax（Qwen 词表 15.2w，answer 部分逐 token log-prob 分块算）。
- 禁用原生 GQA SDPA 内核（同 train.py 的 O(T²) OOM 根因修复）。

DPO 公式（per-token 平均 log-prob）：
    ratio_chosen  = policy_lp(chosen)  - ref_lp(chosen)
    ratio_rejected = policy_lp(rejected) - ref_lp(rejected)
    loss = -log σ(β * (ratio_chosen - ratio_rejected))

reference 的 log-prob 是常量，离线预计算后缓存（避免 policy/reference 两模型同占显存）。
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .data import collate_batch  # noqa: F401  # 保持与 train.py 同源风格

import transformers.integrations.sdpa_attention as _sdpa

_sdpa.use_gqa_in_sdpa = lambda attention_mask, key, value: False


def compute_seq_logprob(model, input_ids: torch.Tensor, answer_start: int,
                        chunk_size: int = 256) -> torch.Tensor:
    """answer 部分的平均逐 token log-prob（保留梯度，供 policy 训练）。

    input_ids: (1, T) 完整序列 = prompt_ids + answer_ids（answer 末尾已含 eos）。
    answer_start: answer 在 input_ids 中的起始位置（即 len(prompt_ids)）。

    因果 LM 中位置 t 的 logits 预测 token t+1，故 answer 的第 k 个 token
    （位置 answer_start+k）的 logits 来自位置 answer_start+k-1 的 hidden。
    """
    base = model.get_base_model()

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        hidden = base.model(input_ids=input_ids, use_cache=False).last_hidden_state  # (1, T, H)

    ans_ids = input_ids[:, answer_start:]  # (1, L)
    h = hidden[:, answer_start - 1: -1, :]  # (1, L, H) —— 与 ans_ids 逐位对齐
    L = ans_ids.shape[1]
    V = base.lm_head.out_features

    parts: list[torch.Tensor] = []
    for i in range(0, L, chunk_size):
        hc = h[:, i: i + chunk_size, :]  # bf16 视图，逐块过 lm_head
        ic = ans_ids[:, i: i + chunk_size]
        logits = base.lm_head(hc).float()  # (1, c, V) fp32，仅存于前向/反向瞬间
        logp = torch.log_softmax(logits, dim=-1)
        parts.append(logp.gather(2, ic.unsqueeze(-1)).squeeze(-1).sum(dim=1))  # (1,)

    return torch.stack(parts).sum(dim=0) / max(1, L)


@torch.no_grad()
def compute_seq_logprob_ref(model, input_ids: torch.Tensor, answer_start: int,
                            chunk_size: int = 256) -> float:
    """reference 冻结模型的逐 token 平均 log-prob（no_grad，返回标量 float）。"""
    return compute_seq_logprob(model, input_ids, answer_start, chunk_size).item()


def dpo_loss(policy_chosen_lp, policy_rejected_lp,
             ref_chosen_lp: float, ref_rejected_lp: float, beta: float = 0.1) -> torch.Tensor:
    """DPO 损失。policy_*_lp 带梯度，ref_*_lp 是预计算的常量标量。"""
    ratio_chosen = policy_chosen_lp - ref_chosen_lp
    ratio_rejected = policy_rejected_lp - ref_rejected_lp
    return -F.logsigmoid(beta * (ratio_chosen - ratio_rejected)).mean()


def _lr_at(step: int, warmup_steps: int, total_steps: int, lr: float) -> float:
    if step < warmup_steps:
        return lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_dpo(
    model,
    tokenizer,
    dataset,
    *,
    output_dir: Path,
    epochs: int = 1,
    grad_accum: int = 4,
    lr: float = 5e-5,
    beta: float = 0.1,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    log_every: int = 5,
    device: str = "cuda",
) -> None:
    """DPO 训练循环。dataset 每项含 prompt_ids/chosen_ids/rejected_ids 与预计算的 ref log-prob。"""
    torch.manual_seed(seed)
    random.seed(seed)

    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = AdamW(trainable, lr=lr, weight_decay=weight_decay)

    steps_per_epoch = math.ceil(len(dataset) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    print(
        f"trainable={n_trainable} pairs={len(dataset)} "
        f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps} beta={beta}",
        flush=True,
    )

    model.train()
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(epochs):
        running_loss = 0.0
        running_steps = 0
        optimizer.zero_grad()

        for i, item in enumerate(loader):
            prompt_ids = item["prompt_ids"].to(device)
            chosen_ids = item["chosen_ids"].to(device)
            rejected_ids = item["rejected_ids"].to(device)

            # chosen / rejected 的完整序列与 answer 起始位置
            ans_start = prompt_ids.shape[1]
            chosen_seq = torch.cat([prompt_ids, chosen_ids], dim=1)
            rejected_seq = torch.cat([prompt_ids, rejected_ids], dim=1)

            policy_chosen_lp = compute_seq_logprob(model, chosen_seq, ans_start)
            policy_rejected_lp = compute_seq_logprob(model, rejected_seq, ans_start)

            loss = dpo_loss(
                policy_chosen_lp, policy_rejected_lp,
                float(item["ref_chosen_lp"].item()), float(item["ref_rejected_lp"].item()),
                beta,
            ) / grad_accum
            loss.backward()

            last = i + 1 == len(loader)
            if (i + 1) % grad_accum == 0 or last:
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                for pg in optimizer.param_groups:
                    pg["lr"] = _lr_at(global_step, warmup_steps, total_steps, lr)
                running_loss += loss.item() * grad_accum
                running_steps += 1

                if global_step % log_every == 0 or last:
                    avg = running_loss / running_steps
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[epoch {epoch + 1}/{epochs} step {global_step}/{total_steps}] "
                        f"loss={avg:.4f} lr={pg['lr']:.2e} {elapsed:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_steps = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"已保存 DPO LoRA adapter → {output_dir}", flush=True)
