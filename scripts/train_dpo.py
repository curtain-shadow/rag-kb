# -*- coding: utf-8 -*-
r"""DPO 微调 Qwen2.5-1.5B-Instruct（在 SFT LoRA 基础上做偏好对齐，RLAIF 离线版）。

偏好对数据：data/dpo_data.jsonl（每行 {"prompt":[system,user],"chosen":str,"rejected":str}），
由 scripts/gen_dpo_data.py 生成：对独立 query 用 SFT 模型两个 seed 各生成一版，judge 打分
构造 chosen/rejected（query 独立于 200 条评测集，防泄漏/自噬）。

训练流程：
1. 若 data/dpo_ref_logprob.json 不存在 → 用冻结的 SFT 模型（reference）预计算逐 token log-prob 缓存。
2. 从 SFT adapter 继续训练 policy LoRA，跑 DPO loss。

跑法：
    D:\profession\venv\Scripts\python.exe scripts\train_dpo.py [--epochs 1] [--lr 5e-5] [--beta 0.1]

产出：data/lora_qwen_rag_dpo/（adapter_model.safetensors + tokenizer），
评测用 src.llm.LocalModelClient(adapter_path=该目录) 与 SFT 对比。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.finetune.data import DPODataset, build_dpo_ids
from src.finetune.dpo import compute_seq_logprob_ref, train_dpo

BASE_MODEL = Path(r"D:\profession\models\Qwen2.5-1.5B-Instruct")
SFT_ADAPTER = Path(__file__).resolve().parent.parent / "data" / "lora_qwen_rag"
DPO_DATA = Path(__file__).resolve().parent.parent / "data" / "dpo_data.jsonl"
REF_CACHE = Path(__file__).resolve().parent.parent / "data" / "dpo_ref_logprob.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "lora_qwen_rag_dpo"


def _fingerprint(path: Path) -> str:
    """数据文件的 sha256 前 12 位——ref log-prob 缓存必须与「这份数据」绑定（P30）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _load_base_and_adapter(adapter_path: Path):
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda"}
    )
    model = PeftModel.from_pretrained(model, str(adapter_path))
    return model


def _load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
        tok.pad_token = tok.eos_token
    return tok


def precompute_ref_logprob(tokenizer, ref_model, max_length: int, device: str,
                           data_path: Path = DPO_DATA) -> dict:
    """冻结 SFT 模型逐条算 chosen/rejected 的 reference log-prob，返回缓存 dict。"""
    ref_chosen, ref_rejected = [], []
    with open(data_path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    t0 = __import__("time").perf_counter()
    for i, line in enumerate(lines):
        rec = json.loads(line)
        p_ids, c_ids = build_dpo_ids(tokenizer, rec["prompt"], rec["chosen"], max_length)
        _, r_ids = build_dpo_ids(tokenizer, rec["prompt"], rec["rejected"], max_length)
        prompt = torch.tensor([p_ids], dtype=torch.long, device=device)
        chosen = torch.tensor([c_ids], dtype=torch.long, device=device)
        rejected = torch.tensor([r_ids], dtype=torch.long, device=device)
        ref_chosen.append(compute_seq_logprob_ref(ref_model, torch.cat([prompt, chosen], 1), len(p_ids)))
        ref_rejected.append(compute_seq_logprob_ref(ref_model, torch.cat([prompt, rejected], 1), len(p_ids)))
        if (i + 1) % 20 == 0:
            print(f"  ref log-prob 预计算 {i + 1}/{len(lines)} "
                  f"({__import__('time').perf_counter() - t0:.0f}s)", flush=True)
    return {"ref_chosen": ref_chosen, "ref_rejected": ref_rejected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=4608)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precompute-only", action="store_true", help="只预计算 ref log-prob 缓存，不训练")
    ap.add_argument("--data", type=str, default=str(DPO_DATA), help="偏好对 jsonl 路径")
    ap.add_argument("--out", type=str, default=str(OUT_DIR), help="adapter 输出目录")
    ap.add_argument("--ref-cache", type=str, default="",
                    help="ref log-prob 缓存路径（空=按数据文件 sha256 命名，P30 根治）")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA，本脚本需要 NVIDIA GPU")
    data_path = Path(args.data)
    out_dir = Path(args.out)
    if not data_path.exists():
        raise SystemExit(f"偏好对数据不存在：{data_path}（先跑 scripts/gen_dpo_data.py）")
    # 缓存名与数据内容绑定：换数据 = 换缓存，杜绝「存在即复用」（P30）
    ref_cache_path = Path(args.ref_cache) if args.ref_cache else \
        data_path.parent / f"dpo_ref_logprob_{_fingerprint(data_path)}.json"
    n_lines = sum(1 for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip())

    tokenizer = _load_tokenizer()

    # 阶段 1：预计算 reference log-prob（冻结 SFT 模型）
    ref_cache = None
    if ref_cache_path.exists():
        ref_cache = json.loads(ref_cache_path.read_text(encoding="utf-8"))
        if len(ref_cache.get("ref_chosen", [])) != n_lines:
            print(f"缓存条数 {len(ref_cache['ref_chosen'])} ≠ 数据 {n_lines}，重算", flush=True)
            ref_cache = None
    if ref_cache is None:
        print(f"预计算 reference log-prob（冻结 SFT 模型）… {n_lines} 对", flush=True)
        ref_model = _load_base_and_adapter(SFT_ADAPTER)
        ref_model.eval()
        with torch.no_grad():
            ref_cache = precompute_ref_logprob(tokenizer, ref_model, args.max_length, "cuda", data_path)
        ref_cache_path.write_text(json.dumps(ref_cache, ensure_ascii=False), encoding="utf-8")
        print(f"ref log-prob 已缓存 → {ref_cache_path}", flush=True)
        del ref_model
        torch.cuda.empty_cache()
    else:
        print(f"复用 ref log-prob 缓存 {ref_cache_path}（{len(ref_cache['ref_chosen'])} 对）", flush=True)

    if args.precompute_only:
        print("--precompute-only：跳过训练", flush=True)
        return

    # 阶段 2：policy 从 SFT adapter 继续训，跑 DPO
    print("加载 policy 模型（base + SFT adapter，LoRA 可训）…", flush=True)
    model = _load_base_and_adapter(SFT_ADAPTER)
    for name, p in model.named_parameters():
        p.requires_grad = "lora" in name.lower()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训 LoRA 参数 {n_trainable}", flush=True)

    model.train()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    dataset = DPODataset(data_path, tokenizer, ref_cache, max_length=args.max_length)
    print(f"偏好对 {len(dataset)} 条", flush=True)

    train_dpo(
        model, tokenizer, dataset,
        output_dir=out_dir,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        lr=args.lr,
        beta=args.beta,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
