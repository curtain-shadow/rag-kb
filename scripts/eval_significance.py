# -*- coding: utf-8 -*-
"""E1：两次评测的统计显著性检验（按 qid 配对的 bootstrap + McNemar）。

为什么需要：n=200 时单指标 95% CI 约 ±3.5pp，只看差值（如 -3.9pp）无法判断
是模型差异还是采样噪声。配对检验利用「同一题、同一裁判」的结构，方差更小。

指标口径：
- 忠实度 / 相关性：连续值，按题目配对，bootstrap 10000 次求 Δ 的 95% CI 与 p 值；
- 引用准确率：按题目算「准确引用/总引用」，只取两边都有引用的题（分母不同，需配对）；
- 引用覆盖率 / Hit@k：二值指标，用 McNemar 精确检验（二项分布）。
- 注意：本脚本不重算指标，只比较两份 eval_results_*.json，因此要求两次评测的裁判与种子一致。

跑法：
    scripts\\run_d.bat scripts\\eval_significance.py --a data/eval_results_lora.json \
        --b data/eval_results_dpo_v3.json --out data/eval_significance_sft_vs_v3.txt
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def _load(path: Path) -> dict[str, dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    out: dict[str, dict] = {}
    for it in items:
        if int(it.get("run", 0)) != 0:
            continue
        out[str(it["id"])] = it
    return out


def _num(v):
    return float(v) if isinstance(v, (int, float)) else None


def _hit(it: dict, k: int) -> bool | None:
    h = it.get("hit")
    if not isinstance(h, dict):
        return None
    v = h.get(k, h.get(str(k)))
    return bool(v) if v is not None else None


def _cit_prec(it: dict) -> float | None:
    n = it.get("citation_total") or 0
    if n <= 0:
        return None
    return (it.get("citation_accurate") or 0) / n


def bootstrap_ci(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42):
    """配对 bootstrap：返回 (Δ均值, 95% CI 下界, 上界, 双侧 p)。"""
    assert len(a) == len(b) and a, "配对样本为空"
    n = len(a)
    diffs = [y - x for x, y in zip(a, b)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        stats.append(s / n)
    stats.sort()
    lo = stats[int(0.025 * n_boot)]
    hi = stats[int(0.975 * n_boot) - 1]
    # 双侧 bootstrap p：以 0 为中心的偏离程度
    n_le = sum(1 for x in stats if x <= 0)
    n_ge = sum(1 for x in stats if x >= 0)
    p = 2 * min(n_le, n_ge) / n_boot
    return obs, lo, hi, min(1.0, p)


def mcnemar_exact(pairs: list[tuple[bool, bool]]) -> tuple[int, int, float]:
    """配对二值指标：返回 (a-only 为真数 b, b-only 为真数 c, 精确检验 p)。"""
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = max(b, c)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="基线结果 json（如 SFT）")
    ap.add_argument("--b", required=True, help="对比结果 json（如 DPO-v3）")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    A = _load(Path(args.a))
    B = _load(Path(args.b))
    ids = sorted(set(A) & set(B))
    if not ids:
        raise SystemExit("两份结果没有共同 qid，无法配对")
    only_a, only_b = len(A) - len(ids), len(B) - len(ids)

    L: list[str] = []
    L.append("=" * 78)
    L.append(f"配对显著性检验：{args.name_a} vs {args.name_b}")
    L.append(f"A={args.a}  B={args.b}")
    L.append(f"配对题数={len(ids)}；仅 A 有 {only_a}，仅 B 有 {only_b}")
    L.append("=" * 78)

    def cont_row(label: str, getter):
        xs, ys = [], []
        for qid in ids:
            u, v = getter(A[qid]), getter(B[qid])
            if u is None or v is None:
                continue
            xs.append(u)
            ys.append(v)
        if len(xs) < 5:
            L.append(f"{label:<20}样本不足（n={len(xs)}），跳过")
            return
        obs, lo, hi, p = bootstrap_ci(xs, ys, args.boot)
        sig = "显著" if p < 0.05 else "不显著"
        L.append(f"{label:<20}n={len(xs):<4} Δ={obs:+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}  {sig}")

    cont_row("忠实度", lambda it: _num(it.get("faithfulness")))
    cont_row("相关性(/5)", lambda it: _num(it.get("relevance")))
    cont_row("引用准确率", _cit_prec)

    def bin_row(label: str, getter):
        pairs = []
        for qid in ids:
            u, v = getter(A[qid]), getter(B[qid])
            if u is None or v is None:
                continue
            pairs.append((bool(u), bool(v)))
        if not pairs:
            L.append(f"{label:<20}无数据")
            return
        b, c, p = mcnemar_exact(pairs)
        rate_a = sum(1 for x, _ in pairs if x) / len(pairs)
        rate_b = sum(1 for _, y in pairs if y) / len(pairs)
        sig = "显著" if p < 0.05 else "不显著"
        L.append(f"{label:<20}n={len(pairs):<4} {rate_a:.1%} → {rate_b:.1%}  "
                 f"(A独有真 {b}, B独有真 {c})  p={p:.4f}  {sig}")

    bin_row("引用覆盖率", lambda it: (it.get("has_citation") if "has_citation" in it else
                                     (_cit_prec(it) is not None)))
    bin_row("Hit@1", lambda it: _hit(it, 1))
    bin_row("Hit@3", lambda it: _hit(it, 3))

    L.append("-" * 78)
    L.append("解读：p<0.05 才说「有差异」；不显著时只能说「没检出差异」。")
    L.append("引用准确率按题目算，只含两边都有引用的题，与汇总口径（按引用条数）不同。")
    text = "\n".join(L)
    print(text)
    out = Path(args.out) if args.out else Path(args.b).parent / "eval_significance.txt"
    out.write_text(text, encoding="utf-8")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
