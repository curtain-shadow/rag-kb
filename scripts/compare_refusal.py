# -*- coding: utf-8 -*-
"""两个 adapter 的拒答表现配对比较（同一批题，McNemar 精确检验）。

为什么用配对：两份结果跑的是同一批 qid、同一套检索，只有生成模型不同。
逐题看「A 拒 B 不拒」和「B 拒 A 不拒」这两类不一致对，比拿两个独立比例相减灵敏得多；
样本小（20~30 条）时尤其如此。

跑法：
    scripts\\run_d.bat scripts/compare_refusal.py --a data/refusal_baseline.json \
        --b data/refusal_p2.json --name-a SFT-baseline --name-b SFT+P2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_ood import _wilson
from scripts.refusal_rules import is_refusal


def _load(path: Path) -> dict[str, dict]:
    """读结果并按当前 refusal_rules 重算拒答标志。

    历史 JSON 里的 refused 是评测当时用旧正则写的；判定规则一旦修正（如补繁体），
    直接读旧字段会让两版结果用两套口径比较。这里统一从 answer 原文重算。
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = {r["id"]: r for r in data["items"] if "error" not in r}
    for r in recs.values():
        if "answer" in r:
            r["refused"] = is_refusal(r["answer"])
        if "control_answer" in r:
            r["control_refused"] = is_refusal(r["control_answer"])
    return recs


def _mcnemar_exact(b: int, c: int) -> float:
    """两分类配对 McNemar 的双侧精确 p 值（不一致对 b、c，原假设 0.5/0.5）。"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _rate_line(label: str, recs: list[dict], key: str) -> str:
    n = len(recs)
    k = sum(1 for r in recs if r.get(key))
    lo, hi = _wilson(k, n)
    pct = f"{k / n * 100:.1f}%" if n else "-"
    return f"{label:<28}{f'{k}/{n}':>8}{pct:>10}{f'[{lo * 100:.1f}, {hi * 100:.1f}]':>16}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="A 路结果 json")
    ap.add_argument("--b", required=True, help="B 路结果 json")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ra, rb = _load(Path(args.a)), _load(Path(args.b))
    ids = sorted(set(ra) & set(rb))
    if not ids:
        raise SystemExit("两份结果没有共同 qid，无法配对比较")
    a = [ra[i] for i in ids]
    b = [rb[i] for i in ids]

    L = ["=" * 78,
         f"拒答配对比较：{args.name_a} vs {args.name_b}   共同题 {len(ids)} 条",
         "=" * 78,
         f"{'':<28}{'比例':>8}{'百分比':>10}{'95% CI':>16}",
         "-" * 78,
         _rate_line(f"{args.name_a} 不可答组拒答", a, "refused"),
         _rate_line(f"{args.name_b} 不可答组拒答", b, "refused")]

    only_a = [r for r in ids if ra[r].get("refused") and not rb[r].get("refused")]
    only_b = [r for r in ids if rb[r].get("refused") and not ra[r].get("refused")]
    both = sum(1 for r in ids if ra[r].get("refused") and rb[r].get("refused"))
    p = _mcnemar_exact(len(only_a), len(only_b))
    L.append("-" * 78)
    L.append(f"配对不一致：仅在 {args.name_a} 拒 {len(only_a)} 条 / 仅在 {args.name_b} 拒 {len(only_b)} 条"
             f"（两边都拒 {both} 条）")
    L.append(f"McNemar 精确检验：p = {p:.3f}   "
             f"{'有显著差异' if p < 0.05 else '未检出差异（不等于没有差异，只是样本量不足以判定）'}")

    # 可答对照组：误拒率，拒答能力不能靠「见谁都说资料不足」换来
    ctl = [r for r in ids if "control_refused" in ra[r] and "control_refused" in rb[r]]
    if ctl:
        ca = [ra[r] for r in ctl]
        cb = [rb[r] for r in ctl]
        fa = [r for r in ctl if ra[r]["control_refused"] and not rb[r]["control_refused"]]
        fb = [r for r in ctl if rb[r]["control_refused"] and not ra[r]["control_refused"]]
        p2 = _mcnemar_exact(len(fa), len(fb))
        L.append("")
        L.append(_rate_line(f"{args.name_a} 可答组误拒", ca, "control_refused"))
        L.append(_rate_line(f"{args.name_b} 可答组误拒", cb, "control_refused"))
        L.append(f"  配对不一致 {len(fa)}/{len(fb)}，McNemar p = {p2:.3f}")

    L.append("")
    L.append("逐条翻转（只列不一致的题，便于人工看是不是误拒）：")
    for r in ids:
        xa, xb = ra[r].get("refused"), rb[r].get("refused")
        if xa == xb:
            continue
        who = args.name_b if xb else args.name_a
        L.append(f"  [{r}] 只有 {who} 拒：{ra[r]['query'][:40]}")
    L.append("")
    L.append("口径提醒：绝对比例受池子大小限制（n≈25~30 时 CI 约 ±18pp）；")
    L.append("决策看配对 p 值与逐条翻转内容，不要只看两个百分比差几 pp。")

    text = "\n".join(L)
    print(text)
    out = Path(args.out) if args.out else Path(args.b).parent / "refusal_compare.txt"
    out.write_text(text, encoding="utf-8")
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
