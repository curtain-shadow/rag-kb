# -*- coding: utf-8 -*-
"""SFT vs DPO-v3 同题对比（支持只比较评测集前 N 条，用于时间受限的快速验收）。

为什么按 qid 对齐：两次评测必须跑同一批题才有可比性；
--limit N 时只取 eval_set 前 N 个 id，两边都按这些 id 过滤。

跑法：
    scripts\\run_d.bat scripts\\compare_v3.py --a data/eval_results_lora.json \
        --b data/eval_results_dpo_v3_60.json --limit 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_ood import _mean_ci, _wilson


def _load(path: Path, ids: set[str] | None) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    if ids is not None:
        items = [i for i in items if i["id"] in ids]
    # 同一 qid 多 run 时只取 run=0，避免重复加权
    items = [i for i in items if int(i.get("run", 0)) == 0]
    return items


def _stat(items: list[dict]) -> dict:
    return {
        "n": len(items),
        "faith": [float(i["faithfulness"]) for i in items if i.get("faithfulness") is not None],
        "rel": [float(i["relevance"]) for i in items if i.get("relevance") is not None],
        "cit_acc": sum(i.get("citation_accurate", 0) or 0 for i in items),
        "cit_tot": sum(i.get("citation_total", 0) or 0 for i in items),
        "cov_k": sum(1 for i in items if i.get("has_citation")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="SFT 结果 json")
    ap.add_argument("--b", required=True, help="DPO v3 结果 json")
    ap.add_argument("--limit", type=int, default=0, help="只比较 eval_set 前 N 条（0=全部交集）")
    ap.add_argument("--eval-set", default=str(Path(__file__).resolve().parent.parent / "data" / "eval_set.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--name-a", default="SFT", help="A 路显示名（默认 SFT）")
    ap.add_argument("--name-b", default="DPO-v3", help="B 路显示名（默认 DPO-v3）")
    args = ap.parse_args()

    ids = None
    if args.limit > 0:
        ev = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
        ids = {i["id"] for i in ev["items"][: args.limit]}

    a = _stat(_load(Path(args.a), ids))
    b = _stat(_load(Path(args.b), ids))
    if a["n"] == 0 or b["n"] == 0:
        raise SystemExit(f"可比样本不足：A={a['n']} B={b['n']}")

    L = []
    L.append("=" * 74)
    L.append(f"{args.name_a} vs {args.name_b}   n={a['n']} 题（{'前 %d 条' % args.limit if ids else '全部交集'}）")
    L.append("=" * 74)
    L.append(f"{'指标':<24}{args.name_a:>20}{args.name_b:>20}{'Δ':>10}")
    L.append("-" * 74)

    ma, la, ua = _mean_ci(a["faith"])
    mb, lb, ub = _mean_ci(b["faith"])
    L.append(f"{'忠实度 Faithfulness':<24}{ma * 100:>9.1f}% [{la * 100:.0f},{ua * 100:.0f}]"
             f"{mb * 100:>10.1f}% [{lb * 100:.0f},{ub * 100:.0f}]{(mb - ma) * 100:>+10.1f}pp")

    ma, la, ua = _mean_ci(a["rel"])
    mb, lb, ub = _mean_ci(b["rel"])
    L.append(f"{'相关性 Relevance /5':<24}{ma:>9.2f} [{la:.1f},{ua:.1f}]"
             f"{mb:>10.2f} [{lb:.1f},{ub:.1f}]{mb - ma:>+10.2f}")

    ka, na = a["cit_acc"], a["cit_tot"]
    kb, nb = b["cit_acc"], b["cit_tot"]
    sa = f"{ka / na * 100:.1f}%" if na else "无引用"
    sb = f"{kb / nb * 100:.1f}%" if nb else "无引用"
    ca = f"[{_wilson(ka, na)[0] * 100:.0f},{_wilson(ka, na)[1] * 100:.0f}]" if na >= 5 else ""
    cb = f"[{_wilson(kb, nb)[0] * 100:.0f},{_wilson(kb, nb)[1] * 100:.0f}]" if nb >= 5 else ""
    ds = f"{(kb / nb - ka / na) * 100:+.1f}pp" if na and nb else "-"
    L.append(f"{'引用准确率 Cit.Prec':<24}{sa:>9}{ca:>11}{sb:>10}{cb:>11}{ds:>10}")
    L.append(f"{'  (准确/总引用)':<24}{f'{ka}/{na}':>20}{f'{kb}/{nb}':>20}")

    la_, ha_ = _wilson(a["cov_k"], a["n"])
    lb_, hb_ = _wilson(b["cov_k"], b["n"])
    L.append(f"{'引用覆盖率 Cit.Cov':<24}{a['cov_k'] / a['n'] * 100:>9.1f}%[{la_ * 100:.0f},{ha_ * 100:.0f}]"
             f"{b['cov_k'] / b['n'] * 100:>10.1f}%[{lb_ * 100:.0f},{hb_ * 100:.0f}]"
             f"{(b['cov_k'] / b['n'] - a['cov_k'] / a['n']) * 100:>+10.1f}pp")

    L.append("-" * 74)
    L.append("注意：n 较小时（如 60）单指标 CI 约 ±5~10pp，看区间是否重叠，别只读点估计。")
    text = "\n".join(L)
    print(text)
    out = Path(args.out) if args.out else Path(args.b).parent / "eval_compare_v3.txt"
    out.write_text(text, encoding="utf-8")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
