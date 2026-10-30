# -*- coding: utf-8 -*-
r"""对比 SFT vs SFT+DPO 两版 LoRA 在 200 条评测集上的端到端指标。

读已有评测结果文件（不重跑）：data/eval_results_lora.json（SFT）与 data/eval_results_dpo.json（DPO），
并排打印忠实度 / 相关性 / 引用准确率 / 引用覆盖率 / Hit@k，结论 = DPO 带来的净变化。

跑法：D:\profession\venv\Scripts\python.exe scripts\compare_sft_dpo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = Path(__file__).resolve().parent.parent / "data"
SFT = DATA / "eval_results_lora.json"
DPO = DATA / "eval_results_dpo.json"


def aggregate(path: Path) -> dict:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    n = len(items)
    faith = sum(r["faithfulness"] for r in items) / n
    rel = sum(r["relevance"] for r in items) / n
    cit_acc = sum(r["citation_accurate"] for r in items)
    cit_tot = sum(r["citation_total"] for r in items)
    cit_prec = cit_acc / cit_tot if cit_tot else 0.0
    cit_cov = sum(1 for r in items if r["has_citation"]) / n
    hit = {k: sum(1 for r in items if r["hit"][str(k)]) / n for k in (1, 3, 4)}
    return {"n": n, "faith": faith, "rel": rel, "cit_prec": cit_prec,
            "cit_cov": cit_cov, "hit": hit, "cit_acc": cit_acc, "cit_tot": cit_tot}


def main():
    for p, tag in [(SFT, "SFT"), (DPO, "DPO")]:
        if not p.exists():
            print(f"缺少结果文件 {p}（先跑 eval_rag.py 生成）")
            return

    a, b = aggregate(SFT), aggregate(DPO)
    assert a["n"] == b["n"], f"评测条数不一致：SFT={a['n']} DPO={b['n']}"

    rows = [
        ("忠实度 Faithfulness", f"{a['faith']:.1%}", f"{b['faith']:.1%}", f"{b['faith'] - a['faith']:+.1%}"),
        ("相关性 Relevance /5", f"{a['rel']:.2f}", f"{b['rel']:.2f}", f"{b['rel'] - a['rel']:+.2f}"),
        ("引用准确率 Cit.Prec", f"{a['cit_prec']:.1%}", f"{b['cit_prec']:.1%}", f"{b['cit_prec'] - a['cit_prec']:+.1%}"),
        ("引用覆盖率 Cit.Cov", f"{a['cit_cov']:.1%}", f"{b['cit_cov']:.1%}", f"{b['cit_cov'] - a['cit_cov']:+.1%}"),
        ("检索 Hit@1", f"{a['hit'][1]:.1%}", f"{b['hit'][1]:.1%}", "—（检索不变）"),
        ("检索 Hit@3", f"{a['hit'][3]:.1%}", f"{b['hit'][3]:.1%}", "—"),
        ("检索 Hit@4", f"{a['hit'][4]:.1%}", f"{b['hit'][4]:.1%}", "—"),
    ]

    w = max(len(r[0]) for r in rows) + 2
    lines = ["=" * 72, f"SFT vs SFT+DPO 对比（n={a['n']}，裁判=DeepSeek）", "=" * 72]
    lines.append("".ljust(w) + "SFT".ljust(18) + "DPO".ljust(18) + "Δ")
    for name, s, d, delta in rows:
        lines.append(name.ljust(w) + s.ljust(18) + d.ljust(18) + delta)
    lines.append("=" * 72)
    lines.append(f"引用准确率原始计数：SFT {a['cit_acc']}/{a['cit_tot']}，DPO {b['cit_acc']}/{b['cit_tot']}")
    lines.append("说明：检索/重排完全相同，仅生成端 LoRA 不同（SFT vs DPO 在 SFT 基础上继续偏好优化）。")

    table = "\n".join(lines)
    out = DATA / "eval_compare_sft_dpo.txt"
    out.write_text(table, encoding="utf-8")
    print(table)
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
