# -*- coding: utf-8 -*-
"""域外（OOD）三路对比：base / SFT / DPO，并给出 95% 置信区间。

为什么必须带区间：n=50 时比例类指标的 95% CI 约 ±8~14pp，
只看点估计（如 SFT 89.3% vs DPO 98.7%）很容易把噪声当成结论。

口径说明（与 eval_rag.py 的报告保持一致）：
- 忠实度按「原子陈述」汇总，不是按题目，所以有效样本量是陈述数而不是 50；
- 相关性是每题 1-5 分，按题目算均值，CI 用 t 近似（n=50 → z=2.01）；
- 引用覆盖率 = 含引用的答案 / 总答案，按题目算；
- 引用准确率 = 准确引用 / 总引用，按引用条数算——**覆盖率为 0 的后端这个数字没有意义**，
  脚本会显式标注，避免把 base 的「1/1=100%」当成成绩。

跑法：scripts\\run_d.bat scripts\\compare_ood.py [--dir data] [--tag ood]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """比例的 Wilson 置信区间（小样本比正态近似稳）。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def _mean_ci(xs: list[float], z: float = 2.01) -> tuple[float, float, float]:
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return (m, m - z * se, m + z * se)


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    stmts = sum(len(i.get("statements") or []) for i in items)
    stmts_ok = sum(
        1 for i in items for s in (i.get("statements") or []) if s.get("grounded")
    )
    # 与 eval_rag.py 报告同口径：先算每题忠实度，再对题目取平均（历史数字都是这么来的）
    faith_items = [float(i["faithfulness"]) for i in items if i.get("faithfulness") is not None]
    rel = [float(i["relevance"]) for i in items if i.get("relevance") is not None]
    n_cit_tot = sum(i.get("citation_total", 0) or 0 for i in items)
    n_cit_acc = sum(i.get("citation_accurate", 0) or 0 for i in items)
    n_with_cit = sum(1 for i in items if i.get("has_citation"))
    return {
        "n_items": len(items),
        "faith_k": stmts_ok,
        "faith_n": stmts,
        "faith_items": faith_items,
        "rel": rel,
        "cit_acc": n_cit_acc,
        "cit_tot": n_cit_tot,
        "cit_cov_k": n_with_cit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=str(ROOT / "data"))
    ap.add_argument("--tag", type=str, default="ood")
    ap.add_argument("--out", type=str, default="", help="对比结果输出 txt（空=data/eval_compare_ood.txt）")
    args = ap.parse_args()

    d = Path(args.dir)
    names = ["base", "sft", "dpo"]
    stats = {}
    for nm in names:
        p = d / f"eval_results_{args.tag}_{nm}.json"
        if not p.exists():
            print(f"[跳过] 缺文件 {p}")
            continue
        stats[nm] = summarize(p)
    if not stats:
        raise SystemExit("没有可对比的结果文件")

    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"域外（OOD）三路对比  评测集={args.tag}  裁判=DeepSeek  temperature=0")
    lines.append("=" * 78)
    head = f"{'指标':<22}" + "".join(f"{nm.upper():>16}" for nm in stats)
    lines.append(head)
    lines.append("-" * 78)

    # 忠实度：主口径与 eval_rag.py 一致（按题目平均），括号里给按陈述汇总（pooled）作交叉验证
    row = f"{'忠实度 Faithfulness':<22}"
    for nm, s in stats.items():
        m, lo, hi = _mean_ci(s["faith_items"])
        row += f"{m * 100:>7.1f}% [{lo * 100:>3.0f},{hi * 100:>3.0f}]"
    lines.append(row)
    row = f"{'  └ 按陈述汇总':<22}"
    for nm, s in stats.items():
        k, n = s["faith_k"], s["faith_n"]
        row += f"{k / n * 100:>7.1f}%  (n={n})" if n else f"{'-':>16}"
    lines.append(row)

    # 相关性（按题目）
    row = f"{'相关性 Relevance /5':<22}"
    for nm, s in stats.items():
        m, lo, hi = _mean_ci(s["rel"])
        row += f"{m:>7.2f} [{lo:>3.1f},{hi:>3.1f}]"
    lines.append(row)

    # 引用准确率（按引用条数）；引用少于 5 条的样本不具可比性，单独标注
    row = f"{'引用准确率 Cit.Prec':<22}"
    for nm, s in stats.items():
        k, n = s["cit_acc"], s["cit_tot"]
        if n < 5:
            cell = "-" if n == 0 else f"{k}/{n} 样本过少"
            row += f"{cell:>16}"
            continue
        lo, hi = _wilson(k, n)
        row += f"{k / n * 100:>7.1f}% [{lo * 100:>3.0f},{hi * 100:>3.0f}]"
    lines.append(row)
    lines.append(f"{'  (引用总数)':<22}" + "".join(f"{s['cit_tot']:>16}" for s in stats.values()))

    # 引用覆盖率（按题目）
    row = f"{'引用覆盖率 Cit.Cov':<22}"
    for nm, s in stats.items():
        k, n = s["cit_cov_k"], s["n_items"]
        lo, hi = _wilson(k, n)
        row += f"{k / n * 100:>7.1f}% [{lo * 100:>3.0f},{hi * 100:>3.0f}]"
    lines.append(row)

    lines.append("-" * 78)
    lines.append("口径与注意：")
    lines.append("  · 忠实度主口径＝按题目平均（与 eval_rag.py 历史报告一致，n=50，t 近似 CI）；")
    lines.append("    『按陈述汇总』是把全部原子陈述合并后计算，样本量更大但会被长答案题主导，仅作交叉验证")
    lines.append("  · 相关性/覆盖率按题目计（n=50），CI 用 t 近似 z=2.01")
    lines.append("  · 引用准确率按引用条数计；某后端引用极少或无引用时该值不可比（已标『无引用』）")
    lines.append("  · n=50 时单题层面的差异多在噪声内，**显著与否看区间是否重叠**，不要只读点估计")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    out = Path(args.out) if args.out else d / f"eval_compare_{args.tag}.txt"
    out.write_text(text, encoding="utf-8")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
