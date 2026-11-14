# -*- coding: utf-8 -*-
"""失败分类：把端到端评测的失败样本归因到「检索 / 重排 / 生成 / 引用 / 相关性」哪一级。

为什么做：端到端分数只能告诉你「掉了」，不能告诉你「哪一级掉的」。
单轮级联 RAG 的误差不可逆——上游没召回，下游再强也救不回来。
按流水线顺序归因，才能决定下一步该优化哪一级，而不是拍脑袋加模块。

分类优先级（先坏先算，一道题只记第一个主因）：
1. 检索未命中   gold 父块不在重排 top-4
2. 生成不忠实   忠实度 < 0.8（原子陈述有编造）
3. 引用错配     有引用但存在不准确引用
4. 无引用       非拒答且答案里没有 [i]
5. 误拒答       答「资料不足」但评测集本身有参考答案
6. 答非所问     相关性 <= 3
7. 其余视为通过

跑法：
    scripts\\run_d.bat scripts\\analyze_failures.py --file data/eval_results_lora.json --tag sft
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.refusal_rules import REFUSAL_RE  # noqa: E402  拒答判定口径与 eval_refusal.py 共用

ROOT = Path(__file__).resolve().parent.parent

CATS = [
    ("retrieval_miss", "检索未命中（gold 不在 top-4）"),
    ("unfaithful", "生成不忠实（忠实度 < 0.8）"),
    ("citation_bad", "引用错配（有不准确引用）"),
    ("no_citation", "无引用（非拒答）"),
    ("false_refusal", "误拒答（有资料却答资料不足）"),
    ("low_relevance", "答非所问（相关性 ≤ 3）"),
]


def _hit(it: dict, k: int) -> bool:
    h = it.get("hit")
    if not isinstance(h, dict):
        return False
    return bool(h.get(k, h.get(str(k), False)))


def classify(it: dict) -> str | None:
    faith = float(it.get("faithfulness") or 0.0)
    rel = float(it.get("relevance") or 0)
    cit_total = it.get("citation_total") or 0
    cit_acc = it.get("citation_accurate") or 0
    has_cit = bool(it.get("has_citation"))
    answer = it.get("answer") or ""
    refusal = bool(REFUSAL_RE.search(answer))

    if not _hit(it, 4):
        return "retrieval_miss"
    if faith < 0.8:
        return "unfaithful"
    if cit_total > 0 and cit_acc < cit_total:
        return "citation_bad"
    if not has_cit:
        return "false_refusal" if refusal else "no_citation"
    if refusal:
        return "false_refusal"
    if rel <= 3:
        return "low_relevance"
    return None


def _snippet(s: str, n: int = 60) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s[:n] + ("…" if len(s) > n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="eval_results_*.json")
    ap.add_argument("--tag", default="", help="输出文件名后缀（空=取文件名）")
    ap.add_argument("--show", type=int, default=5, help="每类展示几个例子")
    args = ap.parse_args()

    path = Path(args.file)
    data = json.loads(path.read_text(encoding="utf-8"))
    items = [it for it in data["items"] if int(it.get("run", 0)) == 0]
    n = len(items)
    if not n:
        raise SystemExit("没有 run=0 的样本")

    counts = Counter()
    examples: dict[str, list[dict]] = {k: [] for k, _ in CATS}
    by_qid: dict[str, str] = {}
    for it in items:
        cat = classify(it)
        if cat is None:
            counts["pass"] += 1
            continue
        counts[cat] += 1
        by_qid[it["id"]] = cat
        if len(examples[cat]) < args.show:
            examples[cat].append(it)

    tag = args.tag or path.stem.replace("eval_results_", "")
    L: list[str] = []
    L.append("=" * 78)
    L.append(f"失败分类：{path.name}   n={n}   run=0")
    L.append("=" * 78)
    L.append(f"{'分类':<28}{'数量':>6}{'占比':>8}")
    L.append("-" * 78)
    for key, label in CATS:
        c = counts.get(key, 0)
        L.append(f"{label:<28}{c:>6}{c / n * 100:>7.1f}%")
    L.append(f"{'通过（主因不在以上）':<28}{counts.get('pass', 0):>6}{counts.get('pass', 0) / n * 100:>7.1f}%")

    # 交叉归因：检索失败对下游指标的影响
    miss = [it for it in items if not _hit(it, 4)]
    low_faith = [it for it in items if float(it.get("faithfulness") or 0) < 0.9]
    cit_bad = [it for it in items
               if (it.get("citation_total") or 0) > 0 and (it.get("citation_accurate") or 0) < (it.get("citation_total") or 0)]
    low_rel = [it for it in items if float(it.get("relevance") or 0) <= 3]
    L.append("-" * 78)
    L.append("交叉归因（分母为该问题的样本数）：")
    for name, pool in (("检索未命中", miss), ("忠实度<90%", low_faith),
                       ("有错误引用", cit_bad), ("相关性≤3", low_rel)):
        if not pool:
            L.append(f"  {name:<12} 0 条")
            continue
        hit4 = sum(1 for it in pool if _hit(it, 4))
        L.append(f"  {name:<12} {len(pool):>3} 条；其中检索 top-4 命中 {hit4} 条"
                 f"（{hit4 / len(pool) * 100:.0f}%），未命中 {len(pool) - hit4} 条")

    L.append("")
    for key, label in CATS:
        exs = examples.get(key) or []
        if not exs:
            continue
        L.append(f"[{label}]")
        for it in exs:
            L.append(f"  {it['id']}  忠={float(it.get('faithfulness') or 0):.0%} "
                     f"相={it.get('relevance')}/5 引={it.get('citation_accurate', 0)}/{it.get('citation_total', 0)} "
                     f"hit1={int(_hit(it, 1))} hit4={int(_hit(it, 4))}  {_snippet(it.get('query'))}")
        L.append("")

    L.append("-" * 78)
    L.append("失败 qid：" + " ".join(sorted(by_qid)))
    text = "\n".join(L)
    print(text)
    out = ROOT / "data" / f"failure_analysis_{tag}.txt"
    out.write_text(text, encoding="utf-8")
    js = ROOT / "data" / f"failure_analysis_{tag}.json"
    js.write_text(json.dumps({"file": str(path), "n": n, "counts": dict(counts), "by_qid": by_qid},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {out} 与 {js}")


if __name__ == "__main__":
    main()
