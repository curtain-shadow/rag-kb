# -*- coding: utf-8 -*-
"""拒答门控可行性：检索侧信号能否区分「资料能答」与「资料不足」。

背景：SFT 加负样本的学习曲线在 16.7%~31% 之间陡崖（见 UPGRADE_PLAN 4c），
拒答正确率和误拒率同步上升。本脚本验证另一条不重训的路线：
用检索置信度（rerank 分数 / 候选密度）做门控——低于阈值直接拒答，不进生成。

口径：沿用拒答评测的 35 条真不可答池，以及同 35 条 query 的正常检索作为可答对照。
不可答条件 = 正常召回后剔除 gold 父块再重排（与 eval_refusal.py 完全一致），
可答条件 = 不剔除。两组是同一批 query 的配对样本。

输出：每个信号的 AUC、最佳阈值下的 TPR（该拒的拒了）/ FPR（可答的被误拒）。

跑法：
    scripts\\run_d.bat scripts/gate_feasibility.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import ParentChildChunker
from src.parsing import get_parser
from src.retrieval import CrossEncoderReranker, HybridRetriever

EVAL_SET = ROOT / "data" / "eval_set.json"
POOL = ROOT / "data" / "refusal_pool.json"
OUT_TXT = ROOT / "data" / "gate_feasibility.txt"


def _dedupe_parents(children):
    seen: set[str] = set()
    out = []
    for c in children:
        if c.parent_chunk_id in seen:
            continue
        seen.add(c.parent_chunk_id)
        out.append(c)
    return out


def _auc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney U 形式的 AUC：pos 应普遍更高时为 1。"""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # 秩（平均秩处理并列）
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_pos = sum(r for r, (_, lab) in zip(ranks, allv) if lab == 1)
    n1, n0 = len(pos), len(neg)
    return (rank_pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def _best_threshold(pos: list[float], neg: list[float], higher_pos: bool):
    """在候选阈值上取 Youden J 最大者；返回 (阈值, TPR, FPR)。"""
    vals = sorted(set(pos + neg))
    best = (None, -1.0, 0.0, 0.0)
    for t in vals:
        if higher_pos:
            tp = sum(v >= t for v in pos) / len(pos)
            fp = sum(v >= t for v in neg) / len(neg)
        else:
            tp = sum(v <= t for v in pos) / len(pos)
            fp = sum(v <= t for v in neg) / len(neg)
        j = tp - fp
        if j > best[1]:
            best = (t, j, tp, fp)
    return best[0], best[2], best[3]


def _threshold_at_fpr(pos: list[float], neg: list[float], lower_pos: bool, max_fpr: float = 0.05):
    """在 FPR<=max_fpr 约束下取 TPR 最大的阈值；无可行阈值返回 None。"""
    best = None
    for t in sorted(set(pos + neg)):
        if lower_pos:
            tp = sum(v <= t for v in pos) / len(pos)
            fp = sum(v <= t for v in neg) / len(neg)
        else:
            tp = sum(v >= t for v in pos) / len(pos)
            fp = sum(v >= t for v in neg) / len(neg)
        if fp <= max_fpr + 1e-12 and (best is None or tp > best[1]):
            best = (t, tp, fp)
    return best


def _cv_threshold(rows, key: str, k: int = 5, seed: int = 0, max_fpr: float = 0.05):
    """K 折交叉验证：在训练折上按 FPR<=5% 选阈值，在留出折上测 TPR/FPR。"""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    tps, fps = [], []
    for f in range(k):
        held = set(folds[f])
        train = [rows[i] for i in idx if i not in held]
        test = [rows[i] for i in folds[f]]
        if not test:
            continue
        tp_v = [r["unanswerable"][key] for r in train]
        fp_v = [r["control"][key] for r in train]
        auc = _auc(tp_v, fp_v)
        lower = auc < 0.5
        th = _threshold_at_fpr(tp_v, fp_v, lower, max_fpr)
        if th is None:
            continue
        t = th[0]
        if lower:
            tps.append(sum(r["unanswerable"][key] <= t for r in test) / len(test))
            fps.append(sum(r["control"][key] <= t for r in test) / len(test))
        else:
            tps.append(sum(r["unanswerable"][key] >= t for r in test) / len(test))
            fps.append(sum(r["control"][key] >= t for r in test) / len(test))
    if not tps:
        return None
    return sum(tps) / len(tps), sum(fps) / len(fps)


def _signals(parents, ranked):
    """从一次检索里抽取门控信号。ranked = [(parent, score), ...] 已按分数降序取 top-k。"""
    scores = [s for _, s in ranked]
    return {
        "n_parents": len(parents),
        "top1": scores[0] if scores else float("nan"),
        "top4_min": scores[-1] if scores else float("nan"),
        "mean4": sum(scores) / len(scores) if scores else float("nan"),
        "gap": (scores[0] - scores[-1]) if len(scores) > 1 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(POOL))
    ap.add_argument("--eval-set", default=str(EVAL_SET))
    ap.add_argument("--out", default=str(OUT_TXT))
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--rerank-k", type=int, default=4)
    ap.add_argument("--cv", type=int, default=5, help="交叉验证折数（0=跳过）")
    ap.add_argument("--fpr-limit", type=int, default=0,
                    help="在评测集前 N 条可答题上测误拦率（0=跳过，建议 200）")
    args = ap.parse_args()

    eval_data = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    items = {it["id"]: it for it in eval_data["items"]}
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    qids = pool["qids"]

    corpus = Path(eval_data.get("corpus") or ROOT / "data" / "docs" / "wiki_zh_sample.md")
    doc = get_parser(corpus).parse(corpus)
    children, _ = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    idx2pid = {}
    for c in children:
        idx2pid.setdefault(c.metadata["parent_index"], c.parent_chunk_id)

    retriever = HybridRetriever(children)
    reranker = CrossEncoderReranker()

    rows = []
    for n, qid in enumerate(qids, 1):
        it = items[qid]
        query = it["query"]
        gold_pid = idx2pid.get(it["gold_parent_index"], "")
        if not gold_pid:
            print(f"[{n}/{len(qids)}] {qid} gold 映射失败，跳过", flush=True)
            continue
        cands = retriever.retrieve(query, top_k=args.top_k)
        parents = _dedupe_parents([c for c, _ in cands])

        # 可答对照：保留 gold
        scores = reranker.rerank(query, [p.parent_text for p in parents])
        ranked = sorted(zip(parents, scores), key=lambda x: -x[1])[: args.rerank_k]
        ctrl = _signals(parents, ranked)

        # 不可答：剔除 gold 后重排
        kept = [p for p in parents if p.parent_chunk_id != gold_pid]
        if not kept:
            print(f"[{n}/{len(qids)}] {qid} 剔除 gold 后无候选，跳过", flush=True)
            continue
        scores = reranker.rerank(query, [p.parent_text for p in kept])
        ranked = sorted(zip(kept, scores), key=lambda x: -x[1])[: args.rerank_k]
        neg = _signals(kept, ranked)

        rows.append({"id": qid, "control": ctrl, "unanswerable": neg})
        print(f"[{n}/{len(qids)}] {qid} control_top1={ctrl['top1']:.3f} "
              f"unans_top1={neg['top1']:.3f}", flush=True)

    keys = ["top1", "top4_min", "mean4", "gap", "n_parents"]
    lines = []
    lines.append("=" * 78)
    lines.append("拒答门控可行性：检索侧信号对「可答 / 不可答」的区分度")
    lines.append(f"样本：{len(rows)} 条 query × 2 条件（配对）；信号取 top-{args.rerank_k} 重排分数")
    lines.append("=" * 78)
    lines.append(f"{'信号':<12}{'区分AUC':>9}{'方向':>10}{'阈值@FPR<=5%':>14}{'TPR':>8}{'FPR':>8}")
    lines.append("-" * 78)
    summary = {}
    for k in keys:
        pos = [r["unanswerable"][k] for r in rows]
        neg = [r["control"][k] for r in rows]
        a = _auc(pos, neg)
        lower_pos = a < 0.5
        better = max(a, 1 - a)
        th = _threshold_at_fpr(pos, neg, lower_pos, 0.05)
        t, tpr, fpr = th if th else (None, 0.0, 1.0)
        summary[k] = {"auc": a, "auc_discriminative": better, "lower_is_unanswerable": lower_pos,
                      "threshold_at_fpr5": t, "tpr_at_fpr5": tpr, "fpr_at_fpr5": fpr}
        arrow = "低=不可答" if lower_pos else "高=不可答"
        tstr = f"{t:.3f}" if t is not None else "无"
        lines.append(f"{k:<12}{better:>9.3f}{arrow:>10}{tstr:>14}{tpr:>8.1%}{fpr:>8.1%}")
    lines.append("-" * 78)
    lines.append("读法：区分AUC=1.0 表示该信号完全可分、0.5 表示无区分力。")
    lines.append("      阈值在「FPR<=5%」约束下选取，TPR=不可答组被拦下的比例，FPR=可答组被误拦的比例。")

    # 交叉验证：阈值不在测试折上选，避免 in-sample 高估
    if args.cv >= 2:
        cv = _cv_threshold(rows, "top1", k=args.cv, max_fpr=0.05)
        if cv:
            lines.append(f"{args.cv} 折交叉验证（top1）：留出折上 TPR={cv[0]:.1%}  FPR={cv[1]:.1%}")
        summary["cv_top1"] = {"tpr": cv[0], "fpr": cv[1]} if cv else None

    # 在另一批可答题上测误拦率：阈值固定，样本不同 → 真正的 out-of-sample
    if args.fpr_limit > 0:
        t = summary["top1"]["threshold_at_fpr5"]
        lower = summary["top1"]["lower_is_unanswerable"]
        if t is None:
            lines.append("域内可答题误拦：top1 在 FPR<=5% 下无阈值，跳过")
        else:
            pool_ids = set(qids)
            ok_items = [it for it in eval_data["items"] if it["id"] not in pool_ids][: args.fpr_limit]
            n_gate = 0
            for n, it in enumerate(ok_items, 1):
                cands = retriever.retrieve(it["query"], top_k=args.top_k)
                parents = _dedupe_parents([c for c, _ in cands])
                scores = reranker.rerank(it["query"], [p.parent_text for p in parents])
                ranked = sorted(zip(parents, scores), key=lambda x: -x[1])[: args.rerank_k]
                top1 = ranked[0][1]
                if (top1 <= t) if lower else (top1 >= t):
                    n_gate += 1
                if n % 25 == 0:
                    print(f"  域内误拦检查 {n}/{len(ok_items)}", flush=True)
            lines.append(f"域内 {len(ok_items)} 条可答题套用同一阈值 {t:.3f}："
                         f"误拦 {n_gate}/{len(ok_items)} = {n_gate/len(ok_items):.1%}")
            summary["in_domain_fpr"] = {"n": len(ok_items), "n_gate": n_gate,
                                        "threshold": t, "rate": n_gate / len(ok_items)}
    lines.append("口径提醒：不可答条件是「剔除 gold」的合成场景，真实域外问题的检索分数可能更低，")
    lines.append("          这里的 AUC 应视为保守下界；但它同样覆盖「答案在库里、检索没召到」这一最难场景。")
    txt = "\n".join(lines)
    print("\n" + txt)
    Path(args.out).write_text(txt + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(
        json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n已写 {args.out}")


if __name__ == "__main__":
    main()
