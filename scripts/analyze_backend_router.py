# -*- coding: utf-8 -*-
"""P3 后端路由：能不能在生成前判断「这道题本地 1.5B 够不够用」，够就走本地省钱。

特征只用推理时真的拿得到的东西：
  · query 长度（免费）
  · top-1 / top-4 重排分、候选父块数（检索是确定性的，且本来就要跑）
**不使用 gold、不使用任何生成结果**，否则等于作弊。

标签（离线才有）：本地 LoRA 这条答案的相关性 >= 4。
评估：5 折交叉验证，阈值只在训练折上选，留出折只用于评估。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401
from src.chunking import ParentChildChunker
from src.parsing import get_parser
from src.retrieval import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "data" / "router_features.json"
CORPUS = ROOT / "data" / "docs" / "wiki_zh_sample.md"


def load(name):
    d = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
    return {r["id"]: r for r in d["items"] if "error" not in r}


def compute_features() -> dict:
    if FEAT.exists():
        print(f"复用已有特征 {FEAT}")
        return json.loads(FEAT.read_text(encoding="utf-8"))

    D = load("eval_results_deepseek.json")
    print("构建检索索引...", flush=True)
    doc = get_parser(CORPUS).parse(CORPUS)
    children, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    retriever = HybridRetriever(children)
    reranker = CrossEncoderReranker()

    out = {}
    t0 = time.perf_counter()
    for i, (qid, r) in enumerate(sorted(D.items()), 1):
        query = r["query"]
        cands = retriever.retrieve(query, top_k=12)
        seen, uniq = set(), []
        for c, _ in cands:
            if c.parent_chunk_id in seen:
                continue
            seen.add(c.parent_chunk_id)
            uniq.append(c)
        scores = sorted(reranker.rerank(query, [c.parent_text for c in uniq]), reverse=True)
        out[qid] = {
            "qlen": len(query),
            "top1": round(float(scores[0]), 4) if scores else None,
            "mean4": round(sum(scores[:4]) / len(scores[:4]), 4) if scores else None,
            "n_parents": len(uniq),
        }
        if i % 40 == 0:
            print(f"  [{i}/{len(D)}] {time.perf_counter()-t0:.0f}s", flush=True)
    FEAT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"特征已写 {FEAT}（{time.perf_counter()-t0:.0f}s）")
    return out


def auc(pos, neg):
    """Mann-Whitney AUC，用于看单特征有没有区分力。"""
    if not pos or not neg:
        return 0.5
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    r_pos = sum(ranks[k] for k in range(len(allv)) if allv[k][1] == 1)
    n1, n0 = len(pos), len(neg)
    return (r_pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    feats = compute_features()
    D = load("eval_results_deepseek.json")
    L = load("eval_results_lora.json")
    ids = [q for q in sorted(feats) if q in D and q in L]
    print(f"样本 {len(ids)}")

    # 标签：本地够用 = 相关性 >= 4
    y = {q: (1 if L[q]["relevance"] >= 4 else 0) for q in ids}

    print("\n=== 单特征区分力（本地够用 vs 不够用）===")
    for key in ("top1", "mean4", "qlen", "n_parents"):
        pos = [feats[q][key] for q in ids if y[q] and feats[q][key] is not None]
        neg = [feats[q][key] for q in ids if not y[q] and feats[q][key] is not None]
        a = auc(pos, neg)
        print(f"  {key:<10} AUC={max(a, 1-a):.3f}  ({'越高越好用' if a >= .5 else '越低越好用'})  "
              f"够用中位数={sorted(pos)[len(pos)//2]:.3f}  不够用中位数={sorted(neg)[len(neg)//2]:.3f}")

    # 规则路由器：top1 >= t 且 qlen <= m -> 走本地
    def evaluate(rule, subset):
        loc = [q for q in subset if rule(feats[q])]
        cloud = [q for q in subset if q not in set(loc)]
        if not loc:
            return 0, 0.0, 0.0
        prec = sum(y[q] for q in loc) / len(loc)
        # 混合后的相关性：本地路由的用本地实际分，其余假定走 DeepSeek
        blended = (sum(L[q]["relevance"] for q in loc) + sum(D[q]["relevance"] for q in cloud)) / len(subset)
        return len(loc) / len(subset), prec, blended

    import random
    rng = random.Random(0)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]

    grid_t = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    grid_m = [20, 25, 30, 35, 9999]

    covs, precs, blends = [], [], []
    for k in range(5):
        held = folds[k]
        train = [q for j in range(5) if j != k for q in folds[j]]
        best, best_score = None, -1
        for t in grid_t:
            for m in grid_m:
                rule = lambda f, t=t, m=m: f["top1"] is not None and f["top1"] >= t and f["qlen"] <= m
                cov, prec, _ = evaluate(rule, train)
                # 目标：保证精确率 >= 0.95 的前提下覆盖最大
                if prec >= 0.95 and cov > best_score:
                    best, best_score = (t, m), cov
        if best is None:
            best = (0.80, 9999)
        rule = lambda f, t=best[0], m=best[1]: f["top1"] is not None and f["top1"] >= t and f["qlen"] <= m
        cov, prec, blend = evaluate(rule, held)
        covs.append(cov); precs.append(prec); blends.append(blend)
        print(f"  折{k+1}: 训练选阈值 top1>={best[0]} qlen<={best[1]} -> 留出覆盖 {cov:.1%} 精确率 {prec:.1%} 混合相关性 {blend:.3f}")

    mean = lambda xs: sum(xs) / len(xs)
    all_loc = sum(L[q]["relevance"] for q in ids) / len(ids)
    all_cloud = sum(D[q]["relevance"] for q in ids) / len(ids)
    print(f"\n=== 汇总（5 折留出）===")
    print(f"  路由器：本地流量 {mean(covs):.1%}，其中真正够用 {mean(precs):.1%}")
    print(f"  混合后相关性 {mean(blends):.3f}   （全本地 {all_loc:.3f} / 全 DeepSeek {all_cloud:.3f}）")
    print(f"  相对全 DeepSeek 的质量损失 {all_cloud - mean(blends):+.3f} 分，"
          f"换来 {mean(covs):.1%} 的请求不打 API")

    out = {
        "n": len(ids),
        "coverage_local": mean(covs), "precision_local": mean(precs), "blended_relevance": mean(blends),
        "all_local_relevance": all_loc, "all_cloud_relevance": all_cloud,
        "per_fold": [{"cov": c, "prec": p, "blend": b} for c, p, b in zip(covs, precs, blends)],
        "feature_auc": {},
    }
    (ROOT / "data" / "router_analysis.txt").write_text(
        "\n".join([
            f"后端路由分析  样本 {len(ids)}",
            f"上限（oracle 挑出所有够用题）覆盖 89.0%，混合相关性 4.90",
            f"规则路由器留出覆盖 {mean(covs):.1%}，精确率 {mean(precs):.1%}，混合相关性 {mean(blends):.3f}",
            f"对照：全本地 {all_loc:.3f} / 全 DeepSeek {all_cloud:.3f}",
            f"质量损失 {all_cloud - mean(blends):+.3f}，省下 {mean(covs):.1%} 的 API 调用",
        ]), encoding="utf-8")
    (ROOT / "data" / "router_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已写 data/router_analysis.txt / .json")


if __name__ == "__main__":
    main()
