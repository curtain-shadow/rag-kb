# -*- coding: utf-8 -*-
"""多跳探测的修正版：测「文章标题链接图」，而不是「共同提到某个词」。

为什么修正：probe_multihop.py 的阶段 B 用「共享专有名词」当桥，但两块共同提到
「北京」并不构成多跳边。真正的多跳链接是：**A 的正文提到了另一篇文章的标题 B**，
即存在可导航的 A → B 边。

度量：
  边数、有出边的文章数、出度分布、边两端是否分属不同主题簇（用标题首二字粗聚类）。
判定沿用预注册规则（先定死）：
  边 >= 200 且 有出边文章 >= 60  -> 支持多跳
  边 < 50 或 有出边文章 < 30     -> 不支持
  其余                            -> 边界
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401
from src.chunking import ParentChildChunker
from src.parsing import get_parser

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "docs" / "wiki_zh_sample.md"
_HEAD_RE = re.compile(r"^##\s+(.+)$", re.M)


def norm(s: str) -> str:
    """去掉空白/括号/标点，便于标题在正文中匹配。"""
    return re.sub(r"[\s（）()·・\-—,，.。、:：;；\"'“”‘’]", "", s)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true", help="阶段 C：用真实链接边测单跳检索能否覆盖第二跳")
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--rerank-k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    doc = get_parser(CORPUS).parse(CORPUS)
    children, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)

    # 文章标题与它们在 doc.text 中的偏移
    heads = [(m.start(), m.group(1).strip()) for m in _HEAD_RE.finditer(doc.text)]
    titles = [t for _, t in heads]
    offsets = [o for o, _ in heads]
    print(f"文章 {len(titles)} 篇，父块 {len(parents)} 个", flush=True)

    # 父块 -> 文章序号（顺序向后找，避免同名误配）
    art_of, cursor, miss = [], 0, 0
    for p in parents:
        pos = doc.text.find(p.parent_text[:60], cursor)
        if pos < 0:
            pos = doc.text.find(p.parent_text[:60])
        if pos < 0:
            art_of.append(-1)
            miss += 1
            continue
        cursor = pos
        lo, hi, idx = 0, len(offsets) - 1, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if offsets[mid] <= pos:
                idx, lo = mid, mid + 1
            else:
                hi = mid - 1
        art_of.append(idx)
    print(f"归属失败 {miss}/{len(parents)}", flush=True)

    # 标题规范化 -> 文章序号（同名标题后者覆盖前者，记录歧义）
    title2art: dict[str, int] = {}
    dup = 0
    for i, t in enumerate(titles):
        k = norm(t)
        if len(k) < 2:
            continue
        if k in title2art:
            dup += 1
            continue
        title2art[k] = i

    # 逐父块扫标题，建 A -> B 边
    parent_norm = [norm(p.parent_text) for p in parents]
    edges: set[tuple[int, int]] = set()
    edge_mentions: Counter = Counter()
    for bi, (pn, a) in enumerate(zip(parent_norm, art_of)):
        if a < 0:
            continue
        for k, b in title2art.items():
            if b == a:
                continue
            if k in pn:
                edges.add((a, b))
                edge_mentions[(a, b)] += 1

    out_deg = Counter(a for a, _ in edges)
    in_deg = Counter(b for _, b in edges)
    arts_with_out = len(out_deg)
    # 粗聚类：标题前两个字相同视为同簇（只用于看边是否跨主题）
    clusters = Counter(t[:2] for t in titles)
    cross = sum(1 for a, b in edges if titles[a][:2] != titles[b][:2])

    # 入度集中度：如果少量「泛化标题」吃掉了大部分边，图就是星形而不是网络
    top_in = in_deg.most_common(20)
    top_in_share = sum(n for _, n in top_in) / max(1, len(edges))

    # 政治/历史簇单独统计：这批恰好是 DeepSeek 内容审核会拦截的区域，造题要避开
    POLI = ("中国", "中國", "中华", "中華", "台湾", "臺灣", "历史", "歷史", "战争", "戰爭",
            "革命", "共产党", "共產黨", "国民党", "國民黨", "政府", "朝代")

    def in_poli(t: str) -> bool:
        return any(k in t for k in POLI)

    n_poli = sum(1 for a, b in edges if in_poli(titles[a]) or in_poli(titles[b]))
    n_clean = len(edges) - n_poli
    arts_clean = len({a for a, b in edges if not (in_poli(titles[a]) or in_poli(titles[b]))}
                     | {b for a, b in edges if not (in_poli(titles[a]) or in_poli(titles[b]))})


    # 判定
    if len(edges) >= 200 and arts_with_out >= 60:
        verdict, action = "支持多跳：存在可导航的标题链接图", "进入第二阶段：造 30 条 2-hop 题，测单步 vs 迭代检索"
    elif len(edges) < 50 or arts_with_out < 30:
        verdict, action = "不支持多跳：语料几乎是无链接的条目集合", "不做 GraphRAG/多跳；结论写入 ISSUES"
    else:
        verdict, action = "边界情况：链接稀疏", "暂缓；若做只限有出边的少数主题"

    top_pairs = [(titles[a], titles[b], n) for (a, b), n in edge_mentions.most_common(10)]

    # ---------- 阶段 C：跨过链接边，单跳检索够不够 ----------
    stage_c = []
    if args.retrieval:
        from src.retrieval import HybridRetriever
        from src.retrieval.reranker import CrossEncoderReranker
        import random

        clean_edges = [(a, b) for a, b in edges if not (in_poli(titles[a]) or in_poli(titles[b]))]
        rng = random.Random(args.seed)
        sample = rng.sample(sorted(clean_edges), min(args.pairs, len(clean_edges)))
        print(f"阶段 C：建索引，抽 {len(sample)} 条「非政治历史」链接边", flush=True)
        retriever = HybridRetriever(children)
        reranker = CrossEncoderReranker()
        blocks_of_art: dict[int, set[str]] = defaultdict(set)
        for bi, a in enumerate(art_of):
            if a >= 0:
                blocks_of_art[a].add(parents[bi].parent_chunk_id)

        hits = 0
        for i, (a, b) in enumerate(sample, 1):
            query = titles[a]
            cands = retriever.retrieve(query, top_k=args.top_k)
            seen, uniq = set(), []
            for c, _ in cands:
                if c.parent_chunk_id in seen:
                    continue
                seen.add(c.parent_chunk_id)
                uniq.append(c)
            scores = reranker.rerank(query, [c.parent_text for c in uniq])
            ranked = sorted(zip(uniq, scores), key=lambda x: -x[1])[: args.rerank_k]
            ok = any(c.parent_chunk_id in blocks_of_art[b] for c, _ in ranked)
            hits += ok
            stage_c.append({"a": titles[a], "b": titles[b], "hit": ok,
                            "top1": round(float(ranked[0][1]), 4) if ranked else None})
            if i % 25 == 0:
                print(f"  [{i}/{len(sample)}] 第二跳命中 {hits}/{i}", flush=True)
        print(f"阶段 C 结果：{hits}/{len(sample)} = {hits/len(sample):.1%}", flush=True)

    c_rate = (sum(1 for r in stage_c if r["hit"]) / len(stage_c)) if stage_c else None
    if c_rate is not None:
        if c_rate > 0.80:
            verdict = verdict + "（但单跳检索已覆盖八成第二跳，多跳收益有限）"
            action = "先不做多跳；若做只针对命中率低的主题簇"
        elif c_rate <= 0.60:
            verdict = verdict.replace("支持多跳：存在可导航的标题链接图",
                                      "支持多跳：链接图存在，且单跳检索基本跨不到第二跳")

    L = [
        "=" * 70,
        f"多跳探测修正版：标题链接图  {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 70,
        f"文章 {len(titles)} 篇（可匹配标题 {len(title2art)}，重名 {dup}），父块 {len(parents)} 个（归属失败 {miss}）",
        "",
        f"链接边数（去重 A->B）     {len(edges)}",
        f"有出边的文章数            {arts_with_out}/{len(titles)} = {arts_with_out/len(titles):.1%}",
        f"平均出度                  {len(edges)/max(1, arts_with_out):.1f}",
        f"最大出度                  {out_deg.most_common(1)[0][1] if out_deg else 0}",
        f"跨主题簇的边占比          {cross}/{len(edges)} = {cross/max(1,len(edges)):.1%}",
        f"入度前 20 的目标吃掉      {top_in_share:.1%} 的边（越高越像星形而非网络）",
        f"政治/历史簇的边           {n_poli}/{len(edges)} = {n_poli/max(1,len(edges)):.1%}"
        f"  ← 该簇在评测里会被 DeepSeek 内容审核拦截",
        f"**非政治历史簇可用边**    {n_clean} 条，涉及 {arts_clean} 篇文章",
        "",
        "入度最高的 10 个标题（泛化枢纽）：",
        *[f"  {titles[b]}  入度 {n}" for b, n in top_in[:10]],
        "",
        "提及次数最多的 10 条边（A 的正文提到 B 的标题）：",
        *[f"  {a}  ->  {b}   提及 {n} 次" for a, b, n in top_pairs],
    ]
    if stage_c:
        L += [
            "",
            f"阶段 C：用 {len(stage_c)} 条真实链接边测「单跳检索能否跨到第二跳」",
            f"  第二跳进入 top-{args.rerank_k} 的比例 = {sum(1 for r in stage_c if r['hit'])}/{len(stage_c)}"
            f" = {c_rate:.1%}",
            "  （查询用第一跳文章标题；命中低的含义是：单次检索基本到不了第二跳，多跳有真实空间）",
        ]
    L += [
        "",
        f"判定：{verdict}",
        f"下一步：{action}",
        "",
        "口径说明：",
        "  · 链接 =「A 的正文出现 B 的标题字符串」，是最宽松的可导航链接（不含指代消解、别名）。",
        "  · 因此边数是上界：真实可构造的 2-hop 问题只会更少，不会更多。",
        "  · 归属失败的父块不产生边（偏保守）。",
    ]
    report = "\n".join(L)
    out_txt = ROOT / "data" / "multihop_links.txt"
    out_txt.write_text(report, encoding="utf-8")
    (ROOT / "data" / "multihop_links.json").write_text(json.dumps({
        "n_articles": len(titles), "n_parents": len(parents), "locate_misses": miss,
        "n_edges": len(edges), "articles_with_out_edge": arts_with_out,
        "top_in_share": top_in_share, "n_poli_edges": n_poli, "n_clean_edges": n_clean,
        "articles_in_clean_edges": arts_clean,
        "top_in_degree": [(titles[b], n) for b, n in top_in],
        "cross_cluster_ratio": cross / max(1, len(edges)),
        "verdict": verdict, "action": action,
        "top_pairs": top_pairs,
        "max_out_degree": out_deg.most_common(1)[0][1] if out_deg else 0,
        "stage_c_sample": len(stage_c), "stage_c_hit_rate": c_rate,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + report)
    print(f"\n耗时 {time.perf_counter() - t0:.0f}s；已写 {out_txt}")


if __name__ == "__main__":
    main()
