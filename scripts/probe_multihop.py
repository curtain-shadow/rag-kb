# -*- coding: utf-8 -*-
"""多跳可行性探测：语料里到底有没有可验证的多跳链条？

回答两个问题：
  Q1 语料层：1822 个父块之间有没有足够多的「桥实体」把不同文章连起来？
  Q2 检索层：即便有桥，单次检索能不能已经把第二跳的资料拉进 top-4？
             —— 如果能，多跳就是伪需求（加迭代检索只会增加延迟和错误传播）。

纯离线：实体抽取用 jieba.posseg，检索复用生产同款 HybridRetriever + CrossEncoderReranker。
不调 LLM、不训练、不改现有流程。

跑法：scripts\\run_d.bat scripts\\probe_multihop.py
产出：data/multihop_probe.txt / .json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401  # HF 镜像/缓存环境变量
import jieba.posseg as pseg

from src.chunking import ParentChildChunker
from src.parsing import get_parser
from src.retrieval import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "docs" / "wiki_zh_sample.md"

# jieba 词性：nr 人名 / ns 地名 / nt 机构 / nz 专名 / nrfg·nrt 音译名
ENT_FLAGS = {"nr", "ns", "nt", "nz", "nrfg", "nrt"}
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_BOOK_RE = re.compile(r"《([^》]{2,30})》")
_HEAD_RE = re.compile(r"^##\s+(.+)$", re.M)


def article_index(doc_text: str, parents: list) -> tuple[list[str], list[int], int]:
    """把每个父块归到它所在的文章。

    做法：标题在 doc_text 里的偏移量建表；父块按 chunker 的产出顺序在 doc_text 里
    顺序向后找起点（避免同名片段误配），找不到就退回全文 find。
    返回 (文章标题列表, 每个父块的文章序号, 失败数)。
    """
    heads = [(m.start(), m.group(1).strip()) for m in _HEAD_RE.finditer(doc_text)]
    titles = [t for _, t in heads]
    offsets = [o for o, _ in heads]
    if not offsets:
        return [], [], len(parents)

    art_of, misses, cursor = [], 0, 0
    for p in parents:
        probe = p.parent_text[:60]
        pos = doc_text.find(probe, cursor)
        if pos < 0:
            pos = doc_text.find(probe)
        if pos < 0:
            art_of.append(-1)
            misses += 1
            continue
        cursor = pos
        # 最后一个标题偏移 <= pos
        lo, hi = 0, len(offsets) - 1
        idx = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if offsets[mid] <= pos:
                idx = mid
                lo = mid + 1
            else:
                hi = mid - 1
        art_of.append(idx)
    return titles, art_of, misses


def extract_entities(text: str) -> set[str]:
    ents: set[str] = set()
    for w, flag in pseg.cut(text):
        if flag in ENT_FLAGS and len(w) >= 2:
            ents.add(w)
    ents.update(m.strip() for m in _BOOK_RE.findall(text) if len(m.strip()) >= 2)
    ents.update(w.lower() for w in _LATIN_RE.findall(text))
    return ents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--rerank-k", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=100, help="阶段 B 抽多少对做检索验证")
    ap.add_argument("--min-df", type=int, default=2, help="桥实体至少出现在几个父块")
    ap.add_argument("--max-df", type=int, default=20, help="超过该出现次数的实体视为泛化词，不作桥")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data" / "multihop_probe"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    corpus = Path(args.corpus)
    print(f"语料：{corpus}", flush=True)
    doc = get_parser(corpus).parse(corpus)
    children, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    print(f"分块：{len(children)} 子块 / {len(parents)} 父块", flush=True)

    titles, art_of, misses = article_index(doc.text, parents)
    print(f"文章归属：{len(titles)} 篇，定位失败 {misses} 个父块", flush=True)

    # ---------- 阶段 A：连通性 ----------
    print("抽取实体（jieba.posseg）...", flush=True)
    ent_blocks: dict[str, set[int]] = defaultdict(set)
    for i, p in enumerate(parents):
        for e in extract_entities(p.parent_text):
            ent_blocks[e].add(i)
    print(f"  实体去重后 {len(ent_blocks)} 个（{time.perf_counter() - t0:.0f}s）", flush=True)

    df = {e: len(bs) for e, bs in ent_blocks.items()}
    shared = {e: n for e, n in df.items() if n >= 2}
    bridges = {e: n for e, n in df.items() if args.min_df <= n <= args.max_df}
    generic = {e: n for e, n in df.items() if n > args.max_df}

    # 跨文章共享对：同一桥实体出现在不同文章的父块里
    pair_set: set[tuple[int, int]] = set()
    pair_bridge: dict[tuple[int, int], str] = {}
    for e in bridges:
        blocks = sorted(ent_blocks[e])
        for a_i in range(len(blocks)):
            for b_i in range(a_i + 1, len(blocks)):
                a, b = blocks[a_i], blocks[b_i]
                if art_of[a] < 0 or art_of[b] < 0 or art_of[a] == art_of[b]:
                    continue
                key = (min(a, b), max(a, b))
                if key not in pair_bridge:
                    pair_bridge[key] = e
                    pair_set.add(key)

    arts_involved = {art_of[a] for a, _ in pair_set} | {art_of[b] for _, b in pair_set}
    print(f"  跨块共享实体 {len(shared)}，有效桥实体 {len(bridges)}（df {args.min_df}-{args.max_df}），"
          f"泛化词 {len(generic)}", flush=True)
    print(f"  跨文章共享对 {len(pair_set)}，涉及 {len(arts_involved)}/{len(titles)} 篇文章", flush=True)

    # ---------- 阶段 B：单跳检索能否覆盖第二跳 ----------
    print("构建混合检索索引（BGE-M3 + BM25 + faiss + reranker）...", flush=True)
    retriever = HybridRetriever(children)
    reranker = CrossEncoderReranker()

    import random
    rng = random.Random(args.seed)
    sample = rng.sample(sorted(pair_set), min(args.pairs, len(pair_set))) if pair_set else []
    pid_of_block = {i: p.parent_chunk_id for i, p in enumerate(parents)}

    hits, rows = 0, []
    for n, (a, b) in enumerate(sample, 1):
        bridge = pair_bridge[(a, b)]
        a_title = titles[art_of[a]] if art_of[a] >= 0 else ""
        query = f"{a_title} {bridge}".strip()
        cands = retriever.retrieve(query, top_k=args.top_k)
        seen, uniq = set(), []
        for c, _ in cands:
            if c.parent_chunk_id in seen:
                continue
            seen.add(c.parent_chunk_id)
            uniq.append(c)
        scores = reranker.rerank(query, [c.parent_text for c in uniq])
        ranked = sorted(zip(uniq, scores), key=lambda x: -x[1])[: args.rerank_k]
        top_pids = [c.parent_chunk_id for c, _ in ranked]
        ok = pid_of_block[b] in top_pids
        hits += ok
        rows.append({"block_a": a, "block_b": b, "bridge": bridge, "query": query,
                     "second_hop_in_top4": ok, "top1": round(float(ranked[0][1]), 4) if ranked else None})
        if n % 20 == 0:
            print(f"  [{n}/{len(sample)}] 第二跳命中 {hits}/{n}", flush=True)

    hit_rate = hits / len(sample) if sample else 0.0
    top1s = [r["top1"] for r in rows if r["top1"] is not None]

    # ---------- 结论（预注册规则） ----------
    if len(pair_set) >= 200 and hit_rate <= 0.60:
        verdict = "支持多跳：语料有足够跨文章桥，且单跳检索常常覆盖不到第二跳"
        action = "进入第二阶段：造 30 条 2-hop 题，测单步 vs 迭代检索"
    elif len(pair_set) < 50 or hit_rate > 0.80:
        verdict = "不支持多跳：桥太少或单跳检索已覆盖第二跳"
        action = "不做 GraphRAG/多跳；结论写入 ISSUES，面试按此回答"
    else:
        verdict = "边界情况：收益有限"
        action = "暂缓；若做只做窄主题（如纯科学类）"

    L = ["=" * 70,
         f"多跳可行性探测  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         "=" * 70,
         f"语料      {corpus.name}：{len(children)} 子块 / {len(parents)} 父块 / {len(titles)} 篇文章",
         f"实体      {len(ent_blocks)} 个；跨块共享 {len(shared)}；有效桥 {len(bridges)}（df {args.min_df}-{args.max_df}）；泛化词 {len(generic)}",
         f"跨文章对  {len(pair_set)} 对，涉及 {len(arts_involved)} 篇文章"
         f"（占 {len(arts_involved)/len(titles):.1%}）" if titles else "",
         "",
         f"阶段 B：抽 {len(sample)} 对做「单跳检索是否覆盖第二跳」",
         f"  第二跳进 top-{args.rerank_k} 的比例 = {hits}/{len(sample)} = {hit_rate:.1%}",
         f"  这些 query 的 top-1 重排分：中位数 {statistics.median(top1s):.3f}，"
         f"最低 {min(top1s):.3f}，最高 {max(top1s):.3f}" if top1s else "",
         "",
         f"判定：{verdict}",
         f"下一步：{action}",
         "",
         "口径与局限：",
         "  · 实体来自 jieba.posseg（nr/ns/nt/nz）+ 书名号 + Latin 词，繁体维基上召回偏保守，"
         "实际连通性只会更高，因此本结果是下界。",
         "  · 阶段 B 用「A 的文章标题 + 桥实体」作 query，模拟「问 A 时能否顺带召回 B」，"
         "不是真实的 2-hop 问题；它测的是「单跳检索的覆盖边界」，是多跳收益的上界估计。",
         "  · 高频实体（df > %d）被排除，因为「美国/数学」这类词几乎处处都有，不构成可跳的边。" % args.max_df,
         ]
    report = "\n".join(x for x in L if x != "")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".txt").write_text(report, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({
        "corpus": corpus.name, "n_children": len(children), "n_parents": len(parents),
        "n_articles": len(titles), "article_locate_misses": misses,
        "n_entities": len(ent_blocks), "n_shared": len(shared),
        "n_bridges": len(bridges), "n_generic": len(generic),
        "bridge_df_range": [args.min_df, args.max_df],
        "n_pairs": len(pair_set), "n_articles_involved": len(arts_involved),
        "sample_size": len(sample), "second_hop_hits": hits, "second_hop_rate": hit_rate,
        "top1_median": statistics.median(top1s) if top1s else None,
        "verdict": verdict, "action": action,
        "top_generic": Counter(generic).most_common(20),
        "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + report)
    print(f"\n耗时 {time.perf_counter() - t0:.0f}s；已写 {out.with_suffix('.txt')} 与 {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
