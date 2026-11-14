# -*- coding: utf-8 -*-
r"""合成 SFT 训练数据：从简历语料生成「带引用的 RAG 问答」对 + 可选「资料不足」负样本。

目的：微调 Qwen2.5-1.5B-Instruct 学会「只依据给定资料 + 句末标 [i] 引用」的 RAG 问答，
与线上 rag.py 的 SYSTEM_PROMPT / 参考资料格式完全一致，训练即推理。

流程（正样本）：
1. 解析 + 父子分块 → 20 个父块（每个是一段完整上下文）。
2. 每个父块生成 N 条样本：参考资料 = 1 个 gold 父块 + 3 个随机干扰父块（打乱、编号 [1..4]），
   DeepSeek 同时生成「只能由 gold 回答的问题」+「引用答案」（句末标 [i]）。
3. 双重校验，不合格丢弃：
   a. 规则：答案必须引用 gold 的编号；所有 [i] 都必须落在 [1..4]；query/answer 非空。
   b. LLM 质检：答案是否忠实于资料、引用是否准确、有无编造。
4. 追加写 data/sft_data.jsonl（每行 = messages: system/user/assistant），供 train_lora.py 直接 tokenize。

负样本（P2，`--neg-ratio`）：
5. 复用上面生成通过校验的 query，把「gold 父块 + 被引用的父块」全部拿掉，
   参考资料只放 4 个无关父块（条数与线上 top-4 一致，避免"条数少=拒答"的捷径）—— 模拟真实检索漏召；
   助手答案固定为「资料不足，无法回答。」
6. 每条负样本再用 DeepSeek 校验一次「这 4 条资料确实答不了这个问题」，避免把能答的问题教成拒答。
7. 负样本追加在正样本之后，条数 = round(ratio × 正样本数)，即 ratio 是「相对正样本」的比例。

`--neg-only`：不重新生成正样本，读已有 --base（默认 data/sft_data.jsonl）为其配负样本，
输出到 --out（默认 data/sft_data_p2.jsonl，不动原文件）。gold 通过「答案里 [i] 指向的参考资料」反推。

`--neg-corpus`（4b）：负样本完全同域——query 从指定语料（如维基）的父块生成，4 条资料也从该语料抽，
评测集 gold 父块既不作 query 来源也不进干扰池；需配合 --neg-only。

注意：训练集绝不复用 data/eval_set.json 的 30 条评测 query（防泄漏）；生成的 query 与评测集逐字相同则丢弃。

跑法：
  生成正样本 + 负样本：scripts\\run_d.bat scripts/generate_sft_data.py --fresh --neg-ratio 0.12
  只为已有正样本配负样本：scripts\\run_d.bat scripts/generate_sft_data.py --neg-only --neg-ratio 0.12
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401
from openai import OpenAI

from src.config import settings
from src.parsing import get_parser
from src.chunking import ParentChildChunker
from src.rag import SYSTEM_PROMPT

REAL_MD = Path(r"data/docs/private_corpus.md")
EVAL_SET = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"
OUT = Path(__file__).resolve().parent.parent / "data" / "sft_data.jsonl"

_CIT_RE = re.compile(r"\[(\d+)\]")

GEN_SYSTEM = (
    "你是训练数据生成器。根据【参考资料】生成一条用户可能问的问题（中文、具体、自然、口语化），"
    "并写出这条问题基于【目标资料】的引用答案。要求："
    "1. 问题必须只有【目标资料】能回答，其他干扰资料无法回答；"
    "2. 答案只依据【目标资料】，不要引入外部知识，不要编造；"
    "3. 答案在相关句末标注引用编号，如 [3]（编号是目标资料在参考资料里的编号）；"
    "4. 问题类型尽量多样（是什么 / 为什么 / 多少 / 怎么做 / 包含哪些）；"
    "5. 若目标资料不足以构成一个可回答的问题，换一个角度。"
    "输出 JSON：{\"query\":\"...\",\"answer\":\"...\"}"
)

CHECK_SYSTEM = (
    "你是数据质检员。判断【答案】是否只依据【参考资料】回答、引用编号 [i] 是否准确（引用的资料确实支撑该句结论）、"
    "有没有编造或引用不存在/不相关的编号。若答案完全忠实且引用准确返回 valid=true，否则 false。"
    "输出 JSON：{\"valid\":true,\"reason\":\"...\"}"
)

# ---- P2 负样本（拒答）相关 ----
NEG_ANSWER = "资料不足，无法回答。"

NEG_CHECK_SYSTEM = (
    "你是数据质检员。判断【参考资料】里是否有任何一条能够回答【问题】。"
    "只要有一条资料包含回答问题所需的关键信息（哪怕回答不完整）就算能回答；"
    "只有所有资料都与问题无关、或都缺少回答所需的关键信息，才算不能回答。"
    "输出 JSON：{\"answerable\":true,\"reason\":\"...\"}"
)

_USER_RE = re.compile(r"^【参考资料】\n(.+?)\n\n【问题】\n(.*)$", re.S)
_REF_SPLIT_RE = re.compile(r"\n\n(?=\[\d+\] )")


def _split_user_content(content: str) -> tuple[list[str], str] | None:
    """从训练样本的 user 消息拆出（参考资料列表, 问题）；格式不符返回 None。"""
    m = _USER_RE.match((content or "").strip())
    if not m:
        return None
    refs = []
    for part in _REF_SPLIT_RE.split(m.group(1).strip()):
        mm = re.match(r"\[\d+\]\s*", part)
        if not mm:
            return None
        refs.append(part[mm.end():])
    query = m.group(2).strip()
    if not refs or not query:
        return None
    return refs, query


def _cited_texts(answer: str, refs: list[str]) -> set[str]:
    """答案里 [i] 指向的参考资料原文（越界编号忽略）。"""
    out = set()
    for x in _CIT_RE.findall(answer):
        i = int(x)
        if 1 <= i <= len(refs):
            out.add(refs[i - 1])
    return out


def _make_negative(client, query: str, excluded: set[str], pool: list[str], rng, retries: int = 3):
    """给一个可答 query 配「答不了」的参考资料。

    参考资料条数固定为 4，与线上检索 top-4 完全一致——不能给 3 条，
    否则模型可能学到「资料条数少 = 资料不足」这个与拒答无关的捷径。
    做法：从语料里抽 4 个与 gold/被引用资料无关的父块，再让 DeepSeek 确认答不了。
    校验不通过就换一组重抽，最多 retries 次；返回 None 表示放弃（宁可少一条，不教错）。
    """
    cand = [t for t in pool if t not in excluded]
    if len(cand) < 4:
        return None
    for _ in range(retries):
        refs = rng.sample(cand, 4)
        rng.shuffle(refs)
        user = f"【参考资料】\n{_refs_str(refs)}\n\n【问题】\n{query}"
        try:
            chk = _parse_json(client.chat.completions.create(
                model=settings.deepseek_model,
                messages=[{"role": "system", "content": NEG_CHECK_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            ).choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            print(f"  负样本校验调用失败：{e}", flush=True)
            continue
        answerable = str(chk.get("answerable", "")).strip().lower() in {"true", "1", "yes"}
        if not answerable:
            return refs
    return None


def _write_negative(f, query: str, refs: list[str]) -> None:
    rec = {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【参考资料】\n{_refs_str(refs)}\n\n【问题】\n{query}"},
        {"role": "assistant", "content": NEG_ANSWER},
    ]}
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()


def _append_negatives(client, pairs: list[tuple[str, frozenset[str]]], pool: list[str],
                      n_neg: int, f, rng) -> tuple[int, int]:
    """从 (query, 需排除的父块集合) 里抽 n_neg 条造负样本，追加到 f。"""
    if n_neg <= 0 or not pairs:
        return 0, 0
    picked = rng.sample(pairs, min(n_neg, len(pairs)))
    ok = drop = 0
    for i, (query, excluded) in enumerate(picked, 1):
        refs = _make_negative(client, query, set(excluded), pool, rng)
        if refs is None:
            drop += 1
            print(f"  负样本 {i}/{len(picked)} 校验未通过，丢弃（query={query[:30]}）", flush=True)
            continue
        _write_negative(f, query, refs)
        ok += 1
        print(f"  负样本 {i}/{len(picked)} 已写入（累计 {ok}，丢弃 {drop}）", flush=True)
    return ok, drop


def _map_to_pool(texts: set[str], pool: list[str], cutoff: float = 0.5) -> tuple[set[str], int]:
    """把旧正样本里的参考资料文本映射到当前语料父块。

    为什么需要：语料（private_corpus.md）在正样本生成之后被更新过，同一个父块的新旧版本
    可能只改了几处措辞（相似度 0.9+），也可能被整段扩写（实测 RAG 项目块降到 0.63）。
    精确相等匹配会漏掉后者，导致负样本里残留 gold —— 而"资料不足"的样本一旦能答，
    就是在教模型拒答可答问题。这里用相似度兜底映射，阈值取 0.5（宁滥勿缺：
    多排除一个干扰块无伤大雅，漏掉 gold 才会污染数据）；最终仍由 DeepSeek 校验兜底。
    返回（映射到的当前父块文本集合, 无法映射的条数）。
    """
    matched: set[str] = set()
    unmapped = 0
    pool_set = set(pool)
    for t in texts:
        if t in pool_set:
            matched.add(t)
            continue
        best, best_r = None, 0.0
        for p in pool_set:
            r = difflib.SequenceMatcher(None, t, p).ratio()
            if r > best_r:
                best, best_r = p, r
        if best_r >= cutoff:
            matched.add(best)
        else:
            unmapped += 1
    return matched, unmapped


def _neg_only_domain(args, out: Path, records: list[dict]) -> None:
    """4b：负样本完全同域 —— query 从维基父块生成，4 条资料也从维基抽。

    为什么要同域：P2/P2b 的负样本资料来自简历语料，评测却在维基语料（P35 记录的域错配），
    模型可能只学了「简历块凑不出答案→拒」。这里让训练负样本与评测同构：
    维基父块 → 生成 query → 抽 4 条维基干扰块 → DeepSeek 确认答不了。
    评测集 gold 父块既不作为 query 来源、也不进干扰池（防泄漏）。

    confound（如实写进报告）：正样本仍是简历域，负样本换成维基域，模型可能学到
    「维基文风→拒答」的捷径；由评测的可答对照组（维基可答题）暴露误拒。
    """
    corpus = Path(args.neg_corpus)
    if not corpus.exists():
        raise SystemExit(f"找不到 --neg-corpus 指定的语料：{corpus}")

    eval_gold: set[int] = set()
    eval_queries: set[str] = set()
    if EVAL_SET.exists():
        for it in json.loads(EVAL_SET.read_text(encoding="utf-8"))["items"]:
            g = it.get("gold_parent_index")
            if isinstance(g, int):
                eval_gold.add(g)
            eval_queries.add(it["query"])

    doc = get_parser(corpus).parse(corpus)
    _, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    src = [p for p in parents if p.metadata["parent_index"] not in eval_gold]
    pool = [p.parent_text for p in src]
    print(f"负样本语料：{corpus}，{len(parents)} 父块，排除评测 gold 后 {len(src)} 个可用", flush=True)

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    rng = random.Random(args.seed)
    n_neg = round(args.neg_ratio * len(records))

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ok = drop = 0
    with out.open("w", encoding="utf-8") as f:
        for line in Path(args.base).read_text(encoding="utf-8").splitlines():
            if line.strip():
                f.write(line + "\n")
        f.flush()
        order = src[:]
        rng.shuffle(order)
        for p in order:
            if ok >= n_neg:
                break
            gold_text = p.parent_text
            others = [q.parent_text for q in src if q.parent_chunk_id != p.parent_chunk_id]
            if len(others) < 4:
                continue
            refs = [gold_text] + rng.sample(others, 3)
            rng.shuffle(refs)
            gold_pos = refs.index(gold_text) + 1
            try:
                data = _parse_json(client.chat.completions.create(
                    model=settings.deepseek_model,
                    messages=[{"role": "system", "content": GEN_SYSTEM},
                              {"role": "user", "content":
                               f"【参考资料】\n{_refs_str(refs)}\n\n【目标资料编号】{gold_pos}"}],
                    temperature=0.9,
                    max_tokens=1024,
                    response_format={"type": "json_object"},
                ).choices[0].message.content)
                query = (data.get("query") or "").strip()
                answer = (data.get("answer") or "").strip()
            except Exception as e:  # noqa: BLE001
                drop += 1
                print(f"  生成 query 失败，丢弃：{e}", flush=True)
                continue
            if not query or query in eval_queries or not _valid_citations(answer, gold_pos, len(refs)):
                drop += 1
                continue
            # 比"只排除被引用资料"更严：query 生成时用到的 4 条全部排除，
            # 保证负样本资料与造 query 的资料完全不重叠，由 DeepSeek 校验兜底。
            neg_refs = _make_negative(client, query, set(refs), pool, rng)
            if neg_refs is None:
                drop += 1
                print(f"  负样本 {ok + drop} 校验未通过，丢弃（query={query[:30]}）", flush=True)
                continue
            _write_negative(f, query, neg_refs)
            ok += 1
            print(f"  负样本 {ok}/{n_neg} 已写入（丢弃 {drop}）", flush=True)
    print(f"\n完成：正样本 {len(records)} 条 + 负样本 {ok} 条（目标 {n_neg}，丢弃 {drop}），"
          f"耗时 {time.perf_counter() - t0:.0f}s → {out}", flush=True)
    if ok < n_neg:
        print(f"警告：只生成 {ok}/{n_neg} 条，可重跑或调大 --neg-ratio 前的候选池", flush=True)


def _neg_only(args, out: Path) -> None:
    """读已有正样本，为其配负样本，正样本原样保留、写到新文件。"""
    base = Path(args.base)
    if not base.exists():
        raise SystemExit(f"找不到 --base 指定的正样本文件：{base}")
    if out.resolve() == base.resolve():
        raise SystemExit("--out 不能等于 --base，负样本必须写到新文件（避免覆盖已有训练集）")

    records = [json.loads(line) for line in base.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.neg_corpus:
        _neg_only_domain(args, out, records)
        return
    pairs: list[tuple[str, frozenset[str]]] = []
    seen: set[str] = set()
    unmapped_total = 0
    for rec in records:
        msgs = {m["role"]: m["content"] for m in rec.get("messages", [])}
        parsed = _split_user_content(msgs.get("user", ""))
        if not parsed:
            continue
        refs, query = parsed
        cited = _cited_texts(msgs.get("assistant", ""), refs)
        if not cited or query in seen:
            continue
        seen.add(query)
        pairs.append((query, frozenset(cited)))

    doc = get_parser(REAL_MD).parse(REAL_MD)
    _, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    pool = [p.parent_text for p in parents]
    print(f"正样本：{base} 共 {len(records)} 条，可配负样本的 {len(pairs)} 条", flush=True)

    # 旧样本引用的资料 → 当前父块（模糊映射），保证负样本里不会残留 gold
    mapped_pairs = []
    for query, cited in pairs:
        matched, unmapped = _map_to_pool(set(cited), pool)
        unmapped_total += unmapped
        if matched:
            mapped_pairs.append((query, frozenset(matched)))
    pairs = mapped_pairs
    print(f"被引用资料可映射到当前语料的 {len(pairs)} 条；无法映射 {unmapped_total} 处", flush=True)

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    rng = random.Random(args.seed)
    n_neg = round(args.neg_ratio * len(records))

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out.open("w", encoding="utf-8") as f:
        for line in base.read_text(encoding="utf-8").splitlines():
            if line.strip():
                f.write(line + "\n")
        f.flush()
        ok, drop = _append_negatives(client, pairs, pool, n_neg, f, rng)
    print(f"\n完成：正样本 {len(records)} 条 + 负样本 {ok} 条（请求 {n_neg}，丢弃 {drop}），"
          f"耗时 {time.perf_counter() - t0:.0f}s → {out}", flush=True)


def _parse_json(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    text = text.strip()
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1 and e > s:
        text = text[s : e + 1]
    return json.loads(text)


def _refs_str(refs: list[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(refs, 1))


def _valid_citations(answer: str, gold_pos: int, n_refs: int) -> bool:
    """答案必须引用 gold 编号，且所有引用编号都在 [1..n_refs]。"""
    cites = [int(x) for x in _CIT_RE.findall(answer)]
    if not cites:
        return False
    if gold_pos not in cites:
        return False
    if any(i < 1 or i > n_refs for i in cites):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-parent", type=int, default=15, help="每个父块生成的样本数")
    ap.add_argument("--fresh", action="store_true", help="清空输出文件重来")
    ap.add_argument("--limit-parents", type=int, default=0, help="只处理前 N 个父块（0=全部，调试用）")
    ap.add_argument("--neg-ratio", type=float, default=0.0,
                    help="负样本（资料不足→拒答）条数 / 正样本条数，如 0.12；0=不造负样本")
    ap.add_argument("--neg-only", action="store_true",
                    help="不生成正样本，只为已有 --base 配负样本，输出到 --out")
    ap.add_argument("--neg-corpus", type=str, default="",
                    help="4b：负样本改用该语料（如 data/docs/wiki_zh_sample.md）生成 query 与资料，需配合 --neg-only")
    ap.add_argument("--base", type=str, default=str(OUT), help="--neg-only 读取的正样本文件（默认 data/sft_data.jsonl）")
    ap.add_argument("--out", type=str, default="",
                    help="输出文件（默认：普通模式 data/sft_data.jsonl；--neg-only 模式 data/sft_data_p2.jsonl）")
    ap.add_argument("--seed", type=int, default=20261017, help="随机种子（干扰块抽样、负样本抽取）")
    args = ap.parse_args()

    if args.out:
        out = Path(args.out)
    elif args.neg_only:
        out = OUT.parent / "sft_data_p2.jsonl"
    else:
        out = OUT
    if not 0.0 <= args.neg_ratio < 1.0:
        raise SystemExit("--neg-ratio 需在 [0, 1) 之间")

    if args.neg_only:
        if args.neg_ratio <= 0:
            raise SystemExit("--neg-only 需要同时指定 --neg-ratio > 0")
        _neg_only(args, out)
        return

    if args.fresh and out.exists():
        out.unlink()

    # 评测集 query 去重（防泄漏）
    eval_queries = set()
    if EVAL_SET.exists():
        eval_queries = {it["query"] for it in json.loads(EVAL_SET.read_text(encoding="utf-8"))["items"]}

    doc = get_parser(REAL_MD).parse(REAL_MD)
    _, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    n_parents = len(parents)
    if args.limit_parents > 0:
        parents = parents[: args.limit_parents]
    print(f"语料：{n_parents} 父块，每个生成 {args.per_parent} 条", flush=True)

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    rng = random.Random(args.seed)
    pool = [p.parent_text for p in parents]

    n_ok = n_drop = 0
    neg_pairs: list[tuple[str, frozenset[str]]] = []  # (query, 需排除的父块) —— 供负样本复用
    t0 = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for pi, gold in enumerate(parents):
            gold_text = gold.parent_text
            others = [p.parent_text for p in parents if p.parent_chunk_id != gold.parent_chunk_id]
            for k in range(args.per_parent):
                n_distractors = min(3, len(others))
                distractors = rng.sample(others, n_distractors) if n_distractors else []
                refs = [gold_text] + distractors
                rng.shuffle(refs)
                gold_pos = refs.index(gold_text) + 1
                n_refs = len(refs)

                gen_user = f"【参考资料】\n{_refs_str(refs)}\n\n【目标资料编号】{gold_pos}"
                try:
                    data = _parse_json(client.chat.completions.create(
                        model=settings.deepseek_model,
                        messages=[{"role": "system", "content": GEN_SYSTEM},
                                  {"role": "user", "content": gen_user}],
                        temperature=0.9,
                        max_tokens=1024,
                        response_format={"type": "json_object"},
                    ).choices[0].message.content)
                    query, answer = (data.get("query") or "").strip(), (data.get("answer") or "").strip()
                except Exception as e:  # noqa: BLE001
                    n_drop += 1
                    print(f"  [{pi}-{k}] 生成解析失败，丢弃：{e}", flush=True)
                    continue

                # 规则校验
                if not query or not answer or query in eval_queries or not _valid_citations(answer, gold_pos, n_refs):
                    n_drop += 1
                    continue

                # LLM 质检
                try:
                    chk = _parse_json(client.chat.completions.create(
                        model=settings.deepseek_model,
                        messages=[{"role": "system", "content": CHECK_SYSTEM},
                                  {"role": "user", "content":
                                   f"【参考资料】\n{_refs_str(refs)}\n\n【问题】\n{query}\n\n【答案】\n{answer}"}],
                        temperature=0.0,
                        max_tokens=256,
                        response_format={"type": "json_object"},
                    ).choices[0].message.content)
                    valid = str(chk.get("valid", "")).strip().lower() in {"true", "1", "yes"}
                except Exception:  # noqa: BLE001
                    valid = False

                if not valid:
                    n_drop += 1
                    continue

                rec = {"messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"【参考资料】\n{_refs_str(refs)}\n\n【问题】\n{query}"},
                    {"role": "assistant", "content": answer},
                ]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
                # 负样本复用这条 query 时，gold 和它实际引用的资料都要拿掉
                neg_pairs.append((query, frozenset({gold_text} | _cited_texts(answer, refs))))

            print(f"父块 {pi} 完成，累计有效 {n_ok} / 丢弃 {n_drop}", flush=True)

        n_neg_ok = n_neg_drop = 0
        if args.neg_ratio > 0:
            n_neg = round(args.neg_ratio * n_ok)
            print(f"\n生成负样本：请求 {n_neg} 条（{n_neg}/{n_ok} ≈ {args.neg_ratio:.0%}）", flush=True)
            n_neg_ok, n_neg_drop = _append_negatives(client, neg_pairs, pool, n_neg, f, rng)

    print(f"\n完成：正样本 {n_ok} 条，丢弃 {n_drop} 条；负样本 {n_neg_ok} 条，丢弃 {n_neg_drop} 条；"
          f"耗时 {time.perf_counter()-t0:.0f}s，输出 {out}", flush=True)


if __name__ == "__main__":
    main()
