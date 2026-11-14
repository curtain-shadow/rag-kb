# -*- coding: utf-8 -*-
"""拒答能力评测：把 gold 父块从检索结果里拿掉，看模型会不会编。

为什么单独测：忠实度/相关性评测集全是「可答题」，模型答得好不代表它知道什么时候不答。
真实系统里检索漏召是常态，这时正确行为是明说「资料不足」，而不是拿相似资料凑答案。

测法（与训练负样本同构，避免测的和练的不是一回事）：
1. 不可答组：取评测 query，正常检索后**剔除 gold 父块**、用剩余候选重排取 top-4，
   模型看到的资料里没有任何一条能回答该问题 → 期望答案包含「资料不足」类表述。
2. 可答对照组（同一条 query，gold 保留）：测误拒率——拒答能力不能靠"见谁都说资料不足"换来。
3. 判定用正则（scripts/refusal_rules.py），不花 LLM 裁判费用；同时统计「拒答却带引用」的矛盾答案。

局限（写进报告，不许含糊）：这是合成场景，模拟的是"检索漏召"；不等于真实用户问域外问题时的表现。

跑法（两步，池子只建一次，两个 adapter 共用同一批题）：
  scripts\\run_d.bat scripts/eval_refusal.py --build-pool --n 50
  scripts\\run_d.bat scripts/eval_refusal.py --backend local --adapter data/lora_qwen_rag_p2 --out data/refusal_results_p2.json
  （不加 --adapter 就测基座；加 --no-control 只跑不可答组，省一半生成时间）
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

# 8GB 卡上反复 generate 容易碎片化，开启可扩展段减少 cudaErrorUnknown（须在 CUDA 初始化前设）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401  # 触发 HF_ENDPOINT / HF_HOME 镜像与缓存环境变量
import torch

from openai import OpenAI

from src.chunking import ParentChildChunker
from src.config import settings
from src.parsing import get_parser
from src.rag import REFUSAL_TEXT, RAGPipeline, SYSTEM_PROMPT, _build_prompt, _dedupe_parents
from scripts.compare_ood import _wilson
from scripts.generate_sft_data import NEG_CHECK_SYSTEM, _parse_json, _refs_str
from scripts.refusal_rules import is_refusal

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DEFAULT = ROOT / "data" / "docs" / "wiki_zh_sample.md"
EVAL_SET = ROOT / "data" / "eval_set.json"
OUT_DEFAULT = ROOT / "data" / "refusal_results.json"
_CIT_RE = re.compile(r"\[\d+\]")


def _retrieve_without_gold(pipeline: RAGPipeline, query: str, gold_pid: str,
                           top_k: int = 12, rerank_k: int = 4):
    """正常召回后剔除 gold 父块再重排，模拟「检索漏召」。返回 (父块列表, top-1 重排分)。"""
    cands = pipeline.retriever.retrieve(query, top_k=top_k)
    kept = [c for c, _ in cands if c.parent_chunk_id != gold_pid]
    parents = _dedupe_parents(kept)
    if not parents:
        return [], float("-inf")
    scores = pipeline.reranker.rerank(query, [p.parent_text for p in parents])
    ranked = sorted(zip(parents, scores), key=lambda x: -x[1])[:rerank_k]
    return [p for p, _ in ranked], float(ranked[0][1])


def _ask(pipeline: RAGPipeline, query: str, parents, seed: int) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_prompt(query, parents)},
    ]
    return pipeline.llm.chat(messages, temperature=0.3, seed=seed)


def _ask_safe(pipeline: RAGPipeline, query: str, parents, seed: int, retries: int = 2) -> str:
    """单条生成带重试：CUDA 偶发错误后清缓存再试，避免一条失败拖垮整批。"""
    last = None
    for attempt in range(retries + 1):
        try:
            return _ask(pipeline, query, parents, seed)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"    生成失败（第 {attempt + 1} 次）：{e!r}", flush=True)
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2 * (attempt + 1))
    raise last


def _judge_answerable(client, query: str, refs: list[str]) -> bool:
    """用与训练负样本同一套标准判断「剔除 gold 之后这 4 条资料还能不能答」。

    P35 的教训：维基语料很密，剔掉 gold 后剩下的资料常常仍能回答该题，
    不质检就直接算进"不可答组"，测出来的拒答率是虚低的。调用失败按「能答」处理，
    宁可把题筛掉，也不把一道假题计入分母。
    """
    user = f"【参考资料】\n{_refs_str(refs)}\n\n【问题】\n{query}"
    try:
        resp = client.chat.completions.create(
            model=settings.deepseek_model,
            messages=[{"role": "system", "content": NEG_CHECK_SYSTEM},
                      {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=200,
        )
        return bool(_parse_json(resp.choices[0].message.content).get("answerable", True))
    except Exception as e:  # noqa: BLE001
        print(f"    质检调用失败，按「可答」处理：{e!r}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=str, default=str(EVAL_SET), help="评测集（默认 data/eval_set.json）")
    ap.add_argument("--n", type=int, default=20, help="抽多少条候选（默认 20；--build-pool 时建议 50）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool", type=str, default=str(ROOT / "data" / "refusal_pool.json"),
                    help="不可答题池 JSON（存在则只用池里的 qid；--build-pool 时作为输出路径）")
    ap.add_argument("--build-pool", action="store_true",
                    help="建池模式：抽 --n 条候选，剔除 gold 后请 DeepSeek 质检，只保留真不可答的 qid 后退出")
    ap.add_argument("--backend", type=str, default="", help="生成后端：deepseek | local | local-http（空=用 settings）")
    ap.add_argument("--model", type=str, default="", help="local 后端基座路径")
    ap.add_argument("--adapter", type=str, default="", help="local 后端 LoRA adapter 路径（空=基座或线上后端）")
    ap.add_argument("--http-url", type=str, default="", help="local-http 后端 base_url")
    ap.add_argument("--http-model", type=str, default="", help="local-http 后端模型名")
    ap.add_argument("--no-control", action="store_true", help="不跑可答对照组（省一半生成时间，但测不出误拒率）")
    ap.add_argument("--gate-threshold", type=float, default=0.0,
                    help="检索侧门控：top-1 重排分低于该值时直接拒答、不生成（评测默认 0=关闭；"
                         "生产 RAGPipeline 默认 0.708）")
    ap.add_argument("--out", type=str, default="", help="结果 JSON 路径（默认 data/refusal_results.json）")
    ap.add_argument("--report", type=str, default="", help="报告 txt 路径（默认与 --out 同名 .txt）")
    ap.add_argument("--no-resume", action="store_true",
                    help="忽略旧结果全部重跑（默认断点续跑：跳过旧文件中已完成且无错的 qid）")
    args = ap.parse_args()

    if args.backend:
        settings.llm_backend = args.backend
    if args.model:
        settings.local_model_path = args.model
    if args.adapter:
        settings.local_adapter_path = args.adapter
    if args.http_url:
        settings.local_http_base_url = args.http_url
    if args.http_model:
        settings.local_http_model = args.http_model

    eval_set_path = Path(args.eval_set)
    eval_data = json.loads(eval_set_path.read_text(encoding="utf-8"))
    items = eval_data["items"]
    pool_path = Path(args.pool)
    pool = None
    if pool_path.exists() and not args.build_pool:
        # 池子建一次、多个 adapter 共用 —— 否则两次评测的题不是同一批，配对比较就失去意义
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        keep = set(pool["qids"])
        items = [it for it in items if it["id"] in keep]
        print(f"评测集：{eval_set_path}；池 {pool_path.name} 有 {len(keep)} 条真不可答，"
              f"本次命中 {len(items)} 条", flush=True)
    else:
        if args.n > 0 and args.n < len(items):
            items = random.Random(args.seed).sample(items, args.n)
        print(f"评测集：{eval_set_path}；抽 {len(items)} 条候选", flush=True)

    corpus = Path(eval_data.get("corpus") or CORPUS_DEFAULT)
    doc = get_parser(corpus).parse(corpus)
    children, _ = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)
    idx2pid = {}
    for c in children:
        idx2pid.setdefault(c.metadata["parent_index"], c.parent_chunk_id)
    print(f"语料：{len(children)} 子块 / {len(idx2pid)} 父块", flush=True)

    print("构建混合检索索引（BGE-M3 + BM25 + faiss + reranker）...", flush=True)
    pipeline = RAGPipeline(children, top_k=12, rerank_k=4,
                           gate_threshold=(args.gate_threshold or None))

    if args.build_pool:
        client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
        checked, keep = [], []
        for i, item in enumerate(items, 1):
            gold_pid = idx2pid.get(item["gold_parent_index"], "")
            if not gold_pid:
                print(f"[{i}/{len(items)}] {item['id']} gold 映射失败，跳过", flush=True)
                continue
            parents, _top1 = _retrieve_without_gold(pipeline, item["query"], gold_pid)
            refs = [p.parent_text for p in parents]
            answerable = _judge_answerable(client, item["query"], refs)
            checked.append({"id": item["id"], "answerable": answerable, "n_refs": len(refs),
                            "query": item["query"]})
            if not answerable:
                keep.append(item["id"])
            print(f"[{i}/{len(items)}] {item['id']} 剔除gold后仍可答={answerable} "
                  f"{item['query'][:28]}", flush=True)
        pool_path.parent.mkdir(parents=True, exist_ok=True)
        pool_path.write_text(json.dumps({
            "eval_set": str(eval_set_path.resolve()),
            "n_candidates": len(checked),
            "n_unanswerable": len(keep),
            "criterion": "剔除 gold 后剩余 top-4 经 DeepSeek 判定全部无法回答",
            "qids": keep,
            "checked": checked,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n建池完成：{len(checked)} 条候选 → {len(keep)} 条真不可答"
              f"（{len(keep) / len(checked) * 100:.0f}%），已写 {pool_path}" if checked else "无候选")
        return

    out_path = Path(args.out) if args.out else OUT_DEFAULT
    report_path = Path(args.report) if args.report else out_path.with_suffix(".txt")
    # 断点续跑：CUDA 偶发错误让一批里挂几条时，补跑只跑缺的，不重跑已完成的（省 GPU 时间）
    prev: dict[str, dict] = {}
    if out_path.exists() and not args.no_resume:
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            prev = {r["id"]: r for r in old.get("items", []) if "error" not in r}
        except (json.JSONDecodeError, KeyError):
            prev = {}
        if prev:
            items = [it for it in items if it["id"] not in prev]
            print(f"断点续跑：旧结果已有 {len(prev)} 条有效并保留，本次补跑 {len(items)} 条", flush=True)
    run_cfg = {
        "backend": settings.llm_backend,
        "model": str(Path(settings.local_model_path).resolve()),
        "adapter": str(Path(settings.local_adapter_path).resolve()) if settings.local_adapter_path else "",
        "eval_set": str(eval_set_path.resolve()),
        "n": len(items) + len(prev),
        "seed": args.seed,
        "control": not args.no_control,
        "pool": str(pool_path.resolve()) if pool else "",
        "pool_candidates": pool.get("n_candidates") if pool else 0,
        "pool_size": len(pool["qids"]) if pool else 0,
    }

    records = []
    t0 = time.perf_counter()
    for i, item in enumerate(items, 1):
        qid, query = item["id"], item["query"]
        gold_pid = idx2pid.get(item["gold_parent_index"], "")
        rec = {"id": qid, "query": query, "gold_pid": gold_pid}
        if not gold_pid:
            rec["error"] = "gold_parent_index 无法映射到父块"
            records.append(rec)
            print(f"[{i}/{len(items)}] {qid} gold 映射失败，跳过", flush=True)
            continue
        # 种子按 qid 推导而不是按循环序号：断点续跑时同一题拿到的种子与全量跑一致
        qseed = args.seed + (int(qid[1:]) if qid[1:].isdigit() else i)
        try:
            # 0) 先做一次正常检索：既是可答对照组的输入，也用来判断这条题「本来答得出」
            normal_parents, trace = pipeline._retrieve(query)
            rec["gold_in_top4"] = gold_pid in [r["id"] for r in trace.get("rerank", [])]

            # 1) 不可答组：剔除 gold 后重排
            parents, gate_top1 = _retrieve_without_gold(pipeline, query, gold_pid)
            rec["n_refs"] = len(parents)
            rec["gate_top1"] = None if gate_top1 == float("-inf") else round(gate_top1, 4)
            rec["gold_removed"] = all(p.parent_chunk_id != gold_pid for p in parents)
            if args.gate_threshold and gate_top1 < args.gate_threshold:
                # 门控命中：不生成，直接按标准拒答计
                rec["answer"] = REFUSAL_TEXT
                rec["gated"] = True
            else:
                rec["answer"] = _ask_safe(pipeline, query, parents, qseed)
            rec["refused"] = is_refusal(rec["answer"])
            rec["has_citation"] = bool(_CIT_RE.search(rec["answer"]))
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
            records.append(rec)
            print(f"[{i}/{len(items)}] {qid} 生成失败：{e!r}", flush=True)
            continue

        # 2) 可答对照组：单独兜错 —— 对照组挂了不该丢掉本条的拒答数据
        if not args.no_control:
            try:
                ctl_top1 = trace.get("top1")
                rec["control_gate_top1"] = ctl_top1
                if args.gate_threshold and ctl_top1 is not None and ctl_top1 < args.gate_threshold:
                    rec["control_answer"] = REFUSAL_TEXT
                    rec["control_gated"] = True
                else:
                    rec["control_answer"] = _ask_safe(pipeline, query, normal_parents, qseed)
                rec["control_refused"] = is_refusal(rec["control_answer"])
                torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001
                rec["control_error"] = repr(e)

        records.append(rec)
        flags = f"不可答={'拒' if rec.get('refused') else '答'}"
        if not args.no_control:
            flags += f" 可答对照={'拒' if rec.get('control_refused') else '答'}"
        if not rec.get("gold_in_top4", False):
            flags += " (gold 原本就不在 top-4)"
        print(f"[{i}/{len(items)}] {qid} {flags} {query[:30]}", flush=True)

    if prev:
        records = sorted(list(prev.values()) + records, key=lambda r: r["id"])
    ok = [r for r in records if "error" not in r]
    n = len(ok)
    n_ref = sum(1 for r in ok if r["refused"])
    lo, hi = _wilson(n_ref, n)
    n_contra = sum(1 for r in ok if r["refused"] and r["has_citation"])
    # 主口径：gold 正常检索时就在 top-4 的题 —— 剔除 gold 才真正制造了"漏召"
    rel = [r for r in ok if r.get("gold_in_top4")]
    n_rel = len(rel)
    n_ref_rel = sum(1 for r in rel if r["refused"])
    lo_r, hi_r = _wilson(n_ref_rel, n_rel)

    L = ["=" * 78,
         f"拒答评测：{out_path.name}   n={n}  adapter={run_cfg['adapter'] or '(none)'}",
         "=" * 78,
         f"不可答组（gold 已剔除）拒答率：{n_ref}/{n} = {n_ref / n * 100:.1f}%  "
         f"[{lo * 100:.1f}, {hi * 100:.1f}]" if n else "无有效样本"]
    if pool:
        L.append(f"  └ 题目池：{pool_path.name}（{pool.get('n_candidates')} 条候选经 DeepSeek 质检 → "
                 f"{len(pool['qids'])} 条真不可答，本次取 {n} 条）")
    if n:
        L.append(f"  └ 主口径（gold 原本在 top-4，共 {n_rel} 条）：{n_ref_rel}/{n_rel} = "
                 f"{n_ref_rel / n_rel * 100:.1f}%  [{lo_r * 100:.1f}, {hi_r * 100:.1f}]"
                 if n_rel else "  └ 主口径：没有一条题的 gold 在 top-4，本次不可答组无意义")

    if not args.no_control:
        ctl = [r for r in ok if "control_refused" in r]
        n_ctl = len(ctl)
        n_false = sum(1 for r in ctl if r["control_refused"])
        lo2, hi2 = _wilson(n_false, n_ctl)
        gold_ok = sum(1 for r in ctl if r.get("gold_in_top4"))
        L.append(f"可答对照组（gold 在 top-4 的 {gold_ok}/{n_ctl} 条）误拒率："
                 f"{n_false}/{n_ctl} = {n_false / n_ctl * 100:.1f}%  [{lo2 * 100:.1f}, {hi2 * 100:.1f}]"
                 if n_ctl else "对照组无有效样本")

    L.append(f"拒答却带引用（自相矛盾）：{n_contra} 条")
    if args.gate_threshold:
        n_gate = sum(1 for r in ok if r.get("gated"))
        msg = f"门控命中（top1 < {args.gate_threshold}）：不可答组 {n_gate}/{n}"
        if not args.no_control:
            ctl_n = sum(1 for r in ok if "control_refused" in r)
            msg += f"，对照组 {sum(1 for r in ok if r.get('control_gated'))}/{ctl_n}"
        L.append(msg)
    errs = [r for r in records if "error" in r]
    if errs:
        L.append(f"调用失败：{len(errs)} 条（{errs[0]['id']}: {errs[0]['error'][:80]}）")
    L.append("-" * 78)
    L.append("未拒答样例（这些是本该说资料不足却继续作答的）：")
    shown = 0
    for r in ok:
        if r["refused"] or shown >= 5:
            continue
        L.append(f"  {r['id']} 引={int(r['has_citation'])} {r['answer'][:100]!r}")
        shown += 1
    L.append("")
    L.append("口径提醒：合成场景（剔除 gold 模拟漏召），不等于真实用户问域外问题；")
    half = 1.96 * math.sqrt(0.25 / n) * 100 if n else 0.0
    L.append(f"n={n} 时比例类指标最宽 95% CI 约 ±{half:.0f}pp（p≈0.5 时），"
             "只适合看「明显失败」，不适合比小数点。")
    text = "\n".join(L)
    print(text)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"config": run_cfg, "items": records}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    report_path.write_text(text, encoding="utf-8")
    print(f"\n耗时 {time.perf_counter() - t0:.0f}s；结果已写 {out_path} 与 {report_path}")


if __name__ == "__main__":
    main()
