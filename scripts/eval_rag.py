# -*- coding: utf-8 -*-
r"""端到端评测：LLM-as-judge（DeepSeek 当裁判）+ 检索 Hit Rate。

三个端到端指标（自实现 judge，不依赖 ragas）：
1. 忠实度 Faithfulness —— 把答案拆成原子陈述，逐条判断是否能在【参考资料】找到依据（不编造）。
2. 答案相关性 Answer Relevance —— 对照参考答案，1-5 分判断答案是否直接、完整回答。
3. 引用准确率 Citation Accuracy —— 逐条判断 [i] 是否准确指向支撑该句结论的资料。

外加检索侧 Hit Rate@k：gold 父块是否落在 Cross-Encoder 重排后 top-k（复用 eval_ablation 口径，
但 gold 标注已按当前 20 父块切分重新核对，纠正了文档增长导致的旧标注偏移）。

评测集：data/eval_set.json（每条含 query / reference_answer / gold_parent_index，语料路径由 corpus 字段指定）。

跑法：D:/profession/venv/Scripts/python.exe scripts/eval_rag.py [--limit N] [--runs N] [--seed S] [--fresh]
结果：增量写入 data/eval_results.json（按 (qid, run) 维度断点续跑），汇总打印均值±方差到 stdout 并写 data/eval_report.txt。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401  # 触发 HF_ENDPOINT / HF_HOME 镜像与缓存环境变量
from openai import BadRequestError, OpenAI

import torch

from src.config import settings
from src.parsing import get_parser
from src.chunking import ParentChildChunker
from src.rag import DEFAULT_GATE_THRESHOLD, RAGPipeline
from scripts.refusal_rules import is_refusal
from scripts.citation_rules import rule_check_citations, strip_citations

CORPUS_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "docs" / "wiki_zh_sample.md"
EVAL_SET = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"
RESULTS = Path(__file__).resolve().parent.parent / "data" / "eval_results.json"
REPORT = Path(__file__).resolve().parent.parent / "data" / "eval_report.txt"
SKIPPED = Path(__file__).resolve().parent.parent / "data" / "eval_skipped.json"

_CIT_RE = re.compile(r"\[\d+\]")

FAITH_SYSTEM = (
    "你是严格的评测裁判。把【模型答案】拆成若干原子陈述，逐条判断该陈述是否能在【参考资料】中找到依据。"
    "只依据【参考资料】判断，不要引入你的外部知识；参考资料编号 [i] 只是提示，判断依据是陈述内容是否在资料中出现，"
    "而不是引用标号对不对。若答案整体声明「资料不足」且资料确实不足，则算一条 grounded=true 的陈述。"
    "输出 JSON：{\"statements\":[{\"statement\":\"...\",\"grounded\":true,\"reason\":\"...\"}]}"
)

REL_SYSTEM = (
    "你是严格的评测裁判。判断【模型答案】是否直接、完整地回答了【问题】，对照【参考答案】判断。"
    "评分 1-5：5=完全命中要点无关键遗漏无冗余；4=命中主要要点有小遗漏或小冗余；3=部分命中有较明显遗漏或偏离；"
    "2=明显偏离只沾边；1=答非所问。输出 JSON：{\"relevance\":3,\"reason\":\"...\"}"
)

CIT_SYSTEM = (
    "你是严格的评测裁判。检查【模型答案】中每个引用标注 [i] 是否准确：编号 i 对应的【参考资料】第 i 条是否确实"
    "支撑该引用所在句子的结论。引用「对」的标准是该资料内容确实支持该句结论，而不是张冠李戴；引用不存在编号则 accurate=false。"
    "若答案没有任何 [i] 引用，返回 {\"citations\":[]}。输出 JSON：{\"citations\":[{\"index\":1,\"accurate\":true,\"reason\":\"...\"}]}"
)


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


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "1", "yes", "是", "真"}


def _to_int(v, default=0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _judge_json(client, system: str, user: str, max_tokens: int = 4000, seed: int | None = None):
    def _call(mt: int):
        kwargs: dict = dict(
            model=settings.deepseek_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=mt,
            response_format={"type": "json_object"},
        )
        if seed is not None:
            kwargs["seed"] = seed
        resp = client.chat.completions.create(**kwargs)
        return _parse_json(resp.choices[0].message.content)

    try:
        return _call(max_tokens)
    except (json.JSONDecodeError, ValueError):
        # 解析失败通常是 judge 返回的 JSON 被 max_tokens 截断；加大额度重试一次
        return _call(8000)


def _refs_str(sources: list[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(sources, 1))


def _score_faithfulness(client, query: str, answer: str, refs: str, seed: int | None = None) -> tuple[float, list]:
    user = f"【参考资料】\n{refs}\n\n【问题】\n{query}\n\n【模型答案】\n{answer}"
    data = _judge_json(client, FAITH_SYSTEM, user, seed=seed)
    stmts = data.get("statements", []) or []
    if not stmts:
        return 0.0, []
    grounded = sum(1 for s in stmts if _to_bool(s.get("grounded")))
    return grounded / len(stmts), stmts


def _score_relevance(client, query: str, answer: str, reference: str, seed: int | None = None) -> tuple[float, str]:
    user = f"【问题】\n{query}\n\n【参考答案】\n{reference}\n\n【模型答案】\n{answer}"
    data = _judge_json(client, REL_SYSTEM, user, seed=seed)
    rel = _to_int(data.get("relevance"), 3)
    rel = max(1, min(5, rel))
    return rel, data.get("reason", "")


def _score_citation(client, query: str, answer: str, refs: str, seed: int | None = None) -> tuple[list, int, int]:
    user = f"【参考资料】\n{refs}\n\n【问题】\n{query}\n\n【模型答案】\n{answer}"
    data = _judge_json(client, CIT_SYSTEM, user, seed=seed)
    cites = data.get("citations", []) or []
    n_total = len(cites)
    n_acc = sum(1 for c in cites if _to_bool(c.get("accurate")))
    return cites, n_acc, n_total


def _load_done(results_path: Path) -> tuple[dict[str, dict], dict | None]:
    """读断点缓存，同时返回文件里的 config 元数据（P31：防止跨 adapter 误复用）。"""
    if not results_path.exists():
        return {}, None
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
        out = {}
        for it in data.get("items", []):
            # JSON 把 dict 键序列化成字符串，命中标记键归一化回 int，避免聚合时 KeyError
            if isinstance(it.get("hit"), dict):
                it["hit"] = {int(k): v for k, v in it["hit"].items()}
            out[f"{it['id']}:{it.get('run', 0)}"] = it
        return out, data.get("config")
    except Exception:
        return {}, None


def _load_skipped() -> set[str]:
    if not SKIPPED.exists():
        return set()
    try:
        return set(json.loads(SKIPPED.read_text(encoding="utf-8")))
    except Exception:
        return set()


def _save_skipped(skipped: set[str]) -> None:
    SKIPPED.parent.mkdir(parents=True, exist_ok=True)
    SKIPPED.write_text(json.dumps(sorted(skipped), ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    ap.add_argument("--fresh", action="store_true", help="忽略已缓存结果，重跑")
    ap.add_argument("--backend", type=str, default="", help="生成后端：deepseek | local | local-http（空=用 settings）")
    ap.add_argument("--model", type=str, default="", help="local 后端基座路径")
    ap.add_argument("--adapter", type=str, default="", help="local 后端 LoRA adapter 路径")
    ap.add_argument("--http-url", type=str, default="", help="local-http 后端 base_url（如 http://127.0.0.1:8080/v1）")
    ap.add_argument("--http-model", type=str, default="", help="local-http 后端模型名")
    ap.add_argument("--out", type=str, default="", help="结果 JSON 输出路径（空=默认）")
    ap.add_argument("--report", type=str, default="", help="报告 txt 输出路径（空=默认）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（生成采样可复现；judge 固定用此 seed）")
    ap.add_argument("--runs", type=int, default=1, help="多次运行次数，报均值±方差（默认 1）")
    ap.add_argument("--gate-threshold", type=float, default=0.0,
                    help="检索侧拒答门控：top-1 重排分低于该值时直接拒答（评测默认 0=关闭，"
                         "保持与历史结果可比；生产 RAGPipeline 默认 "
                         f"{DEFAULT_GATE_THRESHOLD}）")
    ap.add_argument("--cit-rule-check", action="store_true",
                    help="跑确定性引用规则（E2/P17）并单列规则覆盖率；仅诊断、不覆盖裁判判分")
    ap.add_argument(
        "--eval-set",
        type=str,
        default="",
        help="评测集 json 路径（空=默认 data/eval_set.json；域外泛化评测传 data/eval_ood_set.json，"
        "其 corpus 字段指向新闻语料）",
    )
    args = ap.parse_args()

    # 生成后端切换（在构建 pipeline 前生效；judge 始终用 DeepSeek，保证评测口径一致）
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
    results_path = Path(args.out) if args.out else RESULTS
    report_path = Path(args.report) if args.report else REPORT

    eval_set_path = Path(args.eval_set) if args.eval_set else EVAL_SET
    print(f"评测集：{eval_set_path}", flush=True)
    eval_data = json.loads(eval_set_path.read_text(encoding="utf-8"))
    items = eval_data["items"]
    if args.limit > 0:
        items = items[: args.limit]

    # 1) 建索引 + 父块映射（gold index -> parent_chunk_id）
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
    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)

    # 2) 断点续跑（按 (qid, run) 维度缓存）；结果文件带 config，配置不一致直接拒绝复用（P31）
    run_cfg = {
        "backend": settings.llm_backend,
        "model": str(Path(settings.local_model_path).resolve()),
        "adapter": str(Path(settings.local_adapter_path).resolve()) if settings.local_adapter_path else "",
        "eval_set": str(eval_set_path.resolve()),
        "seed": args.seed,
        "runs": args.runs,
        "gate_threshold": args.gate_threshold,
        "cit_rule_check": args.cit_rule_check,
    }
    done, cached_cfg = ({}, None) if args.fresh else _load_done(results_path)
    if done:
        if cached_cfg is None:
            print("[缓存告警] 结果文件没有 config 元数据，无法确认是否同一配置；继续复用（新增文件会自动写入 config）。",
                  flush=True)
        elif cached_cfg != run_cfg:
            raise SystemExit(
                f"[缓存拒绝] {results_path} 由不同配置生成，拒绝复用：\n"
                f"  缓存配置 = {cached_cfg}\n  本次配置 = {run_cfg}\n"
                f"  换一个 --out，或加 --fresh 重跑。"
            )
    skipped = _load_skipped()

    results = []
    t_start = time.perf_counter()
    for run_idx in range(args.runs):
        gen_seed = args.seed + run_idx
        for n, item in enumerate(items, 1):
            qid = item["id"]
            key = f"{qid}:{run_idx}"
            if key in done:
                results.append(done[key])
                print(f"[run{run_idx + 1}/{args.runs}] [{n}/{len(items)}] {qid} 已缓存，跳过", flush=True)
                continue

            if qid in skipped:
                print(f"[run{run_idx + 1}/{args.runs}] [{n}/{len(items)}] {qid} 已标记敏感，跳过", flush=True)
                continue

            query, reference, gold_idx = item["query"], item["reference_answer"], item["gold_parent_index"]
            gold_pid = idx2pid.get(gold_idx, "")

            try:
                # 端到端生成（子块检索 -> 父块去重 -> 重排 -> LLM 带引用回答）
                out = pipeline.answer(query, seed=gen_seed)
                torch.cuda.empty_cache()  # 释放本地生成后的显存碎片，防 8GB 卡 OOM 累积拖慢
                answer = out["answer"]
                sources = out["sources"]  # 与 prompt 中 [1]..[N] 一一对应
                refs = _refs_str(sources)
                final_pids = [r["id"] for r in out["trace"].get("rerank", [])]

                # 检索 Hit Rate：gold 父块是否进重排 top-k（确定性，跨 run 相同）
                hit = {1: gold_pid in final_pids[:1], 3: gold_pid in final_pids[:3], 4: gold_pid in final_pids[:4]}

                # LLM-as-judge 三指标（judge 固定 seed，temperature=0 本身确定）
                # 拒答答案（门控命中或模型自己拒）sources 为空，裁判看到空参考资料会把「资料不足」
                # 判成 grounded=true → 白送满分，等于给误拒加分（P39）。这类样本不计入忠实度。
                refused = is_refusal(answer)
                if refused:
                    faith, stmts = None, []
                else:
                    faith, stmts = _score_faithfulness(client, query, answer, refs, seed=args.seed)
                rel, rel_reason = _score_relevance(client, query, strip_citations(answer), reference, seed=args.seed)
                cites, n_acc, n_cit = _score_citation(client, query, answer, refs, seed=args.seed)
                has_cit = bool(_CIT_RE.search(answer))
                rule_cit = rule_check_citations(answer, sources) if args.cit_rule_check else None

                row = {
                    "id": qid,
                    "run": run_idx,
                    "seed": gen_seed,
                    "query": query,
                    "reference_answer": reference,
                    "gold_parent_index": gold_idx,
                    "answer": answer,
                    "sources": sources,
                    "final_parent_ids": final_pids,
                    "faithfulness": None if faith is None else round(faith, 4),
                    "statements": stmts,
                    "relevance": rel,
                    "relevance_reason": rel_reason,
                    "citation_accurate": n_acc,
                    "citation_total": n_cit,
                    "has_citation": has_cit,
                    "citations": cites,
                    "rule_citations": rule_cit,
                    "refused": refused,
                    "gated": bool(out["trace"].get("gated")),
                    "hit": hit,
                }
                results.append(row)
                done[key] = row
                results_path.parent.mkdir(parents=True, exist_ok=True)
                # 流式写盘 + 紧凑格式：json.dumps(indent=2) 会把全量结果物化成大字符串，
                # 结果集增长后（带引用的 lora 路）易触发 MemoryError；json.dump 逐段写不积内存。
                with open(results_path, "w", encoding="utf-8") as fp:
                    json.dump({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "config": run_cfg,
                               "items": list(done.values())}, fp, ensure_ascii=False)
                print(f"[run{run_idx + 1}/{args.runs}] [{n}/{len(items)}] {qid} "
                      f"忠={'—' if faith is None else f'{faith:.0%}'} 相={rel}/5 "
                      f"引={n_acc}/{n_cit} Hit@1={'Y' if hit[1] else 'N'} Hit@4={'Y' if hit[4] else 'N'}", flush=True)
            except BadRequestError as e:
                if "Content Exists Risk" in str(e):
                    # 语料/答案含敏感内容被 DeepSeek 审核拦截：该 qid 跨 run 都会命中，标记后跳过
                    skipped.add(qid)
                    _save_skipped(skipped)
                    print(f"[run{run_idx + 1}/{args.runs}] [{n}/{len(items)}] {qid} 内容审核拦截，标记跳过", flush=True)
                    continue
                raise

    # 3) 汇总（跨 run 统计均值 ± 方差）
    runs = sorted({r["run"] for r in results})

    def run_metrics(rows):
        m = len(rows)
        # 拒答样本 faithfulness=None，不进分母（P39）
        f_rows = [x["faithfulness"] for x in rows if x.get("faithfulness") is not None]
        r_faith = sum(f_rows) / len(f_rows) if f_rows else 0.0
        r_rel = sum(x["relevance"] for x in rows) / m
        r_n_cit_total = sum(x["citation_total"] for x in rows)
        r_n_cit_acc = sum(x["citation_accurate"] for x in rows)
        r_cit_prec = r_n_cit_acc / r_n_cit_total if r_n_cit_total else 0.0
        r_cit_cov = sum(1 for x in rows if x["has_citation"]) / m
        r_hit = {k: sum(1 for x in rows if x["hit"][k]) / m for k in (1, 3, 4)}
        return dict(faith=r_faith, n_faith=len(f_rows), rel=r_rel, cit_prec=r_cit_prec, cit_cov=r_cit_cov,
                    n_cit_acc=r_n_cit_acc, n_cit_total=r_n_cit_total, hit=r_hit)

    per_run = [run_metrics([r for r in results if r["run"] == ri]) for ri in runs]

    def fmt(vals, spec=".1%"):
        if len(vals) == 1:
            return format(vals[0], spec)
        return f"{format(mean(vals), spec)} ± {format(stdev(vals), spec)}"

    faith_str = fmt([m["faith"] for m in per_run])
    rel_str = fmt([m["rel"] for m in per_run], ".2f")
    cit_prec_str = fmt([m["cit_prec"] for m in per_run])
    cit_cov_str = fmt([m["cit_cov"] for m in per_run])
    n_cit_acc = sum(m["n_cit_acc"] for m in per_run)
    n_cit_total = sum(m["n_cit_total"] for m in per_run)
    hit_rate = per_run[0]["hit"]  # 检索确定性，各 run 相同

    lines = []
    lines.append("=" * 66)
    lines.append(f"端到端评测汇总（n={len(items)}，runs={args.runs}，{time.strftime('%Y-%m-%d %H:%M:%S')}）")
    lines.append("=" * 66)
    if skipped:
        lines.append(f"注：{len(skipped)} 条含敏感内容被 DeepSeek 审核拦截（Content Exists Risk），已跳过不计入指标：{', '.join(sorted(skipped))}")
    n_faith = per_run[0]["n_faith"]
    lines.append(f"忠实度 Faithfulness        {faith_str}   （有依据陈述 / 总陈述；n={n_faith}"
                 f"{'，已排除 ' + str(len(results) - n_faith) + ' 条拒答' if len(results) > n_faith else ''}）")
    lines.append(f"答案相关性 Answer Relevance {rel_str}/5   （相关性按剥离 [i] 后的答案评，E2）")
    lines.append(f"引用准确率 Citation Prec.  {cit_prec_str}   （准确引用 / 总引用 = {n_cit_acc}/{n_cit_total}）")
    lines.append(f"引用覆盖率 Citation Cov.   {cit_cov_str}   （含引用的答案 / 总答案）")
    if args.cit_rule_check:
        n_rule = {"out_of_bounds": 0, "match": 0, "gray": 0}
        n_disagree = 0
        for r in results:
            for idx, v in (r.get("rule_citations") or {}).items():
                n_rule[v] = n_rule.get(v, 0) + 1
                if v == "match":
                    llm = next((c for c in r.get("citations", []) if str(c.get("index")) == str(idx)), None)
                    if llm is not None and not llm.get("accurate"):
                        n_disagree += 1
        tot = sum(n_rule.values())
        cov = (n_rule["out_of_bounds"] + n_rule["match"]) / tot if tot else 0.0
        lines.append(f"确定性引用规则（E2）   越界 {n_rule['out_of_bounds']} / 实体命中 {n_rule['match']} / 灰区 {n_rule['gray']}"
                     f"  （规则覆盖率 {cov:.1%}）")
        lines.append(f"规则-裁判不一致         {n_disagree} 条（实体命中但裁判判错；实测均为张冠李戴，以裁判为准，规则不覆盖判分）")
    # 域内题 gold 都在 top-4，答「资料不足」就是误拒；不单列会被算成低相关性/低忠实度，看不出真因（P38）
    n_refuse = sum(1 for r in results if is_refusal(r.get("answer", "")))
    if n_refuse:
        lines.append(f"拒答（资料不足）          {n_refuse}/{len(results)} = {n_refuse/len(results):.1%}"
                     f"   ← 域内可答题被拒 = 误拒，{', '.join(r['id'] for r in results if is_refusal(r.get('answer', '')))}")
    lines.append(f"检索 Hit@1 / Hit@3 / Hit@4 {hit_rate[1]:.1%} / {hit_rate[3]:.1%} / {hit_rate[4]:.1%}   （检索确定性，方差 0）")
    lines.append("=" * 66)

    if args.runs == 1:
        lines.append("\n逐条明细（gold -> 重排 top-4 是否命中；引用 A=准确/T=总）：")
        for r in results:
            h = "".join("1" if r["hit"][1] else "·") + "".join("3" if r["hit"][3] else "·") + "".join("4" if r["hit"][4] else "·")
            fv = "—" if r["faithfulness"] is None else f"{r['faithfulness']:.0%}"
            lines.append(f"[{r['id']}] 忠={fv} 相={r['relevance']}/5 "
                         f"引={r['citation_accurate']}/{r['citation_total']} hit@134={h}  {r['query']}")
    else:
        lines.append("\n各 run 指标（用于观察方差来源）：")
        for ri, m in zip(runs, per_run):
            lines.append(f"  run{ri + 1}（seed={args.seed + ri}）: 忠={m['faith']:.1%} 相={m['rel']:.2f} "
                         f"引准={m['cit_prec']:.1%} 引覆={m['cit_cov']:.1%}")

    report = "\n".join(lines)
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\n耗时 {time.perf_counter()-t_start:.0f}s；结果已写 {results_path} 与 {report_path}")


if __name__ == "__main__":
    main()
