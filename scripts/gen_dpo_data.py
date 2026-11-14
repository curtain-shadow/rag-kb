# -*- coding: utf-8 -*-
r"""生成 DPO 偏好对数据（RLAIF 离线版，judge=DeepSeek、chosen=SFT LoRA、rejected=base）。

自噬约束（关键）：偏好对的 query 必须独立生成，**绝不取自 data/eval_set.json 的 200 条评测集**。
做法：从维基父块中抽出一批「评测集未用作 gold」的安全父块，用 DeepSeek 为每个父块新造一个 query。

偏好对构造（信号强、区分度大，针对 SFT 的短板）：
- chosen  = SFT 模型输出（base + data/lora_qwen_rag，temperature=0.3，带 [i] 引用、忠实）。
- rejected = base 模型输出（无 adapter，temperature=0.3，几乎不引用、易编造）。

两版由同一 prompt（参考资料 = gold 父块 + 3 干扰，与线上 rag.py 完全同构）生成，
再用 DeepSeek judge 打「忠实度 + 引用准确率」复核：SFT 版必须明显优于 base 版才算有效对。

流程分四阶段（base/SFT 两模型不同时占显存，8GB 卡逐阶段加载）：
1. DeepSeek 为全部候选父块生成 query + 构造 prompt（云端，快）。
2. 加载 base 模型 → 全部 rejected。
3. 卸载 base、加载 SFT 模型 → 全部 chosen。
4. judge 复核 chosen vs rejected，合格写入 data/dpo_data.jsonl。

跑法：
    D:\profession\venv\Scripts\python.exe scripts\gen_dpo_data.py --n-pairs 150 [--fresh]

产出：data/dpo_data.jsonl（每行 {"prompt":[system,user],"chosen":str,"rejected":str}），
进度：data/dpo_gen_progress.json（已完成候选父块下标，断点续跑）。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401
from openai import OpenAI

from src.chunking import ParentChildChunker
from src.config import settings
from src.llm import LocalModelClient
from src.parsing import get_parser
from src.rag import SYSTEM_PROMPT

CORPUS = Path(__file__).resolve().parent.parent / "data" / "docs" / "wiki_zh_sample.md"
EVAL_SET = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"
OUT = Path(__file__).resolve().parent.parent / "data" / "dpo_data.jsonl"
PROGRESS = Path(__file__).resolve().parent.parent / "data" / "dpo_gen_progress.json"
# 阶段检查点：进程被杀（会话结束/断电）后可从断点续跑，不必重算阶段1/2/3
CKPT_TASKS = Path(__file__).resolve().parent.parent / "data" / "dpo_tasks.json"
CKPT_REJECTED = Path(__file__).resolve().parent.parent / "data" / "dpo_rejected.jsonl"
CKPT_CHOSEN = Path(__file__).resolve().parent.parent / "data" / "dpo_chosen.jsonl"

BASE_MODEL = r"D:\profession\models\Qwen2.5-1.5B-Instruct"
SFT_ADAPTER = Path(__file__).resolve().parent.parent / "data" / "lora_qwen_rag"

# 与 fix_sensitive_eval.py 同款敏感词，命中即跳过（避免 DeepSeek 内容审核拦截 query 生成 / judge）。
BLOCKLIST = [
    "政治局", "中央委员会", "总书记", "国家主席", "国务院", "党代会", "共产党", "革命",
    "解放军", "苏联", "共产主义", "台湾", "香港", "新疆", "西藏", "文革", "六四",
    "中美", "外交", "战争", "军队", "政府", "主席", "总理", "领导人", "镇压", "暴动",
]

_CIT_RE = re.compile(r"\[\d+\]")

GEN_SYSTEM = (
    "你是 RAG 偏好数据构造专家。给定一段维基百科【资料】，构造一个具体、自然的中文问题，"
    "答案必须能直接从【资料】中找到。要求：具体、指向明确、偏好事实型问题（…是什么 / …包含哪些 / …的特点 / …何时 / …多少），"
    "避免“请介绍…”这种过泛提问。只输出 JSON：{\"query\":\"...\"}"
)

FAITH_SYSTEM = (
    "你是严格的评测裁判。把【模型答案】拆成若干原子陈述，逐条判断该陈述是否能在【参考资料】中找到依据。"
    "只依据【参考资料】判断，不要引入你的外部知识；参考资料编号 [i] 只是提示，判断依据是陈述内容是否在资料中出现，"
    "而不是引用标号对不对。若答案整体声明「资料不足」且资料确实不足，则算一条 grounded=true 的陈述。"
    "输出 JSON：{\"statements\":[{\"statement\":\"...\",\"grounded\":true,\"reason\":\"...\"}]}"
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


def _refs_str(refs: list[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(refs, 1))


def _is_safe(text: str) -> bool:
    return not any(w in text for w in BLOCKLIST)


def _judge_json(client, system: str, user: str, max_tokens: int = 4000):
    def _call(mt: int):
        resp = client.chat.completions.create(
            model=settings.deepseek_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=mt,
            response_format={"type": "json_object"},
        )
        return _parse_json(resp.choices[0].message.content)

    try:
        return _call(max_tokens)
    except (json.JSONDecodeError, ValueError):
        return _call(8000)


def _score_faithfulness(client, query: str, answer: str, refs: str) -> float:
    user = f"【参考资料】\n{refs}\n\n【问题】\n{query}\n\n【模型答案】\n{answer}"
    data = _judge_json(client, FAITH_SYSTEM, user)
    stmts = data.get("statements", []) or []
    if not stmts:
        return 0.0
    grounded = sum(1 for s in stmts if _to_bool(s.get("grounded")))
    return grounded / len(stmts)


def _score_citation(client, query: str, answer: str, refs: str) -> tuple[int, int]:
    user = f"【参考资料】\n{refs}\n\n【问题】\n{query}\n\n【模型答案】\n{answer}"
    data = _judge_json(client, CIT_SYSTEM, user)
    cites = data.get("citations", []) or []
    n_total = len(cites)
    n_acc = sum(1 for c in cites if _to_bool(c.get("accurate")))
    return n_acc, n_total


def _rank_key(faith: float, n_acc: int, n_total: int) -> tuple[float, float]:
    """排序键：忠实度为主，引用准确率为次。"""
    cit = n_acc / max(1, n_total) if n_total > 0 else 0.0
    return (faith, cit)


def _gen_answer(gen, prompt, temperature, seed):
    return (gen.chat(prompt, temperature=temperature, max_tokens=512, seed=seed) or "").strip()


def _load_pi_map(path: Path) -> dict[int, dict]:
    """读检查点 jsonl 为 {父块下标: 记录}；跳过被杀进程留下的半行。"""
    m: dict[int, dict] = {}
    if not path.exists():
        return m
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            m[int(rec["pi"])] = rec
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=150, help="目标偏好对数量")
    ap.add_argument("--candidates", type=int, default=0,
                    help="候选父块数（0=自动取 n-pairs*2，留丢弃余量）")
    ap.add_argument("--temperature", type=float, default=0.3, help="SFT/base 采样温度（与线上一致）")
    ap.add_argument("--min-faith-gap", type=float, default=0.0,
                    help="chosen 忠实度需超过 rejected 的最小差值，否则丢弃")
    ap.add_argument("--min-chosen-cit-prec", type=float, default=1.0,
                    help="chosen 引用准确率最低门槛（1.0=引用须全部准确），不达标丢弃该候选")
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--fresh", action="store_true", help="清空输出与进度重来")
    args = ap.parse_args()

    n_candidates = args.candidates or max(args.n_pairs, int(args.n_pairs * 2))

    if args.fresh:
        for p in (OUT, PROGRESS, CKPT_TASKS, CKPT_REJECTED, CKPT_CHOSEN):
            if p.exists():
                p.unlink()

    n_done = 0
    if OUT.exists():
        with open(OUT, encoding="utf-8") as f:
            n_done = sum(1 for l in f if l.strip())
    done_parents: list[int] = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else []

    if n_done >= args.n_pairs:
        print(f"已有 {n_done} 对 ≥ 目标 {args.n_pairs}，无需再生成", flush=True)
        return

    used_gold = set()
    eval_queries = set()
    if EVAL_SET.exists():
        ev = json.loads(EVAL_SET.read_text(encoding="utf-8"))
        used_gold = {it["gold_parent_index"] for it in ev["items"]}
        eval_queries = {it["query"] for it in ev["items"]}

    doc = get_parser(CORPUS).parse(CORPUS)
    _, parents = ParentChildChunker(child_size=512, parent_size=1536).chunk(doc)

    safe_idx = [i for i, p in enumerate(parents)
                if _is_safe(p.text[:200]) and i not in used_gold]
    rng = random.Random(args.seed)
    rng.shuffle(safe_idx)
    candidates = [i for i in safe_idx[:n_candidates] if i not in done_parents]
    print(f"父块 {len(parents)}，安全未用 {len(safe_idx)}，本轮待处理候选 {len(candidates)}，目标 {args.n_pairs} 对",
          flush=True)

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)

    # ---------- 阶段 1：DeepSeek 为每个候选生成 query + 构造 prompt（云端） ----------
    tasks: list[dict] = []  # {pi, query, refs_block, prompt}
    drop = {"query_gen_fail": 0, "query_invalid": 0}
    if CKPT_TASKS.exists():
        tasks = json.loads(CKPT_TASKS.read_text(encoding="utf-8"))
        print(f"阶段1 复用检查点：{len(tasks)} 个任务（跳过云端 query 生成）", flush=True)
    else:
        for ci, pi in enumerate(candidates):
            gold_text = parents[pi].parent_text
            others = [p.parent_text for p in parents
                      if p.parent_chunk_id != parents[pi].parent_chunk_id and _is_safe(p.text[:200])]
            try:
                qdata = _parse_json(client.chat.completions.create(
                    model=settings.deepseek_model,
                    messages=[{"role": "system", "content": GEN_SYSTEM},
                              {"role": "user", "content": f"【资料】\n{gold_text[:2000]}"}],
                    temperature=0.5,
                    max_tokens=256,
                    response_format={"type": "json_object"},
                ).choices[0].message.content)
                query = (qdata.get("query") or "").strip()
            except Exception as e:  # noqa: BLE001
                drop["query_gen_fail"] += 1
                print(f"  [{ci}] query 生成失败，跳过：{e}", flush=True)
                continue

            if not query or not _is_safe(query) or query in eval_queries:
                drop["query_invalid"] += 1
                continue

            n_distractors = min(3, len(others))
            distractors = rng.sample(others, n_distractors) if n_distractors else []
            refs = [gold_text] + distractors
            rng.shuffle(refs)
            refs_block = _refs_str(refs)
            prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"【参考资料】\n{refs_block}\n\n【问题】\n{query}"},
            ]
            tasks.append({"pi": pi, "query": query, "refs_block": refs_block, "prompt": prompt})

        CKPT_TASKS.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
        print(f"阶段1 完成：query 有效 {len(tasks)} / 候选 {len(candidates)}（已写检查点）", flush=True)

    # ---------- 阶段 2：base 模型生成 rejected ----------
    rej_map = _load_pi_map(CKPT_REJECTED)
    todo = [t for t in tasks if t["pi"] not in rej_map]
    print(f"阶段2：rejected 已有 {len(rej_map)}，本轮待生成 {len(todo)}", flush=True)
    if todo:
        print("加载 base 模型（无 adapter）生成 rejected…", flush=True)
        gen_base = LocalModelClient(model_path=BASE_MODEL, adapter_path=None)
        with CKPT_REJECTED.open("a", encoding="utf-8") as f:
            for i, t in enumerate(todo, 1):
                t["rejected"] = _gen_answer(gen_base, t["prompt"], args.temperature, args.seed)
                f.write(json.dumps({"pi": t["pi"], "rejected": t["rejected"]}, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  rejected {i}/{len(todo)}", flush=True)
        del gen_base
        import torch
        torch.cuda.empty_cache()
        rej_map = _load_pi_map(CKPT_REJECTED)
    for t in tasks:
        t["rejected"] = rej_map[t["pi"]]["rejected"]

    # ---------- 阶段 3：SFT 模型生成 chosen ----------
    cho_map = _load_pi_map(CKPT_CHOSEN)
    todo = [t for t in tasks if t["pi"] not in cho_map]
    print(f"阶段3：chosen 已有 {len(cho_map)}，本轮待生成 {len(todo)}", flush=True)
    if todo:
        print("加载 SFT 模型（+ lora_qwen_rag）生成 chosen…", flush=True)
        gen_sft = LocalModelClient(model_path=BASE_MODEL, adapter_path=str(SFT_ADAPTER))
        with CKPT_CHOSEN.open("a", encoding="utf-8") as f:
            for i, t in enumerate(todo, 1):
                t["chosen"] = _gen_answer(gen_sft, t["prompt"], args.temperature, args.seed)
                f.write(json.dumps({"pi": t["pi"], "chosen": t["chosen"]}, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  chosen {i}/{len(todo)}", flush=True)
        del gen_sft
        import torch
        torch.cuda.empty_cache()
        cho_map = _load_pi_map(CKPT_CHOSEN)
    for t in tasks:
        t["chosen"] = cho_map[t["pi"]]["chosen"]

    # ---------- 阶段 4：judge 复核 chosen > rejected，写入偏好对 ----------
    def _mark(pi: int) -> None:
        """记录已处理父块并立即落盘——阶段4 跑一半被杀也不会重复计对。"""
        done_parents.append(pi)
        PROGRESS.write_text(json.dumps(done_parents, ensure_ascii=False), encoding="utf-8")

    n_ok = n_done
    drop.update({"empty": 0, "judge_fail": 0, "not_better": 0, "chosen_cit_impure": 0})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as f:
        for t in tasks:
            chosen, rejected, query, refs_block = t["chosen"], t["rejected"], t["query"], t["refs_block"]
            if not chosen or not rejected or chosen == rejected:
                drop["empty"] += 1
                _mark(t["pi"])
                continue
            try:
                f_chosen = _score_faithfulness(client, query, chosen, refs_block)
                f_rejected = _score_faithfulness(client, query, rejected, refs_block)
                c_chosen = _score_citation(client, query, chosen, refs_block)
                c_rejected = _score_citation(client, query, rejected, refs_block)
            except Exception as e:  # noqa: BLE001
                drop["judge_fail"] += 1
                print(f"  judge 失败：{e}", flush=True)
                _mark(t["pi"])
                continue

            r_chosen = _rank_key(f_chosen, c_chosen[0], c_chosen[1])
            r_rejected = _rank_key(f_rejected, c_rejected[0], c_rejected[1])
            # 硬门槛：chosen 引用必须「准确」（默认 100%），否则丢弃——让偏好信号对齐「引用准」而非「引用有」
            if c_chosen[1] == 0 or c_chosen[0] / c_chosen[1] < args.min_chosen_cit_prec:
                drop["chosen_cit_impure"] += 1
                _mark(t["pi"])
                continue
            # SFT 必须明显优于 base；引用准确率至少要持平，忠实度不能反超
            if not (r_chosen > r_rejected and f_chosen >= f_rejected - args.min_faith_gap):
                drop["not_better"] += 1
                _mark(t["pi"])
                continue

            rec = {"prompt": t["prompt"], "chosen": chosen, "rejected": rejected}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done_parents.append(t["pi"])
            n_ok += 1
            print(f"  有效对 +1（{n_ok}/{args.n_pairs}）faith {f_rejected:.2f}→{f_chosen:.2f} "
                  f"cit {c_rejected[0]}/{c_rejected[1]}→{c_chosen[0]}/{c_chosen[1]}  {query[:24]}",
                  flush=True)
            if n_ok >= args.n_pairs:
                print(f"已达目标 {args.n_pairs} 对，提前停止（剩余候选未 judge）", flush=True)
                break

    PROGRESS.write_text(json.dumps(done_parents, ensure_ascii=False), encoding="utf-8")
    print(f"\n完成：有效 {n_ok} 对 / 本轮候选 {len(candidates)}，输出 {OUT}", flush=True)
    print(f"丢弃原因：{json.dumps(drop, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
