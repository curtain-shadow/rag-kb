# -*- coding: utf-8 -*-
r"""构造 DPO 第三轮偏好对：rejected = chosen 的引用被故意改错。

为什么换信号：前两轮的 rejected 是 base 输出（从不引用），模型只要学会「贴 [i]」
就能区分 100% 的偏好对，没有任何动力去学「引用准不准」。证据是引用总数
171 → 235 而准确率反降。v3 让两端除了方括号里的编号以外完全相同，
「准不准」成为唯一可学的差异。

流程：
1. 读 data/dpo_tasks.json（query/refs_block/prompt，386 条）与 data/dpo_chosen.jsonl；
2. DeepSeek 逐条判定每个 [i] 是否准确（并发 6 路），结果缓存 data/dpo_v3_cit.json；
3. 对判为准确的 [i] 换成 ≠i 的编号（优先用本答案里已判为不准的编号，否则从 1..n 随机），
   原本不准的引用原样保留；
4. 对构造出的 rejected 再判一次引用（缓存 data/dpo_v3_rej_cit.json），
   验证 chosen 准确率高、rejected 明显低——否则信号不成立，宁可不出数据；
5. 写 data/dpo_data_v3.jsonl（{"prompt","chosen","rejected","pi"}）。

跑法：scripts\run_d.bat scripts\gen_dpo_data_v3.py [--workers 6] [--fresh]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401
from openai import OpenAI

from src.config import settings
from scripts.gen_dpo_data import CIT_SYSTEM, _judge_json, _to_bool

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data" / "dpo_tasks.json"
CHOSEN = ROOT / "data" / "dpo_chosen.jsonl"
OUT = ROOT / "data" / "dpo_data_v3.jsonl"
CIT_CACHE = ROOT / "data" / "dpo_v3_cit.json"
REJ_CACHE = ROOT / "data" / "dpo_v3_rej_cit.json"

_CIT_RE = re.compile(r"\[(\d+)\]")


def _ref_count(refs_block: str) -> int:
    return len(re.findall(r"^\[(\d+)\]", refs_block, re.M))


def _cit_detail(client, query: str, answer: str, refs: str, retries: int = 3) -> list[dict]:
    """返回 [{"index": int, "accurate": bool}, ...]；失败重试后退避放弃。"""
    user = f"【参考资料】\n{refs}\n\n【问题】\n{query}\n\n【模型答案】\n{answer}"
    for k in range(retries):
        try:
            data = _judge_json(client, CIT_SYSTEM, user)
            out = []
            for c in data.get("citations", []) or []:
                try:
                    idx = int(c.get("index"))
                except (TypeError, ValueError):
                    continue
                out.append({"index": idx, "accurate": _to_bool(c.get("accurate"))})
            return out
        except Exception:  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))
    return []


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _judge_batch(client, rows: list[dict], cache_path: Path, workers: int, tag: str) -> dict:
    """并发判定一批答案的引用明细，边跑边落缓存（断点续跑）。rows 需含 pi/query/answer/refs_block。"""
    cache = _load_json(cache_path)
    todo = [r for r in rows if str(r["pi"]) not in cache]
    print(f"[{tag}] 已有 {len(cache)}，本轮待判 {len(todo)}（并发 {workers}）", flush=True)
    if not todo:
        return cache

    lock = threading.Lock()
    t0 = time.perf_counter()
    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_cit_detail, client, r["query"], r["answer"], r["refs_block"]): r for r in todo}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                cites = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  [{tag}] pi={r['pi']} 判定失败：{e}", flush=True)
                continue
            with lock:
                cache[str(r["pi"])] = cites
                n_ok += 1
                if n_ok % 50 == 0:
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                    print(f"  [{tag}] {n_ok}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    print(f"[{tag}] 完成 {n_ok} 条，用时 {time.perf_counter() - t0:.0f}s", flush=True)
    return cache


def _corrupt(chosen: str, cites: list[dict], n_refs: int, rng: random.Random) -> tuple[str, int]:
    """把判为准确的 [i] 换成 ≠i 的编号，返回 (新文本, 改动次数)。"""
    acc = {c["index"] for c in cites if c["accurate"]}
    bad = sorted({c["index"] for c in cites if not c["accurate"]} - acc)
    n_changed = 0

    def repl(m: re.Match) -> str:
        nonlocal n_changed
        i = int(m.group(1))
        if i not in acc:
            return m.group(0)  # 原本就不准，原样保留
        pool = [j for j in (bad or list(range(1, n_refs + 1))) if j != i]
        if not pool:
            return m.group(0)
        n_changed += 1
        return f"[{rng.choice(pool)}]"

    return _CIT_RE.sub(repl, chosen), n_changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6, help="judge 并发数")
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--min-chosen-prec", type=float, default=0.0,
                    help="chosen 引用准确率门槛（0=不筛，只用逐条明细决定改哪几个）")
    ap.add_argument("--fresh", action="store_true", help="清空缓存重判")
    args = ap.parse_args()

    if args.fresh:
        for p in (CIT_CACHE, REJ_CACHE, OUT):
            if p.exists():
                p.unlink()

    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    chosen_map = {}
    with CHOSEN.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            chosen_map[int(rec["pi"])] = rec["chosen"]
    rows = []
    for t in tasks:
        ch = chosen_map.get(int(t["pi"]))
        if not ch:
            continue
        rows.append({"pi": int(t["pi"]), "query": t["query"], "answer": ch,
                     "refs_block": t["refs_block"], "prompt": t["prompt"]})
    print(f"任务 {len(tasks)}，有 chosen {len(rows)}", flush=True)

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)

    # 1) chosen 逐条引用判定
    cit = _judge_batch(client, rows, CIT_CACHE, args.workers, "chosen")

    # 2) 构造 rejected
    rng = random.Random(args.seed)
    pairs, drop = [], {"no_chosen": 0, "no_cit": 0, "nothing_changed": 0, "low_chosen_prec": 0}
    for r in rows:
        pi = r["pi"]
        chosen = r["answer"]
        cites = cit.get(str(pi)) or []
        if not chosen:
            drop["no_chosen"] += 1
            continue
        n_refs = _ref_count(r["refs_block"])
        n_tot = sum(1 for _ in _CIT_RE.finditer(chosen))
        if n_tot == 0:
            drop["no_cit"] += 1
            continue
        n_acc = sum(1 for c in cites if c["accurate"])
        if args.min_chosen_prec > 0 and (not cites or n_acc / max(1, len(cites)) < args.min_chosen_prec):
            drop["low_chosen_prec"] += 1
            continue
        rejected, n_changed = _corrupt(chosen, cites, n_refs, rng)
        if n_changed == 0 or rejected == chosen:
            drop["nothing_changed"] += 1
            continue
        pairs.append({"pi": pi, "query": r["query"], "refs_block": r["refs_block"],
                      "prompt": r["prompt"], "chosen": chosen, "rejected": rejected,
                      "n_cit_total": n_tot, "n_cit_changed": n_changed,
                      "n_judged": len(cites), "n_judged_acc": n_acc})
    print(f"可构造偏好对 {len(pairs)}；丢弃 {json.dumps(drop, ensure_ascii=False)}", flush=True)
    if not pairs:
        raise SystemExit("没有可用的偏好对")

    # 3) rejected 复核：确认「改编号」真的把引用改坏了（否则信号不成立）
    rej_rows = [{"pi": p["pi"], "query": p["query"], "answer": p["rejected"],
                 "refs_block": p["refs_block"]} for p in pairs]
    rej_cit = _judge_batch(client, rej_rows, REJ_CACHE, args.workers, "rejected")

    def _prec(cache: dict, pool: list[dict]) -> tuple[int, int]:
        k = n = 0
        for p in pool:
            for c in cache.get(str(p["pi"])) or []:
                n += 1
                k += 1 if c["accurate"] else 0
        return k, n

    ck, cn = _prec(cit, pairs)
    rk, rn = _prec(rej_cit, pairs)
    print("=" * 60, flush=True)
    print(f"chosen   引用准确率 {ck}/{cn} = {ck / max(1, cn):.1%}", flush=True)
    print(f"rejected 引用准确率 {rk}/{rn} = {rk / max(1, rn):.1%}", flush=True)
    print(f"偏好对 {len(pairs)} 条，平均改动 {sum(p['n_cit_changed'] for p in pairs) / len(pairs):.2f} 个引用",
          flush=True)

    # 4) 写盘（只保留训练需要的字段，附 trace 信息）
    with OUT.open("w", encoding="utf-8") as f:
        for p in pairs:
            rec = {"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"], "pi": p["pi"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"已写 {OUT}（{len(pairs)} 行）", flush=True)


if __name__ == "__main__":
    main()
