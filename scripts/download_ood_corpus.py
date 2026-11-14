# -*- coding: utf-8 -*-
"""下载「域外」语料（非维基）用于泛化评测 P0。

语料来源：HuggingFace `Tongjilibo/THUCNews`（清华 THUCNews 新闻语料中文正文，非百科体）。
（备选 `DavideTHU/chinese_news_dataset` 只有 100 条，量不够建索引，已弃用。）
与维基语料的差异：主题偏新闻时事/体育/科技，行文是叙事体而非百科条目体，
用来回答「模型离开维基语料还行不行」。

过滤策略（三件事都要，缺一不可）：
1. 长度窗口：太短给不出可回答的事实，太长会切出大量低相关父块；
2. 敏感词黑名单：新闻里的政治/军事条目会触发 DeepSeek 内容审核（P13），
   既浪费生成额度又会让评测集出现缺口，直接在语料层过滤掉；
3. 文本去重：新闻转载多，重复正文会让检索指标虚高。

跑法：scripts\\run_d.bat scripts\\download_ood_corpus.py [--limit 400]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 必须在 import src.config 之前设置：hf-mirror 对部分数据集返回 308，直连 huggingface.co 可用
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config  # noqa: F401,E402

from datasets import load_dataset  # noqa: E402

OUT_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "docs" / "news_ood_sample.md"

# 只挡「会被 DeepSeek 内容审核拦截」的政治/军事/敏感议题；
# 财经、疫情、娱乐这些不涉及审核红线，不必过滤（早先版本过滤太狠，一半语料被误杀）。
BLOCK_WORDS = (
    "总统", "首相", "政府", "选举", "议会", "政党", "总理", "外长",
    "军队", "军事", "战争", "开战", "导弹", "核武", "制裁", "停火", "军方",
    "特朗普", "拜登", "普京", "泽连斯基", "奥巴马",
    "台湾", "新疆", "西藏", "香港", "南海", "钓鱼岛",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=600, help="目标篇数（默认 600，约合 300+ 父块）")
    ap.add_argument("--min-len", type=int, default=300, help="正文最短字数（默认 300）")
    ap.add_argument("--max-len", type=int, default=2500, help="正文最长字数（默认 2500）")
    ap.add_argument("--scan-cap", type=int, default=300000, help="最多扫描多少条原始记录（兜底）")
    ap.add_argument(
        "--stride",
        type=int,
        default=400,
        help="每隔 N 条取 1 条（默认 400）。THUCNews 按类别成段排列，连续取会把语料锁死在"
        "单一类别（实测开头 699 条全是体育）；跨步抽样才能覆盖体育/科技/娱乐/财经等多个类别。",
    )
    ap.add_argument("--out", type=str, default="", help="输出路径（空=默认 data/docs/news_ood_sample.md）")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT_DEFAULT
    out.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("Tongjilibo/THUCNews", split="train", streaming=True)

    parts: list[str] = []
    seen: set[str] = set()
    n_scan = n_short = n_long = n_block = n_dup = 0

    for ex in ds:
        n_scan += 1
        if n_scan > args.scan_cap:
            break
        if args.stride > 1 and n_scan % args.stride != 0:
            continue
        text = (ex.get("content") or "").strip()
        title = (ex.get("title") or "").strip() or "新闻"
        # 正文里混着全角空格缩进和换行，规整一下再判断长度
        text = " ".join(text.split())
        if len(text) < args.min_len:
            n_short += 1
            continue
        if len(text) > args.max_len:
            n_long += 1
            continue
        if any(w in text or w in title for w in BLOCK_WORDS):
            n_block += 1
            continue
        key = text[:120]
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        parts.append(f"## {title}\n\n{text}")
        if len(parts) >= args.limit:
            break

    out.write_text("\n\n---\n\n".join(parts), encoding="utf-8")
    total_chars = sum(len(p) for p in parts)
    print(
        f"已写入 {out}\n"
        f"  收录 {len(parts)} 篇 / 扫描 {n_scan} 条，总字符 {total_chars}\n"
        f"  过滤：太短 {n_short}、太长 {n_long}、敏感词 {n_block}、重复 {n_dup}",
        flush=True,
    )


if __name__ == "__main__":
    main()
