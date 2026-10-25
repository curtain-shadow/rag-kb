# -*- coding: utf-8 -*-
"""把 data/manual_review.json 渲染成一份人读友好、可逐条填写的 Markdown 标注表。

盲评：不展示 judge 分数，只给 query / 参考答案 / 模型答案 / 引用来源，
由你逐条填三个指标（对应 eval_rag.py 的自实现裁判口径）：
- faith:      ok（答案有依据、无编造） / hallucination（有编造或无依据）
- relevance:  1~5 整数（5=完全命中要点，1=答非所问）
- citation:   accurate（引用都准确） / inaccurate（有引用不准） / none（答案无引用）

填好后：把本文件发回（或直接说「标注好了」），我用 scripts/sample_for_manual_review.py --score 读回 JSON 算一致率。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "manual_review.json"
DST = ROOT / "data" / "manual_review_标注表.md"

CONVENTIONS = {
    "faith": "ok / hallucination",
    "relevance": "1~5 整数",
    "citation": "accurate / inaccurate / none",
}

items = json.loads(SRC.read_text(encoding="utf-8"))

lines: list[str] = []
lines.append("# 盲评标注表（40 条，请逐条打分）\n")
lines.append("> 说明：这是「人工 vs DeepSeek-judge」的抽检表，**看不到 judge 分数**，请独立判断。")
lines.append("> 每条给三个指标，口径如下，照着填即可：\n")
lines.append("| 指标 | 怎么填 | 判断依据 |")
lines.append("|---|---|---|")
lines.append("| **忠实度 faith** | `ok` 或 `hallucination` | 答案的每句话是否都能在【引用来源】找到依据，不编造 |")
lines.append("| **相关性 relevance** | `1`~`5` 整数 | 对照【参考答案】，是否直接、完整回答了问题（5=完全命中，1=答非所问） |")
lines.append("| **引用准确率 citation** | `accurate` / `inaccurate` / `none` | 答案里每个 `[i]` 是否准确指向支撑该句的【引用来源】第 i 条；无引用填 `none` |")
lines.append("")
lines.append("> 每条的【打分】块末尾三行就是空位，把 `____` 替换成你的答案即可（保留格式）。\n")
lines.append("---\n")

for idx, it in enumerate(items, 1):
    lines.append(f"## {idx}. {it['id']}\n")
    lines.append(f"**问题**：{it['query']}\n")
    lines.append(f"**参考答案**：{it['reference_answer']}\n")
    lines.append(f"**模型答案**（含 `[i]` 引用）：\n")
    lines.append(f"> {it['answer']}\n")
    lines.append(f"**引用来源**：\n")
    lines.append("```")
    lines.append(it["sources"])
    lines.append("```\n")
    lines.append("**打分**：")
    lines.append(f"- faith: ____   （{CONVENTIONS['faith']}）")
    lines.append(f"- relevance: ____   （{CONVENTIONS['relevance']}）")
    lines.append(f"- citation: ____   （{CONVENTIONS['citation']}）")
    lines.append("")

DST.write_text("\n".join(lines), encoding="utf-8")
print(f"已生成 {len(items)} 条盲评标注表 -> {DST}")
