# -*- coding: utf-8 -*-
"""确定性引用校验（E2 / P17）：编号越界硬判错、实体/数字命中判对，灰区交 LLM。

单一事实源，供 eval_rag.py 复用。原则（P17 教训）：可被规则判定的检查不交给 LLM，
裁判只处理真正需要语义判断的灰区。

两件事：
1. strip_citations(text)：剥掉 [1] / [1,2] / [1，2] 引用标记，供相关性裁判用（消除锚定）。
2. rule_check_citations(answer, sources)：对答案里每个 [i] 给确定性判定：
   - out_of_bounds：编号 i 不在 [1, len(sources)]，肯定错；
   - match：引用所在句的数字 / Latin 词 / ≥4 字公共子串（繁简折叠后）出现在第 i 条资料里，
     判对——用于纠正 LLM 的繁简字误判（q110 那类「有实体却判错」）；
   - gray：无硬证据，交 LLM。

判定只在高置信信号上覆盖 LLM，宁「灰区」不误判（P17 教训的反面：规则覆盖也不能引入假阳性）。

已知局限（诚实标注，不掩盖）：
- 繁简折叠用的是内置高频字表，不是 opencc/zhconv 的完整映射，只覆盖常见字。
- 译名差异（惠灵顿 vs 威靈頓，繁简 + 音译两重差异）无法靠字面匹配解决，仍属灰区。
- 2 字中文实体（人名/地名）因噪声大不用于判对，落在灰区由 LLM 决定。
"""
from __future__ import annotations

import re

# [i] 引用标记（单条）
_CIT_RE = re.compile(r"\[(\d+)\]")
# 剥掉所有引用标记：支持 [1]、[1,2]、[1，2]、[1、2] 以及带空格的变体
_CIT_MARK_RE = re.compile(r"\[\s*\d+(?:\s*[,，、]\s*\d+)*\s*\]")
# 句子切分（中文句读 + 换行）；不按逗号切，引用常跟在句尾
_SENT_SPLIT = re.compile(r"[。！？!?；;\n]")
# 数字：阿拉伯（≥2 位，单数字太噪）+ 中文数字（≥2 字，单「一/六/九」满篇都是）
_NUM_RE = re.compile(r"\d{2,}|[零〇一二三四五六七八九十百千万亿兩两萬]{2,}")
# Latin 词（≥3 字）
_LATIN_RE = re.compile(r"[A-Za-z]{3,}")
# 公共子串判定用 k-gram 长度（覆盖中文实体与多字数字/Latin）
_K = 4
# 标点/空白清理：n-gram 匹配前把「、墨西哥」这类带标点的片段清洗掉，避免跨标点假命中
_CLEAN_RE = re.compile(r"[^0-9A-Za-z一-鿿]")

# 常见繁→简折叠表（部分覆盖；完整转换应改用 opencc/zhconv）
_TS2S = {
    "說": "说", "時": "时", "這": "这", "個": "个", "來": "来", "學": "学", "國": "国",
    "們": "们", "為": "为", "發": "发", "見": "见", "現": "现", "會": "会", "後": "后",
    "對": "对", "於": "于", "與": "与", "開": "开", "關": "关", "裡": "里", "裏": "里",
    "無": "无", "經": "经", "問": "问", "題": "题", "論": "论", "語": "语", "數": "数",
    "據": "据", "從": "从", "當": "当", "還": "还", "讓": "让", "體": "体", "點": "点",
    "頭": "头", "馬": "马", "車": "车", "東": "东", "門": "门", "電": "电", "腦": "脑",
    "機": "机", "動": "动", "應": "应", "該": "该", "變": "变", "過": "过", "進": "进",
    "產": "产", "業": "业", "書": "书", "寫": "写", "讀": "读", "話": "话", "視": "视",
    "聞": "闻", "靈": "灵", "頓": "顿", "屬": "属", "層": "层", "廣": "广", "廠": "厂",
    "傳": "传", "轉": "转", "際": "际", "邊": "边", "遠": "远", "連": "连", "運": "运",
    "實": "实", "覺": "觉", "確": "确", "認": "认", "識": "识", "詞": "词", "譯": "译",
    "質": "质", "資": "资", "標": "标", "準": "准", "記": "记", "錄": "录", "稱": "称",
    "種": "种", "類": "类", "統": "统", "計": "计", "處": "处", "結": "结", "構": "构",
    "總": "总", "較": "较", "樣": "样", "條": "条", "價": "价", "單": "单", "導": "导",
    "員": "员", "團": "团", "隊": "队", "軍": "军", "戰": "战", "爭": "争", "張": "张",
    "楊": "杨", "陳": "陈", "劉": "刘", "黃": "黄", "趙": "赵", "錢": "钱", "孫": "孙",
    "歷": "历", "紀": "纪", "簡": "简", "鳥": "鸟", "龍": "龙", "風": "风", "飛": "飞",
    "雲": "云", "魚": "鱼", "藥": "药", "醫": "医", "兒": "儿", "區": "区", "號": "号",
    "圖": "图", "網": "网", "線": "线", "約": "约", "給": "给", "別": "别", "爾": "尔",
    "億": "亿", "萬": "万", "兩": "两", "臺": "台", "灣": "湾", "衛": "卫", "護": "护",
    "專": "专", "廠": "厂", "廣": "广", "據": "据", "數": "数", "論": "论",
}


def _fold(text: str) -> str:
    """繁→简折叠（内置字表；两侧都折到简体再比）。"""
    return "".join(_TS2S.get(ch, ch) for ch in text)


def strip_citations(text: str) -> str:
    """剥掉引用标记，供相关性裁判用（E2 问题②：消除引用锚定）。"""
    return _CIT_MARK_RE.sub("", text)


def _sentence_of(answer: str, idx: int) -> str:
    """返回包含 [idx] 的句子片段（不含分隔符）；找不到则退回整段。"""
    parts = [p for p in _SENT_SPLIT.split(answer) if f"[{idx}]" in p]
    return parts[0] if parts else answer


def _grams(text: str, k: int = _K) -> set[str]:
    """text 的所有 k-gram（用于「≥k 字公共子串」判定）。"""
    if len(text) < k:
        return set()
    return {text[j:j + k] for j in range(len(text) - k + 1)}


def _overlap(sent: str, target: str, target_grams: set[str]) -> bool:
    """sent 是否与 target 有「命中即有信号」的 token 重合（sent/target 已清洗+折叠）。"""
    for num in _NUM_RE.findall(sent):
        if num in target:
            return True
    tlow = target.lower()
    for w in _LATIN_RE.findall(sent):
        if w.lower() in tlow:
            return True
    if len(sent) >= _K:
        return any(sent[j:j + _K] in target_grams for j in range(len(sent) - _K + 1))
    return False


def rule_check_citations(answer: str, sources: list[str]) -> dict[int, str]:
    """对答案里每个 [i] 返回确定性判定。键为 int 编号，值为 out_of_bounds/match/gray。

    match 只表示「引用所在句的实体/数字确实出现在第 i 条资料里」——**必要非充分**，
    张冠李戴（实体在、结论错）仍需 LLM 判定，故 match 不得用于覆盖裁判的 inaccurate。
    """
    n = len(sources)
    folded_sources = [_fold(s) for s in sources]
    clean_sources = [_CLEAN_RE.sub("", fs) for fs in folded_sources]
    gram_sets = [_grams(cs) for cs in clean_sources]

    verdicts: dict[int, str] = {}
    for m in _CIT_RE.finditer(answer):
        i = int(m.group(1))
        if i < 1 or i > n:
            verdicts[i] = "out_of_bounds"
            continue
        sent = _CLEAN_RE.sub("", _fold(_sentence_of(answer, i)))
        if _overlap(sent, clean_sources[i - 1], gram_sets[i - 1]):
            verdicts[i] = "match"
        else:
            verdicts[i] = "gray"
    return verdicts
