"""可选的大模型抽取流水线的纯 Python 部分。

不导入 torch；模型加载与生成由调用方注入 callable，便于单测和移植。
原始实验使用 openPangu-Embedded-7B-V1.1 × 昇腾 NPU；公开仓库不包含模型。
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

# 13 类本体来自原始抽取设计。
ENTITY_TYPES = [
    "Segment", "ReferenceLine", "SupportDevice", "HoistingTool", "MeasuringTool",
    "AdjustingDevice", "Positioning", "Marking", "WeldingProcess", "AssemblyMethod",
    "Tolerance", "Dimension", "AlignmentStandard",
]

# 提示词中设计的 10 类关系（原始实验记录）。
PROMPT_RELATIONS = [
    "aligns_with", "rests_on", "hoisted_by", "adjusted_by", "marked_with",
    "welded_to", "positioned_before", "assembled_after", "requires_tolerance", "measured_by",
]

# 实际落盘的 76 条结果里出现的 6 类关系。其中部分未包含在原提示词的 10 类里，
# 这是原始记录的已知 schema drift，公开数据原样保留，不能假装白名单校验已生效。
OBSERVED_RELATIONS = ["composes", "uses", "requires", "connects_to", "located_at", "performs"]

Generate = Callable[[list[dict[str, str]], int, float], str]


def extraction_prompt(text: str) -> list[dict[str, str]]:
    prompt = f"""你是船舶总装配工艺专家。从以下文本中抽取知识三元组。
预定义实体类型（13类）：{json.dumps(ENTITY_TYPES, ensure_ascii=False)}
预定义候选关系（10类）：{json.dumps(PROMPT_RELATIONS, ensure_ascii=False)}
要求：
1. 只保留船台合拢、分段吊装、定位、焊接、测量、支承相关的明确事实。
2. 每条关系一组头实体、关系、尾实体与置信度；不要自行创造文本未陈述的关系。
3. 实体尽量用原文原词，不针对模糊信息猜测。
4. 只输出 JSON 数组，元素格式：{{"head":"...","relation":"...","tail":"...","confidence":0.9}}。
文本：
{text}
JSON："""
    return [{"role": "system", "content": "请逐步分析，但最终只输出合法 JSON 数组。"}, {"role": "user", "content": prompt}]


def parse_json_array(response: str) -> list[dict[str, Any]]:
    """Extract the first JSON array, tolerating markdown fences and extra prose."""
    if not isinstance(response, str):
        return []
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", response, flags=re.S | re.I)
    source = fenced.group(1) if fenced else response
    start = source.find("[")
    if start < 0:
        return []
    try:
        parser = json.JSONDecoder()
        rows, _ = parser.raw_decode(source[start:])
    except (ValueError, TypeError):
        return []
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict)]


def validate_triple(t: dict[str, Any], allowed_relations: set[str] | None = None) -> tuple[bool, str]:
    head, rel, tail = t.get("head", ""), t.get("relation", ""), t.get("tail", "")
    allowed = set(OBSERVED_RELATIONS if allowed_relations is None else allowed_relations)
    if not isinstance(head, str) or not isinstance(tail, str) or not head.strip() or not tail.strip():
        return False, "实体为空"
    if len(head) > 50 or len(tail) > 50:
        return False, "实体名过长"
    if not isinstance(rel, str) or rel not in allowed:
        return False, "关系类型不在允许集合"
    if head.strip() == tail.strip():
        return False, "自反关系"
    try:
        confidence = float(t.get("confidence", 0))
        if not math.isfinite(confidence) or confidence < 0.5 or confidence > 1.0:
            return False, "置信度不在允许范围"
    except (TypeError, ValueError):
        return False, "置信度非法"
    return True, "有效"


def normalize_entity_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"（.+?）", "", name)
    name = re.sub(r"[的，。！？]", "", name)
    return name


def normalize_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill missing confidence; retain raw names so validation does not hide noise."""
    out: list[dict[str, Any]] = []
    for row in rows:
        t = dict(row)
        t.setdefault("confidence", 0.8)
        out.append(t)
    return out


def validate_batch(rows: list[dict[str, Any]], allowed_relations: set[str] | None = None) -> list[dict[str, Any]]:
    return [t for t in rows if validate_triple(t, allowed_relations)[0]]


def merge_across_chunks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entity_map: dict[str, str] = {}
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for t in rows:
        hn, tn = normalize_entity_name(t["head"]), normalize_entity_name(t["tail"])
        entity_map.setdefault(hn, t["head"])
        entity_map.setdefault(tn, t["tail"])
        key = (hn, t["relation"], tn)
        if key not in merged:
            merged[key] = {"head": entity_map[hn], "relation": t["relation"], "tail": entity_map[tn], "confidence": t.get("confidence", 0.8)}
        else:
            merged[key]["confidence"] = max(float(merged[key]["confidence"]), float(t.get("confidence", 0)))
    return list(merged.values())


def extract_with_thought(text: str, generate: Generate, max_new_tokens: int = 2048, temperature: float = 0.2) -> list[dict[str, Any]]:
    response = generate(extraction_prompt(text), max_new_tokens, temperature)
    return normalize_candidates(parse_json_array(response))
