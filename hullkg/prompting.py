"""Prompt and evidence formatting helpers shared by the optional LLM path."""
from __future__ import annotations

from typing import Any

from .data import RELATION_LABELS

SYSTEM_PROMPT = (
    "你是船舶总装工艺知识助手。只依据给定三元组回答；证据能直接支持问题时，"
    "给出简洁结论并引用证据编号，不要要求问题与证据逐字相同。"
    "只有证据完全无法支持问题时，才回答“无法根据现有知识回答”；信息不足时明确说明。"
)


def context_from_triples(triples: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{i}] {t['head']} -[{t['relation']}]-> {t['tail']}（置信度 {t.get('confidence', 'N/A')}）"
        for i, t in enumerate(triples, 1)
    )


def build_rag_prompt(question: str, triples: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build a grounded prompt; callers still need an LLM to generate text."""
    context = context_from_triples(triples)
    user = (
        "请只根据下面的知识三元组回答问题；不得补充上下文里没有的内容。"
        "先给出结论，再列出引用的三元组编号。"
        "如果证据能够支持问题，即使问法使用了同义说法，或只能回答其中能够确认的部分，"
        "也请如实回答并引用证据；不要为了让答案更完整而补充证据之外的信息。"
        "只有证据与问题无关或完全无法支持时，才直接说明无法根据现有知识回答。\n\n"
        f"知识三元组：\n{context}\n\n问题：{question}\n\n答案："
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def readable_triple(t: dict[str, Any]) -> str:
    rel = t.get("relation", "")
    return f"{t['head']} → [{RELATION_LABELS.get(rel, rel)} / {rel}] → {t['tail']}"
