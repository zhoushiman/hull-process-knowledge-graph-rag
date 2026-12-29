"""读取并统计原始三元组；不做隐式数据修正。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "kg_triples_multi_agent.json"
REVIEWED_DATA = ROOT / "data" / "kg_triples_reviewed.json"

RELATION_LABELS = {
    "composes": "组成 / 包含",
    "uses": "使用 / 借助",
    "requires": "要求 / 需要",
    "connects_to": "连接 / 关联",
    "located_at": "位于",
    "performs": "执行 / 实现",
}


def load_runtime_triples() -> list[dict[str, Any]]:
    """Runtime uses curated data when present; raw extraction stays the baseline."""
    return load_triples(REVIEWED_DATA if REVIEWED_DATA.exists() else DEFAULT_DATA)


def load_triples(path: str | Path = DEFAULT_DATA) -> list[dict[str, Any]]:
    """Load the extracted triples without rewriting names or relations."""
    with Path(path).open("r", encoding="utf-8") as fh:
        rows = json.load(fh)
    if not isinstance(rows, list):
        raise ValueError("三元组文件顶层必须是 JSON 数组")
    return rows


def graph_stats(triples: list[dict[str, Any]]) -> dict[str, Any]:
    """Return counts computed from the actual saved artifact."""
    entities = sorted({t["head"] for t in triples} | {t["tail"] for t in triples})
    relations = Counter(t["relation"] for t in triples)
    confidences = [float(t["confidence"]) for t in triples if "confidence" in t]
    return {
        "triples": len(triples),
        "entities": len(entities),
        "relations": len(relations),
        "relation_counts": dict(sorted(relations.items())),
        "unique_entities": entities,
        "confidence_min": min(confidences) if confidences else None,
        "confidence_max": max(confidences) if confidences else None,
    }


def entity_degree(triples: list[dict[str, Any]]) -> Counter:
    degree: Counter = Counter()
    for t in triples:
        degree[t["head"]] += 1
        degree[t["tail"]] += 1
    return degree

