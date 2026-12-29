"""无大模型的实体检索：还原原始关键词召回思路，并提供零依赖回退。

线上原实验用 jieba 对实体与问题分词后按词集重叠打分。为方便公开环境复现，
若 jieba 不可用，这里改用中文二元字符片段；不会改变图谱或制造答案。
本模块只返回图谱中的证据三元组，不生成自然语言结论。
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .data import load_triples

_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:\-_/\\（）()\[\]【】\"'“”‘’]+")
try:  # optional, used by the original retrieval experiment
    import jieba  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    jieba = None


def _normalize(text: str) -> str:
    return _PUNCT_RE.sub("", str(text)).lower()


def _fallback_units(text: str) -> set[str]:
    """Character unigrams + bigrams for Chinese; lowercase tokens for ASCII."""
    text = _normalize(text)
    units: set[str] = set()
    for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if token.isascii():
            units.add(token)
            continue
        units.update(token)
        units.update(token[i : i + 2] for i in range(len(token) - 1))
    return units


def tokenize(text: str) -> set[str]:
    """Use jieba when installed, otherwise a deterministic character fallback."""
    raw = str(text).strip()
    if jieba is not None:
        try:
            return {w.strip().lower() for w in jieba.lcut(raw) if w.strip()} | {raw.lower()}
        except Exception:
            pass
    return _fallback_units(raw) | {_normalize(raw)}


@dataclass
class Retriever:
    triples: list[dict[str, Any]]

    def __post_init__(self) -> None:
        self.entities: list[str] = sorted(
            {t["head"] for t in self.triples} | {t["tail"] for t in self.triples}
        )
        self._entity_units = {e: tokenize(e) for e in self.entities}

    def retrieve_entities(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Rank entity candidates by token overlap and a small length prior."""
        q = _normalize(question)
        q_units = tokenize(question)
        ranked: list[dict[str, Any]] = []
        for ent in self.entities:
            en = _normalize(ent)
            exact = bool(en) and en in q
            overlap = len(q_units & self._entity_units[ent])
            if not exact and overlap == 0:
                continue
            # Keep the same shape as the original experiment but give full
            # name hits a larger prior so they are not lost in token noise.
            score = (1.0 if exact else 0.0) + overlap / (len(self._entity_units[ent]) + 1)
            score += 0.01 * len(en)
            ranked.append(
                {"name": ent, "score": round(float(score), 6), "exact": exact, "overlap": overlap}
            )
        ranked.sort(key=lambda x: (-x["score"], -len(x["name"]), x["name"]))
        return ranked[:top_k]

    def related_triples(
        self, entity_names: Iterable[str], max_triples: int = 10
    ) -> list[dict[str, Any]]:
        """Return incident triples, highest confidence first, stable in tie case."""
        wanted = set(entity_names)
        rows: list[tuple[float, int, dict[str, Any]]] = []
        seen: set[tuple[str, str, str]] = set()
        for idx, t in enumerate(self.triples):
            key = (t["head"], t["relation"], t["tail"])
            if key in seen:
                continue
            if t["head"] in wanted or t["tail"] in wanted:
                seen.add(key)
                rows.append((float(t.get("confidence", 0.0)), -idx, t))
        rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
        return [r[2] for r in rows[:max_triples]]

    def ask(self, question: str, top_k: int = 5, max_triples: int = 10) -> dict[str, Any]:
        """Return entity candidates + evidence triples. No language generation."""
        question = question.strip()
        if not question:
            return {"question": question, "entities": [], "triples": []}
        entities = self.retrieve_entities(question, top_k=top_k)
        triples = self.related_triples([e["name"] for e in entities], max_triples=max_triples)
        return {"question": question, "entities": entities, "triples": triples}


def retrieve(question: str, triples: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Convenience entry point used by the demo and CLI."""
    return Retriever(load_triples() if triples is None else triples).ask(question, **kwargs)
