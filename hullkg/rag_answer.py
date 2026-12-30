"""End-to-end answer generation on top of the reviewed BGE-retrieval KB.

The retrieval layer decides whether evidence is sufficient. Only accepted
evidence is sent to the MaaS model; if the vector score is below the threshold,
the model is not called at all.
"""
from __future__ import annotations

import re
from typing import Any

from .llm import MaaSChatClient
from .prompting import build_rag_prompt
from .vector_retrieval import DEFAULT_TOP_K, VectorRetriever

DEFAULT_ANSWER_MAX_TOKENS = 512
_CITATION_RE = re.compile(r"[\[【]\s*(\d+)\s*[\]】]")
_REFUSAL_MARKERS = (
    "无法根据现有知识回答",
    "无法根据当前知识回答",
    "无法根据提供的",
    "无法回答该问题",
)


def extract_citation_indices(answer: str) -> list[int]:
    """Return unique cited evidence indices in order of first appearance."""
    seen: set[int] = set()
    indices: list[int] = []
    for match in _CITATION_RE.finditer(answer or ""):
        index = int(match.group(1))
        if index not in seen:
            seen.add(index)
            indices.append(index)
    return indices


def is_refusal_answer(answer: str) -> bool:
    """Detect a conservative refusal in the opening of the generated answer."""
    opening = (answer or "").strip()[:160]
    return "信息不足" in opening or any(marker in opening for marker in _REFUSAL_MARKERS)


class RAGAnswerer:
    """BGE retrieval + threshold abstention + grounded openPangu answer."""

    def __init__(
        self,
        retriever: VectorRetriever,
        client: MaaSChatClient,
        *,
        max_tokens: int = DEFAULT_ANSWER_MAX_TOKENS,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")
        self.retriever = retriever
        self.client = client
        self.max_tokens = int(max_tokens)

    def answer(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Return retrieval evidence plus a grounded answer or an abstention."""
        kwargs: dict[str, Any] = {"top_k": top_k}
        if min_score is not None:
            kwargs["min_score"] = min_score
        retrieval = self.retriever.ask(question, **kwargs)
        meta = retrieval.get("retrieval") or {}
        evidence = retrieval.get("triples", [])
        if meta.get("abstained", False) or not evidence:
            reason = meta.get("reason") or "no_evidence"
            return {
                **retrieval,
                "answer": None,
                "generation": {
                    "status": "abstained",
                    "reason": reason,
                    "model": None,
                    "latency_ms": 0,
                    "usage": {},
                    "finish_reason": None,
                    "citation_indices": [],
                    "invalid_citations": [],
                    "citations_present": False,
                    "cited_triple_ids": [],
                },
            }

        result = self.client.chat(
            build_rag_prompt(question, evidence),
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        answer = result.text.strip()
        citations = extract_citation_indices(answer)
        refused = is_refusal_answer(answer)
        invalid = [index for index in citations if index < 1 or index > len(evidence)]
        cited_ids = [
            evidence[index - 1].get("triple_id")
            for index in citations
            if 1 <= index <= len(evidence)
        ]
        generation = {
            "status": "refused" if refused else ("answered" if answer else "empty_answer"),
            "model": result.model,
            "latency_ms": result.latency_ms,
            "usage": result.usage,
            "finish_reason": result.finish_reason,
            "citation_indices": citations,
            "invalid_citations": invalid,
            "citations_present": bool(citations),
            "cited_triple_ids": cited_ids,
        }
        return {
            **retrieval,
            "answer": answer or None,
            "generation": generation,
        }
