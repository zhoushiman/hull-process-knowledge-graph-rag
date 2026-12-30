"""End-to-end evaluation: BGE retrieval -> threshold -> openPangu answer.

Only questions whose Top-1 score reaches the retrieval threshold call the
LLM. The script records answer/citation/refusal outcomes and token usage.

Run:
    python scripts/evaluate_rag_answer.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hullkg.llm import LLMConfig, MaaSChatClient  # noqa: E402
from hullkg.rag_answer import DEFAULT_ANSWER_MAX_TOKENS, RAGAnswerer  # noqa: E402
from hullkg.vector_retrieval import DEFAULT_MIN_SCORE, VectorRetriever  # noqa: E402

EVAL_FILE = ROOT / "data" / "retrieval_eval.json"
OUTPUT_FILE = ROOT / "data" / "rag_answer_eval_results.json"


def answerable_with_evidence(result: dict) -> bool:
    return (result.get("retrieval") or {}).get("abstained") is False


def main() -> int:
    parser = argparse.ArgumentParser(description="端到端BGE检索+openPangu回答评测")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_ANSWER_MAX_TOKENS)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--output", default=str(OUTPUT_FILE))
    args = parser.parse_args()

    config = LLMConfig.from_env(require_key=True)
    client = MaaSChatClient(config)
    retriever = VectorRetriever.from_local_assets(threshold=args.min_score)
    answerer = RAGAnswerer(retriever, client, max_tokens=args.max_tokens)
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

    records: list[dict] = []
    for case in cases:
        result = answerer.answer(case["question"], top_k=5)
        generation = result.get("generation") or {}
        evidence = result.get("triples", [])
        expected = list(case.get("expected_ids", []))
        retrieved_ids = [t.get("triple_id") for t in evidence]
        cited_ids = list(generation.get("cited_triple_ids", []))
        citations_present = bool(generation.get("citations_present"))
        invalid = list(generation.get("invalid_citations", []))
        citations_valid = citations_present and not invalid
        answer_generated = generation.get("status") == "answered" and bool(result.get("answer"))
        refused = generation.get("status") == "refused"
        llm_called = generation.get("status") in {"answered", "refused", "empty_answer"}
        record = {
            "id": case["id"],
            "type": case["type"],
            "question": case["question"],
            "expected_ids": expected,
            "retrieved_ids": retrieved_ids,
            "retrieval_pass": answerable_with_evidence(result),
            "top1_vector_score": (result.get("retrieval") or {}).get("top1_score"),
            "abstained": (result.get("retrieval") or {}).get("abstained", True),
            "answer_generated": answer_generated,
            "model_refused": refused,
            "llm_called": llm_called,
            "citation_format_valid": citations_valid,
            "citation_indices": list(generation.get("citation_indices", [])),
            "invalid_citations": invalid,
            "citations_present": citations_present,
            "cited_triple_ids": cited_ids,
            "cited_expected_ids": [triple_id for triple_id in cited_ids if triple_id in expected]
            if expected
            else [],
            "answer": result.get("answer"),
            "generation": generation,
        }
        records.append(record)
        print(
            f"{case['id']} {case['type']:12} "
            f"retrieval={record['retrieval_pass']} "
            f"answer={record['answer_generated']} "
            f"citations={citations_valid}",
            flush=True,
        )

    answerable = [r for r in records if r["type"] != "unanswerable"]
    unanswerable = [r for r in records if r["type"] == "unanswerable"]
    generated = [r for r in answerable if r["answer_generated"]]
    refused = [r for r in answerable if r["model_refused"]]
    used = [r for r in records if r["llm_called"]]
    summary = {
        "model": config.model,
        "threshold": args.min_score,
        "max_answer_tokens": args.max_tokens,
        "total_questions": len(records),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "retrieval_pass": sum(r["retrieval_pass"] for r in answerable),
        "answers_generated": len(generated),
        "model_refusals": len(refused),
        "empty_answers": sum(
            1 for r in answerable if r["llm_called"] and not r["answer_generated"] and not r["model_refused"]
        ),
        "answerable_coverage": round(len(generated) / len(answerable), 4) if answerable else 0.0,
        "citation_format_valid": sum(r["citation_format_valid"] for r in generated),
        "citation_format_valid_rate": round(
            sum(r["citation_format_valid"] for r in generated) / len(generated), 4
        )
        if generated
        else 0.0,
        "all_citations_expected": sum(
            bool(r["cited_triple_ids"])
            and all(triple_id in r["expected_ids"] for triple_id in r["cited_triple_ids"])
            for r in generated
        ),
        "citation_precision": round(
            sum(len(r["cited_expected_ids"]) for r in generated)
            / sum(len(r["cited_triple_ids"]) for r in generated),
            4,
        )
        if sum(len(r["cited_triple_ids"]) for r in generated)
        else 0.0,
        "cited_expected_hits": sum(bool(r["cited_expected_ids"]) for r in generated),
        "unanswerable_abstained": sum(r["abstained"] for r in unanswerable),
        "unanswerable_false_trigger": sum(r["llm_called"] for r in unanswerable),
        "llm_calls": sum(r["llm_called"] for r in records),
        "prompt_tokens": sum(r["generation"].get("usage", {}).get("prompt_tokens", 0) for r in used),
        "completion_tokens": sum(
            r["generation"].get("usage", {}).get("completion_tokens", 0) for r in used
        ),
        "total_tokens": sum(r["generation"].get("usage", {}).get("total_tokens", 0) for r in used),
        "generation_latency_ms_total": sum(r["generation"].get("latency_ms", 0) for r in used),
    }
    payload = {"summary": summary, "results": records}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\nSUMMARY")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
