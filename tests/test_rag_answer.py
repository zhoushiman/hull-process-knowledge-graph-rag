from __future__ import annotations

import unittest

from hullkg.llm import LLMConfig, LLMResult
from hullkg.rag_answer import RAGAnswerer, extract_citation_indices


class FakeRetriever:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def ask(self, question, **kwargs):
        self.calls.append((question, kwargs))
        return self.result


class FakeClient:
    def __init__(self, text):
        self.text = text
        self.calls = []
        self.config = LLMConfig(api_key="test-key", model="fake-openpangu")

    def chat(self, messages, *, max_tokens=2048, temperature=0.0):
        self.calls.append((messages, max_tokens, temperature))
        return LLMResult(
            text=self.text,
            model="fake-openpangu",
            usage={"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            latency_ms=7,
            finish_reason="stop",
        )


def evidence():
    return {
        "question": "激光经纬仪有什么用途？",
        "entities": [],
        "triples": [
            {
                "triple_id": "T0019",
                "head": "船台中心线",
                "relation": "uses",
                "tail": "激光经纬仪",
                "confidence": 0.9,
                "retrieval_rank": 1,
                "retrieval_score": 0.78,
            },
            {
                "triple_id": "T0020",
                "head": "肋骨检验线",
                "relation": "uses",
                "tail": "激光经纬仪",
                "confidence": 0.9,
                "retrieval_rank": 2,
                "retrieval_score": 0.75,
            },
        ],
        "retrieval": {
            "mode": "vector",
            "model": "fake-bge",
            "top1_score": 0.78,
            "threshold": 0.67,
            "abstained": False,
        },
    }


class RAGAnswererTests(unittest.TestCase):
    def test_below_threshold_does_not_call_llm(self):
        retriever = FakeRetriever(
            {
                "question": "火星土壤怎么种？",
                "entities": [],
                "triples": [],
                "retrieval": {"abstained": True, "reason": "below_threshold"},
            }
        )
        client = FakeClient("不应被调用")
        result = RAGAnswerer(retriever, client).answer("火星土壤怎么种？")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["generation"]["status"], "abstained")
        self.assertEqual(result["generation"]["reason"], "below_threshold")
        self.assertEqual(client.calls, [])

    def test_accepted_evidence_produces_answer_and_valid_citations(self):
        retriever = FakeRetriever(evidence())
        client = FakeClient("船台中心线和肋骨检验线使用激光经纬仪 [1][2]。")
        result = RAGAnswerer(retriever, client).answer("激光经纬仪有什么用途？")
        self.assertIn("激光经纬仪", result["answer"])
        self.assertEqual(result["generation"]["status"], "answered")
        self.assertEqual(result["generation"]["citation_indices"], [1, 2])
        self.assertEqual(result["generation"]["invalid_citations"], [])
        self.assertEqual(result["generation"]["cited_triple_ids"], ["T0019", "T0020"])
        self.assertEqual(result["generation"]["usage"]["total_tokens"], 62)
        self.assertEqual(len(client.calls), 1)
        messages, max_tokens, temperature = client.calls[0]
        self.assertEqual(max_tokens, 512)
        self.assertEqual(temperature, 0.0)
        self.assertIn("船台中心线", messages[1]["content"])
        self.assertIn("只依据给定三元组", messages[0]["content"])

    def test_invalid_citations_are_reported_without_blocking_answer(self):
        result = RAGAnswerer(FakeRetriever(evidence()), FakeClient("回答 [3]")).answer(
            "激光经纬仪有什么用途？"
        )
        self.assertEqual(result["answer"], "回答 [3]")
        self.assertEqual(result["generation"]["citation_indices"], [3])
        self.assertEqual(result["generation"]["invalid_citations"], [3])
        self.assertEqual(result["generation"]["cited_triple_ids"], [])

    def test_missing_citations_are_visible(self):
        result = RAGAnswerer(FakeRetriever(evidence()), FakeClient("直接回答，没有编号")).answer(
            "激光经纬仪有什么用途？"
        )
        self.assertFalse(result["generation"]["citations_present"])
        self.assertEqual(result["generation"]["citation_indices"], [])

    def test_model_refusal_is_marked_separately(self):
        result = RAGAnswerer(
            FakeRetriever(evidence()),
            FakeClient("结论：无法根据现有知识回答。\n\n引用三元组：无"),
        ).answer("激光经纬仪有什么用途？")
        self.assertEqual(result["generation"]["status"], "refused")
        self.assertIn("无法根据现有知识回答", result["answer"])

    def test_citation_parser_keeps_first_occurrence_order(self):
        self.assertEqual(extract_citation_indices("见[2]和【1】，再[2]。"), [2, 1])
        self.assertEqual(extract_citation_indices("没有引用"), [])


if __name__ == "__main__":
    unittest.main()
