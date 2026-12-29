from __future__ import annotations

import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
except ImportError:  # optional dependency; keyword fallback still works
    np = None

from hullkg.vector_retrieval import DEFAULT_MIN_SCORE, VectorRetriever, try_load_vector_retriever


TRIPLES = [
    {"head": "船台", "relation": "uses", "tail": "吊车", "confidence": 0.9},
    {"head": "船台中心线", "relation": "uses", "tail": "激光经纬仪", "confidence": 0.9},
    {"head": "墩木", "relation": "composes", "tail": "龙骨墩", "confidence": 0.9},
]


@unittest.skipIf(np is None, "numpy is optional for vector retrieval")
class VectorRetrieverTests(unittest.TestCase):
    class FakeModel:
        def encode(self, sentences, **kwargs):
            return np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)

    def setUp(self):
        self.vectors = np.asarray(
            [
                [0.8, 0.6, 0.0],
                [0.9, math.sqrt(1 - 0.9**2), 0.0],
                [0.2, math.sqrt(1 - 0.2**2), 0.0],
            ],
            dtype=np.float32,
        )
        self.retriever = VectorRetriever(TRIPLES, self.vectors, self.FakeModel())

    def test_ranked_evidence_and_scores(self):
        result = self.retriever.ask("光学仪器怎么用", top_k=2)
        self.assertEqual(result["retrieval"]["mode"], "vector")
        self.assertFalse(result["retrieval"]["abstained"])
        self.assertAlmostEqual(result["retrieval"]["top1_score"], 0.9, places=6)
        self.assertEqual([t["tail"] for t in result["triples"]], ["激光经纬仪", "吊车"])
        self.assertEqual([t["retrieval_rank"] for t in result["triples"]], [1, 2])
        self.assertAlmostEqual(result["triples"][0]["retrieval_score"], 0.9, places=6)
        self.assertIn("激光经纬仪", [e["name"] for e in result["entities"]])

    def test_returns_new_dicts_and_preserves_source_triples(self):
        result = self.retriever.ask("任意问题", top_k=1)
        self.assertNotIn("retrieval_score", TRIPLES[1])
        self.assertEqual(result["triples"][0]["confidence"], 0.9)

    def test_below_threshold_abstains_without_returning_candidates(self):
        result = self.retriever.ask("域外问题", top_k=2, min_score=0.95)
        self.assertTrue(result["retrieval"]["abstained"])
        self.assertEqual(result["retrieval"]["reason"], "below_threshold")
        self.assertEqual(result["triples"], [])
        self.assertEqual(result["entities"], [])

    def test_threshold_is_inclusive_and_configurable(self):
        equal = self.retriever.ask("任意问题", top_k=1, min_score=0.9)
        self.assertFalse(equal["retrieval"]["abstained"])
        configured = VectorRetriever(TRIPLES, self.vectors, self.FakeModel(), threshold=0.95)
        self.assertTrue(configured.ask("任意问题")["retrieval"]["abstained"])

    def test_empty_question_does_not_encode(self):
        result = self.retriever.ask("   ")
        self.assertEqual(result["triples"], [])
        self.assertEqual(result["retrieval"]["reason"], "empty_question")
        self.assertIsNone(result["retrieval"]["top1_score"])

    def test_missing_index_returns_fallback_reason(self):
        retriever, reason = try_load_vector_retriever(
            index_dir=ROOT / "data" / "does_not_exist"
        )
        self.assertIsNone(retriever)
        self.assertIn("未找到向量索引清单", reason)

    def test_default_threshold_matches_evaluation_decision(self):
        self.assertEqual(DEFAULT_MIN_SCORE, 0.67)


if __name__ == "__main__":
    unittest.main()
