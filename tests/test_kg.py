from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hullkg.data import DEFAULT_DATA, RELATION_LABELS, graph_stats, load_triples
from hullkg.pipeline import (
    ENTITY_TYPES,
    OBSERVED_RELATIONS,
    PROMPT_RELATIONS,
    merge_across_chunks,
    normalize_entity_name,
    parse_json_array,
    validate_batch,
    validate_triple,
)
from hullkg.prompting import build_rag_prompt, context_from_triples
from hullkg.retrieval import Retriever


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.triples = load_triples()
        cls.stats = graph_stats(cls.triples)

    def test_counts_match_published_artifacts(self):
        self.assertEqual(len(self.triples), 76)
        self.assertEqual(self.stats["entities"], 98)
        self.assertEqual(self.stats["relations"], 6)

    def test_relation_counts(self):
        self.assertEqual(
            self.stats["relation_counts"],
            {"composes": 31, "connects_to": 7, "located_at": 5, "performs": 5, "requires": 7, "uses": 21},
        )

    def test_schema_and_integrity(self):
        seen = set()
        for t in self.triples:
            self.assertEqual(set(t), {"head", "relation", "tail", "confidence"})
            self.assertTrue(t["head"].strip() and t["tail"].strip())
            self.assertNotEqual(t["head"], t["tail"])
            self.assertIn(t["relation"], RELATION_LABELS)
            self.assertTrue(0 <= float(t["confidence"]) <= 1)
            key = (t["head"], t["relation"], t["tail"])
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_original_dataset_hash_is_retained(self):
        raw = DEFAULT_DATA.read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "5947ecf6027f48d62938cc7286530107cac023ddc5448e9eddf72d73d7f03e74",
        )

    def test_cypher_statement_counts(self):
        text = (ROOT / "data" / "import_chapter6.cypher").read_text(encoding="utf-8")
        stmts = [line for line in text.splitlines() if line.strip()]
        self.assertEqual(len(stmts), 174)
        self.assertEqual(sum(x.startswith("MERGE (:Entity") for x in stmts), 98)
        self.assertEqual(sum(x.startswith("MATCH (a:Entity") for x in stmts), 76)
        for t in self.triples:
            self.assertIn(f"-[:{t['relation']}]->", text)

    def test_ontology_and_schema_drift_are_explicit(self):
        self.assertEqual(len(ENTITY_TYPES), 13)
        self.assertEqual(len(PROMPT_RELATIONS), 10)
        # Keep this visible: actual saved output uses a different relation set.
        self.assertEqual(set(OBSERVED_RELATIONS), set(self.stats["relation_counts"]))


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever(load_triples())

    def test_exact_entity_is_ranked_first(self):
        hits = self.retriever.retrieve_entities("激光经纬仪有什么用途？")
        self.assertEqual(hits[0]["name"], "激光经纬仪")
        self.assertTrue(hits[0]["exact"])

    def test_related_evidence_is_traceable(self):
        result = self.retriever.ask("激光经纬仪有什么用途？")
        self.assertTrue(result["triples"])
        self.assertIn("激光经纬仪", result["entities"][0]["name"])
        for t in result["triples"]:
            self.assertTrue(t["head"] == "激光经纬仪" or t["tail"] == "激光经纬仪" or any(
                t["head"] == e["name"] or t["tail"] == e["name"] for e in result["entities"]
            ))
        self.assertTrue(any(t["tail"] == "激光经纬仪" for t in result["triples"]))
        self.assertEqual(result["triples"], sorted(result["triples"], key=lambda x: -x["confidence"]))

    def test_two_entities_can_match(self):
        names = [e["name"] for e in self.retriever.retrieve_entities("船台上的墩木有什么作用？")]
        self.assertIn("墩木", names)
        self.assertIn("船台", names)

    def test_unknown_question_returns_no_fabricated_answer(self):
        result = self.retriever.ask("火星土壤pH值是多少？")
        self.assertEqual(result["entities"], [])
        self.assertEqual(result["triples"], [])

    def test_empty_question(self):
        self.assertEqual(self.retriever.ask("   "), {"question": "", "entities": [], "triples": []})

    def test_evidence_limit(self):
        result = self.retriever.ask("船台有什么", top_k=5, max_triples=3)
        self.assertLessEqual(len(result["triples"]), 3)

    def test_prompt_contains_evidence_and_guardrail(self):
        rows = self.retriever.ask("激光经纬仪有什么用途？")["triples"]
        messages = build_rag_prompt("激光经纬仪有什么用途？", rows)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("只依据给定三元组", messages[0]["content"])
        self.assertIn("信息不足", messages[0]["content"])
        self.assertIn("不得补充", messages[1]["content"])
        self.assertIn(context_from_triples(rows), messages[1]["content"])


class PipelineUnitTests(unittest.TestCase):
    def test_parse_json_array_with_fences(self):
        raw = '分析如下：\n```json\n[{"head":"船台","relation":"uses","tail":"吊车","confidence":0.9}]\n```'
        self.assertEqual(parse_json_array(raw)[0]["head"], "船台")
        self.assertEqual(parse_json_array("not json"), [])

    def test_validation_rejects_bad_rows(self):
        good = {"head": "船台", "relation": "uses", "tail": "吊车", "confidence": 0.9}
        self.assertTrue(validate_triple(good)[0])
        self.assertFalse(validate_triple({**good, "tail": "船台"})[0])
        self.assertFalse(validate_triple({**good, "relation": "unknown"})[0])
        self.assertFalse(validate_triple({**good, "confidence": 0.49})[0])
        self.assertFalse(validate_triple({**good, "head": ""})[0])

    def test_normalization_and_merge(self):
        self.assertEqual(normalize_entity_name(" 底部分段（左舷） "), "底部分段")
        rows = [
            {"head": "船台", "relation": "uses", "tail": "吊车", "confidence": 0.7},
            {"head": " 船台", "relation": "uses", "tail": "吊车", "confidence": 0.9},
        ]
        merged = merge_across_chunks(rows)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["confidence"], 0.9)

    def test_notebook_writes_reproduction_to_separate_file(self):
        notebook = ROOT / "notebooks" / "openpangu_extraction_and_rag.ipynb"
        nb = json.loads(notebook.read_text(encoding="utf-8"))
        code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn('"kg_triples_reproduced.json"', code)
        self.assertNotIn('"kg_triples_multi_agent.json").write_text', code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
