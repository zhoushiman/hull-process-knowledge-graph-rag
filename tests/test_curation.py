from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class TextbookCurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(
            (DATA / "kg_triples_multi_agent.json").read_text(encoding="utf-8")
        )
        cls.reviewed = json.loads(
            (DATA / "kg_triples_reviewed.json").read_text(encoding="utf-8")
        )
        with (DATA / "curation" / "review_sheet.csv").open(
            encoding="utf-8-sig", newline=""
        ) as fh:
            cls.sheet = list(csv.DictReader(fh))
        cls.report = json.loads(
            (DATA / "curation" / "cleaning_report.json").read_text(encoding="utf-8")
        )

    def test_reviewed_ids_match_original_indices(self):
        self.assertEqual(len(self.raw), 76)
        self.assertEqual(len(self.reviewed), 69)
        self.assertEqual(
            [row["triple_id"] for row in self.reviewed],
            sorted(row["triple_id"] for row in self.reviewed),
        )
        for row in self.reviewed:
            source = self.raw[row["source_index"]]
            self.assertEqual(row["triple_id"], f"T{row['source_index']:04d}")
            self.assertEqual(row["confidence"], source["confidence"])
            self.assertTrue(row["head"] and row["relation"] and row["tail"])

    def test_review_sheet_accounts_for_all_76_rows(self):
        self.assertEqual(len(self.sheet), 76)
        status_counts = {
            status: sum(row["status"] == status for row in self.sheet)
            for status in ("keep", "fixed", "quarantine")
        }
        self.assertEqual(status_counts, {"keep": 46, "fixed": 23, "quarantine": 7})
        for row in self.sheet:
            if row["status"] in {"fixed", "quarantine"}:
                self.assertTrue(row["textbook_page"])
                self.assertTrue(row["textbook_quote"])
            self.assertEqual(row["triple_id"], f"T{int(row['raw_index']):04d}")

    def test_report_hashes_and_textbook_evidence(self):
        reviewed_bytes = (
            DATA / "kg_triples_reviewed.json"
        ).read_bytes()
        self.assertEqual(
            self.report["reviewed_sha256"], hashlib.sha256(reviewed_bytes).hexdigest()
        )
        self.assertEqual(self.report["counts"]["included_in_reviewed"], 69)
        self.assertEqual(len(self.report["changes"]), 23)
        self.assertEqual(len(self.report["quarantined"]), 7)
        self.assertEqual(
            self.report["textbook_source"]["sha256"],
            "0ff132d1e8207c5d2dd32a4f6f754707e26b76185a8ae0f756a135f25fb904d2",
        )
        for item in self.report["changes"] + self.report["quarantined"]:
            self.assertTrue(item["evidence_page"])
            self.assertTrue(item["evidence_quote"])

    def test_known_textbook_corrections_are_preserved(self):
        by_id = {row["triple_id"]: row for row in self.reviewed}
        self.assertEqual(by_id["T0011"]["relation"], "connects_to")
        self.assertEqual(by_id["T0033"]["head"], "艉部立体分段")
        self.assertEqual(by_id["T0058"]["tail"], "高度标杆")
        self.assertEqual(by_id["T0060"]["relation"], "requires")
        self.assertEqual(by_id["T0065"]["relation"], "uses")
        self.assertEqual(by_id["T0073"]["head"], "艉部下段定位")
        self.assertEqual(by_id["T0074"]["head"], "艉部下段定位")
        for quarantined in ("T0049", "T0052", "T0054", "T0057", "T0059", "T0067", "T0075"):
            self.assertNotIn(quarantined, by_id)


if __name__ == "__main__":
    unittest.main()
