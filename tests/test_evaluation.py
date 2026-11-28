import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_scifact import (
    _ndcg_at_k,
    bootstrap_interval,
    paired_randomization_pvalue,
    score_retriever,
    read_jsonl,
)
from retrieval import RetrievalHit


class FakeRetriever:
    def search(self, query, top_k):
        return [RetrievalHit("gold", 1.0, 1.0), RetrievalHit("other", 0.5, 0.5)][:top_k]


class EvaluationTests(unittest.TestCase):
    def test_ndcg_rewards_relevant_documents_early(self):
        gold = {"a", "b"}
        perfect = _ndcg_at_k(["a", "b", "c"], gold, 3)
        reversed_order = _ndcg_at_k(["c", "a", "b"], gold, 3)
        self.assertGreater(perfect, reversed_order)
        self.assertAlmostEqual(perfect, 1.0)

    def test_bootstrap_interval_is_reproducible(self):
        scores = [1.0, 0.0, 0.5, 0.75]
        self.assertEqual(bootstrap_interval(scores), bootstrap_interval(scores))

    def test_paired_randomization_is_reproducible(self):
        left = [1.0, 0.5, 0.0, 1.0]
        right = [0.0, 0.5, 0.0, 0.5]
        self.assertEqual(paired_randomization_pvalue(left, right), paired_randomization_pvalue(left, right))

    def test_score_report_contains_recall_mrr_ndcg_and_latency(self):
        result = score_retriever(FakeRetriever(), [{"claim": "evidence", "gold_doc_ids": ["gold"]}], [1, 3])
        self.assertEqual(result["metrics"]["1"]["recall"]["mean"], 1.0)
        self.assertIn("bootstrap_95_ci", result["metrics"]["3"]["ndcg"])
        self.assertIn("mrr", result["metrics"]["1"])
        self.assertEqual(result["latency_ms"]["queries"], 1)

    def test_jsonl_reports_malformed_line_with_location(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "claims.jsonl"
            path.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "claims.jsonl:1"):
                read_jsonl(path)

    def test_jsonl_rejects_non_object_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "claims.jsonl"
            path.write_text(json.dumps(["not", "an", "object"]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "must be a JSON object"):
                read_jsonl(path)


if __name__ == "__main__":
    unittest.main()