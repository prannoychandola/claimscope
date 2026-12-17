import json
import tempfile
import unittest
from pathlib import Path

from app import rank_evidence
from claimscope_cli import review_session
from review_quality import compare_reviews
from scripts.build_pages import build


class PythonCliTests(unittest.TestCase):
    def test_review_uses_canonical_python_ranker(self):
        claim="hybrid retrieval evidence recall"
        ranking=rank_evidence(claim,3)
        session=review_session(claim,3)
        self.assertEqual([x["id"] for x in ranking],[x["id"] for x in session["candidates"]])
        self.assertTrue(all(x["verdict"] is None for x in session["candidates"]))
        doc_id=session["candidates"][0]["id"]
        other=review_session(claim,3,{doc_id:"partial"})
        self.assertEqual(other["candidates"][0]["verdict"],"partial")
        self.assertEqual(compare_reviews(session,other)["paired_count"],0)
        with self.assertRaises(ValueError):review_session(claim,3,{"missing":"supports"})
        with self.assertRaises(ValueError):review_session(" ")

    def test_python_pages_builder(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            build(output)
            self.assertTrue((output/"index.html").exists())
            self.assertTrue((output/".nojekyll").exists())
            self.assertTrue(json.loads((output/"data/demo_corpus.json").read_text())["documents"])


if __name__=="__main__":unittest.main()
