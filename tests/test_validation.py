import unittest

from retrieval import BM25Retriever, TfidfRetriever, RetrievalHit, reciprocal_rank_fusion


class ValidationTests(unittest.TestCase):
    def test_empty_queries_still_validate_limit(self):
        for cls in (BM25Retriever, TfidfRetriever):
            retriever = cls([("a", "evidence")])
            for k in (0, True, "5"):
                with self.subTest(cls=cls, k=k), self.assertRaises(ValueError):
                    retriever.search("the and", k)

    def test_bm25_rejects_invalid_parameters(self):
        for options in ({"k1": 0}, {"k1": float("nan")}, {"b": -0.1}, {"b": 1.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BM25Retriever([("a", "evidence")], **options)

    def test_rrf_rejects_duplicates_and_nonfinite_weights(self):
        hit = RetrievalHit("a", 1.0, 1.0)
        for kwargs in ({"weights": [float("nan")]}, {"weights": [0]}, {"rank_constant": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reciprocal_rank_fusion([[hit]], **kwargs)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reciprocal_rank_fusion([[hit, hit]])
        self.assertEqual(
            [hit.doc_id for hit in reciprocal_rank_fusion([[hit], [RetrievalHit("b", 1, 1)]], weights=[1, 0])],
            ["a"],
        )
