import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import rank_evidence
from retrieval import BM25Retriever, TfidfRetriever


class RetrievalBaselineTests(unittest.TestCase):
    def test_known_demo_claim_retrieves_its_gold_passage_first(self):
        claim = "Hybrid retrieval achieved recall at five of 0.82 while BM25 scored 0.75."
        results = rank_evidence(claim, top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "DEMO-001")

    def test_bm25_and_tfidf_rank_relevant_document_first(self):
        documents = [
            ("a", "hybrid retrieval improves evidence recall"),
            ("b", "weather patterns affect seasonal rainfall"),
            ("c", "retrieval systems rank evidence passages"),
        ]
        for retriever in (BM25Retriever(documents), TfidfRetriever(documents)):
            results = retriever.search("hybrid retrieval evidence recall", top_k=2)
            self.assertTrue(results)
            self.assertEqual(results[0].doc_id, "a")

    def test_stopword_only_claim_has_no_candidates(self):
        docs = [("a", "evidence retrieval"), ("b", "paper claims")]
        for retriever in (BM25Retriever(docs), TfidfRetriever(docs)):
            self.assertEqual(retriever.search("and the to", top_k=5), [])

    def test_top_k_is_capped(self):
        docs = [(str(i), "retrieval evidence " + str(i)) for i in range(112)]
        self.assertLessEqual(len(BM25Retriever(docs).search("retrieval", top_k=1000)), 100)
        self.assertLessEqual(len(TfidfRetriever(docs).search("retrieval", top_k=1000)), 100)


class ExtendedRetrievalTests(unittest.TestCase):
    class FakeEncoder:
        def encode(self, texts, **kwargs):
            return [[1.0, 0.0] if "alpha" in text.lower() else [0.0, 1.0] for text in texts]

    class FakeReranker:
        def __init__(self):
            self.batch_size = None

        def predict(self, pairs, batch_size, **kwargs):
            self.batch_size = batch_size
            return [0.1 if "alpha" in document else 0.9 for _query, document in pairs]

    def test_retrievers_reject_empty_documents_and_duplicate_ids(self):
        for retriever in (BM25Retriever, TfidfRetriever):
            with self.subTest(retriever=retriever.__name__), self.assertRaises(ValueError):
                retriever([])
            with self.subTest(retriever=retriever.__name__), self.assertRaises(ValueError):
                retriever([("same", "first"), ("same", "second")])

    def test_duplicate_passages_with_distinct_ids_remain_distinguishable(self):
        retriever = BM25Retriever([("a", "same evidence passage"), ("b", "same evidence passage")])
        self.assertEqual({hit.doc_id for hit in retriever.search("evidence")}, {"a", "b"})

    def test_malformed_queries_and_invalid_top_k_are_rejected(self):
        retriever = BM25Retriever([("a", "evidence passage")])
        with self.assertRaises(TypeError):
            retriever.search(None)
        for top_k in (0, -1, "many", True):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retriever.search("evidence", top_k=top_k)

    def test_dense_retrieval_normalizes_and_ranks_vectors(self):
        from retrieval import DenseRetriever
        retriever = DenseRetriever([("a", "alpha evidence"), ("b", "beta evidence")], embedder=self.FakeEncoder())
        hits = retriever.search("alpha", top_k=2)
        self.assertEqual(hits[0].doc_id, "a")
        self.assertAlmostEqual(sum(float(value) * float(value) for value in retriever.embeddings[0]), 1.0)
        self.assertGreater(retriever.embedding_storage_bytes, 0)

    def test_rrf_combines_lexical_and_dense_ranks(self):
        from retrieval import RetrievalHit, reciprocal_rank_fusion
        fused = reciprocal_rank_fusion([
            [RetrievalHit("a", 100, 1.0), RetrievalHit("b", 1, 1.0)],
            [RetrievalHit("b", 0.9, 1.0), RetrievalHit("a", 0.1, 1.0)],
        ], top_k=2)
        self.assertEqual({hit.doc_id for hit in fused}, {"a", "b"})
        self.assertAlmostEqual(fused[0].score, fused[1].score)

    def test_cross_encoder_reranks_only_supplied_candidates(self):
        from retrieval import CrossEncoderReranker, RetrievalHit
        reranker = CrossEncoderReranker(scorer=self.FakeReranker())
        hits = [RetrievalHit("a", 2.0, 1.0), RetrievalHit("b", 1.0, 1.0)]
        ranked = reranker.rerank("query", hits, {"a": "alpha text", "b": "beta text"}, top_k=2)
        self.assertEqual([hit.doc_id for hit in ranked], ["b", "a"])
        self.assertEqual(reranker.scorer.batch_size, 64)
    def test_hybrid_retriever_fuses_sparse_and_dense_rankings(self):
        from retrieval import DenseRetriever, HybridRetriever
        sparse = BM25Retriever([("a", "alpha evidence"), ("b", "beta evidence")])
        dense = DenseRetriever([("a", "alpha evidence"), ("b", "beta evidence")], embedder=self.FakeEncoder())
        hits = HybridRetriever(sparse, dense).search("alpha", top_k=2)
        self.assertEqual(hits[0].doc_id, "a")

    def test_dense_retriever_rejects_zero_and_inconsistent_embeddings(self):
        from retrieval import DenseRetriever
        class ZeroEncoder:
            def encode(self, texts, **kwargs):
                return [[0.0, 0.0] for _ in texts]
        class RaggedEncoder:
            def encode(self, texts, **kwargs):
                return [[1.0, 0.0], [1.0, 0.0, 0.0]]
        with self.assertRaisesRegex(ValueError, "non-zero"):
            DenseRetriever([("a", "alpha")], embedder=ZeroEncoder())
        with self.assertRaisesRegex(ValueError, "dimensions"):
            DenseRetriever([("a", "alpha"), ("b", "beta")], embedder=RaggedEncoder())

if __name__ == "__main__":
    unittest.main()

