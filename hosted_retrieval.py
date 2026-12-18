"""Live SciFact retrieval with a pinned quantized ONNX MiniLM model."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from retrieval import BM25Retriever, TfidfRetriever, HybridRetriever, RetrievalHit, tokenize

CORPUS_SHA = "b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62"
CLAIMS_SHA = "86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_SHA = "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"
TOKENIZER_SHA = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
METHODS = {"bm25": "BM25", "tfidf": "TF-IDF", "dense": "MiniLM int8 cosine", "hybrid": "BM25 + MiniLM int8 RRF"}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Unexpected SHA-256 for {Path(path).name}")

def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

def documents(data_dir):
    path = Path(data_dir) / "corpus.jsonl"
    verify(path, CORPUS_SHA)
    records = rows(path)
    docs = {}
    for r in records:
        doc_id = str(r["doc_id"])
        if doc_id in docs or not isinstance(r["abstract"], list):
            raise ValueError("Invalid SciFact corpus record")
        docs[doc_id] = {"title": r["title"], "sentences": r["abstract"]}
    if len(docs) != 5183:
        raise ValueError("Expected 5,183 documents")
    return docs

def document_text(doc):
    return " ".join([doc["title"], *doc["sentences"]])

class OnnxMiniLM:
    """Attention-mask mean pooling and L2 normalization; CPU only."""
    def __init__(self, data_dir, threads=1):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        import numpy as np
        root = Path(data_dir)
        verify(root / "minilm.onnx", MODEL_SHA)
        verify(root / "tokenizer.json", TOKENIZER_SHA)
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / "minilm.onnx"), sess_options=options, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        np = self.np
        batch = self.tokenizer.encode_batch(list(texts))
        inputs = {name: np.asarray([getattr(e, attr) for e in batch], dtype=np.int64)
                  for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids"))}
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        mask = inputs["attention_mask"].astype(np.float32)[..., None]
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.maximum(norms, 1e-9)).astype(np.float32)

class DenseIndex:
    def __init__(self, ids, texts, vectors, embedder):
        import numpy as np
        self.ids, self.texts, self.vectors, self.embedder = ids, texts, vectors, embedder
        self.np = np
        if vectors.shape != (len(ids), 384) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError("Invalid dense index dimensions or values")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError("Dense index is not normalized")

    def search(self, query, top_k=5):
        terms = set(tokenize(query))
        if not terms:
            return []
        query_vector = self.embedder.encode([query])[0]
        scores = self.vectors @ query_vector
        indices = sorted(range(len(self.ids)), key=lambda i: (-float(scores[i]), self.ids[i]))[:top_k]
        return [RetrievalHit(self.ids[i], float(scores[i]), len(terms.intersection(tokenize(self.texts[i]))) / len(terms)) for i in indices]

class HostedCorpus:
    def __init__(self, data_dir):
        import numpy as np
        self.directory = Path(data_dir)
        self.docs = documents(self.directory)
        ids = list(self.docs)
        texts = [document_text(d) for d in self.docs.values()]
        verify(self.directory / "claims_dev.jsonl", CLAIMS_SHA)
        self.dev_claims = rows(self.directory / "claims_dev.jsonl")
        self.bm25 = BM25Retriever(list(zip(ids, texts)))
        self.tfidf = TfidfRetriever(list(zip(ids, texts)))
        # Search uses counts/vectors; token lists are construction-only.
        del self.bm25.tokens, self.tfidf.tokens
        index_meta = json.loads((self.directory / "embeddings.json").read_text())
        if (index_meta.get("corpus_sha256") != CORPUS_SHA or index_meta.get("model_sha256") != MODEL_SHA
                or index_meta.get("tokenizer_sha256") != TOKENIZER_SHA or index_meta.get("ids") != ids
                or index_meta.get("embeddings_sha256") != digest(self.directory / "embeddings.npy")):
            raise ValueError("Embedding index provenance does not match corpus/model")
        vectors = np.load(self.directory / "embeddings.npy", allow_pickle=False)
        self.dense = DenseIndex(ids, texts, vectors, OnnxMiniLM(self.directory, threads=int(os.getenv("ORT_THREADS", "1"))))
        self.hybrid = HybridRetriever(self.bm25, self.dense)
        self.rankers = {"bm25": self.bm25, "tfidf": self.tfidf, "dense": self.dense, "hybrid": self.hybrid}

    def candidates(self, query, method, top_k):
        hits = self.rankers[method].search(query, top_k)
        out = []
        terms = set(tokenize(query))
        for hit in hits:
            doc = self.docs[hit.doc_id]
            sentences = doc["sentences"]
            # Exact contiguous sentence window centered on strongest lexical match.
            if sentences:
                best = max(range(len(sentences)), key=lambda i: len(terms.intersection(tokenize(sentences[i]))))
                start, stop = max(0, best-1), min(len(sentences), best+2)
                text = " ".join(sentences[start:stop])
                section = f"Abstract · sentences {start+1}–{stop}"
            else:
                text, section = doc["title"], "Title only"
            out.append({"id": hit.doc_id, "title": doc["title"], "section": section, "text": text,
                        "retrieval_score": round(hit.score, 6), "query_term_coverage": round(hit.query_term_coverage, 4)})
        return out
