from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    TfidfRetriever,
)


def find_unique(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one {filename} under {root}; found {len(matches)}. "
            "Extract the official SciFact archive to the data folder."
        )
    return matches[0]


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(record, dict):
                raise SystemExit(f"Expected a JSON object at {path}:{line_number}")
            records.append(record)
    return records


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(rank + 1) for rank, doc_id in enumerate(ranked[:k], start=1) if doc_id in gold)
    ideal_count = min(len(gold), k)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / ideal if ideal else 0.0


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap_interval(values: list[float], seed: int = 42, samples: int = 2000) -> list[float]:
    """Percentile bootstrap CI over queries; the query is the sampling unit."""
    if not values:
        raise ValueError("At least one per-query score is required")
    rng = random.Random(seed)
    replicates = [
        statistics.fmean(rng.choices(values, k=len(values)))
        for _ in range(samples)
    ]
    return [round(_percentile(replicates, 0.025), 4), round(_percentile(replicates, 0.975), 4)]


def paired_randomization_pvalue(left: list[float], right: list[float], seed: int = 42, iterations: int = 5000) -> float:
    """Two-sided paired sign-flip test of a per-query metric difference."""
    if len(left) != len(right) or not left:
        raise ValueError("Paired score arrays must be non-empty and have equal length")
    differences = [a - b for a, b in zip(left, right)]
    observed = abs(statistics.fmean(differences))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        permuted = statistics.fmean(value if rng.getrandbits(1) else -value for value in differences)
        extreme += abs(permuted) >= observed
    return (extreme + 1) / (iterations + 1)


def score_retriever(retriever, examples: list[dict], ks: list[int], document_texts: dict[str, str] | None = None, reranker=None) -> dict:
    query_scores = {k: {"recall": [], "mrr": [], "ndcg": []} for k in ks}
    latencies_ms = []
    candidate_k = 100 if reranker else max(ks)
    for example in examples:
        gold = set(example["gold_doc_ids"])
        started = time.perf_counter()
        hits = retriever.search(example["claim"], candidate_k)
        if reranker:
            hits = reranker.rerank(example["claim"], hits, document_texts or {}, top_k=candidate_k)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        ranked = [hit.doc_id for hit in hits]
        for k in ks:
            top = ranked[:k]
            query_scores[k]["recall"].append(len(gold.intersection(top)) / len(gold))
            first = next((i + 1 for i, doc_id in enumerate(top) if doc_id in gold), None)
            query_scores[k]["mrr"].append(1 / first if first else 0.0)
            query_scores[k]["ndcg"].append(_ndcg_at_k(top, gold, k))
    metrics = {
        str(k): {
            name: {
                "mean": round(statistics.fmean(values), 4),
                "bootstrap_95_ci": bootstrap_interval(values, seed=42 + k + len(name)),
            }
            for name, values in score_groups.items()
        }
        for k, score_groups in query_scores.items()
    }
    ordered_latency = sorted(latencies_ms)
    return {
        "metrics": metrics,
        "per_query": query_scores,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies_ms), 3) if latencies_ms else 0.0,
            "p95": round(ordered_latency[min(len(ordered_latency) - 1, math.ceil(0.95 * len(ordered_latency)) - 1)], 3) if ordered_latency else 0.0,
            "queries": len(latencies_ms),
        },
    }


def _timed(factory):
    tracemalloc.start()
    started = time.perf_counter()
    instance = factory()
    elapsed = time.perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return instance, elapsed, peak


def profile_corpus_sizes(documents: list[tuple[str, str]], queries: list[dict], dense_model=None) -> dict:
    shuffled_documents = random.Random(42).sample(documents, len(documents))
    sizes = sorted(set(size for size in (100, 1000, len(documents)) if size <= len(documents)))
    report = {}
    sample_queries = queries[:min(30, len(queries))]
    for size in sizes:
        subset = shuffled_documents[:size]
        methods = {
            "BM25": lambda: BM25Retriever(subset),
            "TF-IDF": lambda: TfidfRetriever(subset),
        }
        if dense_model is not None:
            methods["Dense"] = lambda: DenseRetriever(subset, embedder=dense_model)
        report[str(size)] = {}
        for name, factory in methods.items():
            retriever, build_seconds, peak_bytes = _timed(factory)
            latencies = []
            for example in sample_queries:
                started = time.perf_counter()
                retriever.search(example["claim"], top_k=20)
                latencies.append((time.perf_counter() - started) * 1000)
            ordered = sorted(latencies)
            report[str(size)][name] = {
                "index_build_seconds": round(build_seconds, 4),
                "embedding_storage_bytes": getattr(retriever, "embedding_storage_bytes", None),
                "query_mean_ms": round(statistics.fmean(latencies), 3) if latencies else 0.0,
                "query_p95_ms": round(ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)], 3) if ordered else 0.0,
                "python_heap_peak_bytes": peak_bytes,
                "queries": len(latencies),
            }
    return {
        "sizes": report,
        "memory_note": "Python-traced peak heap for retriever construction; excludes native library allocations and model weights.",
        "query_note": f"Latency measured on the first {len(sample_queries)} evaluation queries against deterministic seeded nested corpus samples; hardware and model/device affect results.",
    }



def build_documents(corpus_rows: list[dict]) -> list[tuple[str, str]]:
    documents = []
    for row_number, row in enumerate(corpus_rows, start=1):
        doc_id = str(row.get("doc_id", "")).strip()
        if not doc_id:
            raise SystemExit(f"Corpus row {row_number} is missing doc_id")
        title = str(row.get("title") or "")
        abstract = row.get("abstract")
        if isinstance(abstract, list):
            abstract_text = " ".join(str(sentence) for sentence in abstract if sentence is not None)
        else:
            abstract_text = str(abstract) if abstract is not None else ""
        text = " ".join(part for part in (title, abstract_text) if part.strip())
        documents.append((doc_id, text))
    return documents


def build_labeled_queries(claim_rows: list[dict], corpus_ids: set[str]) -> tuple[list[dict], int]:
    labeled = []
    skipped_without_evidence = 0
    for row_number, row in enumerate(claim_rows, start=1):
        if "id" not in row or not isinstance(row.get("claim"), str) or not row["claim"].strip():
            raise SystemExit(f"Claim row {row_number} is missing a claim ID or non-empty claim text")
        evidence = row.get("evidence") or {}
        if not isinstance(evidence, dict):
            raise SystemExit(f"Claim row {row_number} evidence must be an object")
        gold_doc_ids = [str(doc_id) for doc_id, rationales in evidence.items() if rationales]
        missing_ids = sorted(set(gold_doc_ids) - corpus_ids)
        if missing_ids:
            raise SystemExit(f"Claim row {row_number} references documents missing from the corpus: {missing_ids[:5]}")
        if not gold_doc_ids:
            skipped_without_evidence += 1
            continue
        labeled.append({"id": row["id"], "claim": row["claim"], "gold_doc_ids": gold_doc_ids})
    return labeled, skipped_without_evidence
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ClaimScope retrieval on a SciFact split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/scifact"))
    parser.add_argument("--split", choices=("dev", "train"), default="dev")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-run query limit")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--include-neural", action="store_true", help="Add dense and hybrid retrieval (downloads/loads a model)")
    parser.add_argument("--rerank", action="store_true", help="Rerank hybrid top-100 candidates with a cross-encoder")
    parser.add_argument("--profile-sizes", action="store_true", help="Measure index/query time and Python heap at several corpus sizes")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cross-encoder-model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.rerank:
        args.include_neural = True

    data_root = args.data_dir.resolve()
    corpus_path = find_unique(data_root, "corpus.jsonl")
    claims_path = find_unique(data_root, f"claims_{args.split}.jsonl")
    corpus_rows = read_jsonl(corpus_path)
    claim_rows = read_jsonl(claims_path)
    documents = build_documents(corpus_rows)
    labeled, skipped_without_evidence = build_labeled_queries(
        claim_rows, {doc_id for doc_id, _text in documents}
    )
    if args.limit is not None:
        labeled = labeled[:args.limit]
    if not documents or not labeled:
        raise SystemExit("No corpus documents or evidence-bearing claims were found.")

    ks = [1, 3, 5, 10, 20]
    document_texts = dict(documents)
    bm25, bm25_build, bm25_heap = _timed(lambda: BM25Retriever(documents))
    tfidf, tfidf_build, tfidf_heap = _timed(lambda: TfidfRetriever(documents))
    methods = {"BM25": (bm25, None, bm25_build, bm25_heap), "TF-IDF": (tfidf, None, tfidf_build, tfidf_heap)}
    dense_model = None
    model_load_seconds = 0.0
    sentence_transformers_version = None
    if args.include_neural:
        try:
            import sentence_transformers
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise SystemExit("Install optional neural dependencies with: pip install -r requirements-dense.txt") from error
        sentence_transformers_version = getattr(sentence_transformers, "__version__", "unknown")
        dense_model, model_load_seconds, _model_heap = _timed(lambda: SentenceTransformer(args.embedding_model))
        dense, dense_build, dense_heap = _timed(lambda: DenseRetriever(documents, embedder=dense_model))
        hybrid = HybridRetriever(bm25, dense)
        methods["Dense"] = (dense, None, dense_build, dense_heap)
        methods["Hybrid RRF"] = (hybrid, None, dense_build, dense_heap)
    reranker = None
    rerank_model_load_seconds = 0.0
    if args.rerank:
        reranker, rerank_model_load_seconds, _reranker_heap = _timed(lambda: CrossEncoderReranker(args.cross_encoder_model))
        methods["Hybrid RRF + CrossEncoder"] = (hybrid, reranker, 0.0, _reranker_heap)

    evaluations = {}
    per_query_results = {}
    for name, (retriever, rerank, build_seconds, peak_bytes) in methods.items():
        result = score_retriever(retriever, labeled, ks, document_texts, rerank)
        per_query_results[name] = result["per_query"]
        dense_source = retriever if hasattr(retriever, "embedding_storage_bytes") else getattr(retriever, "dense", None)
        evaluations[name] = {
            "metrics": result["metrics"],
            "embedding_storage_bytes": getattr(dense_source, "embedding_storage_bytes", None),
            "latency_ms": result["latency_ms"],
            "index_build_seconds": round(build_seconds, 4),
            "python_heap_peak_bytes": peak_bytes,
        }
    paired_tests = {}
    baseline = per_query_results["BM25"][5]["ndcg"]
    for name, (retriever, rerank, _build, _heap) in methods.items():
        if name == "BM25":
            continue
        values = per_query_results[name][5]["ndcg"]
        paired_tests[f"BM25 vs {name} — NDCG@5"] = {
            "mean_delta": round(statistics.fmean(values) - statistics.fmean(baseline), 4),
            "paired_randomization_p_value": round(paired_randomization_pvalue(values, baseline), 5),
            "queries": len(values),
        }
    report = {
        "dataset": "SciFact",
        "split": args.split,
        "corpus_documents": len(documents),
        "claims_in_split": len(claim_rows),
        "evidence_bearing_queries_evaluated": len(labeled),
        "claims_skipped_without_gold_evidence": skipped_without_evidence,
        "limited_run": args.limit is not None,
        "models": {
            "embedding": args.embedding_model if args.include_neural else None,
            "cross_encoder": args.cross_encoder_model if args.rerank else None,
            "sentence_transformers_version": sentence_transformers_version,
            "embedding_model_load_seconds": round(model_load_seconds, 4),
            "cross_encoder_model_load_seconds": round(rerank_model_load_seconds, 4),
        },
        "files": {"corpus.jsonl_sha256": sha256(corpus_path), f"claims_{args.split}.jsonl_sha256": sha256(claims_path)},
        "methods": evaluations,
        "paired_tests": paired_tests,
        "metric_note": "Document-level evidence retrieval only. Confidence intervals use query-level percentile bootstrap; paired p-values use two-sided sign-flip randomization on NDCG@5. No support/refute classification is evaluated.",
    }
    if args.profile_sizes:
        report["corpus_size_profile"] = profile_corpus_sizes(documents, labeled, dense_model if args.include_neural else None)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    print(rendered)


if __name__ == "__main__":
    main()