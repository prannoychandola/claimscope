# SciFact retrieval benchmark — neural and hybrid methods

## Protocol

- Dataset: official SciFact dev split, downloaded for the GitHub Actions run only. Dataset files are not committed.
- Corpus: 5,183 abstracts; 300 claims; 188 claims with evidence-document annotations were evaluated. 112 claims without gold evidence were skipped.
- Models: `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2` (Sentence Transformers 6.3.0).
- Inputs: `corpus.jsonl` SHA-256 `b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62`; `claims_dev.jsonl` SHA-256 `86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217`.
- Metrics: document Recall@k, MRR@5, NDCG@5. Intervals are query-level percentile bootstrap 95% CIs. Query latency covers retrieval; for CrossEncoder it includes hybrid candidate reranking. Index build and memory are profiled separately.
- Hardware: GitHub-hosted Ubuntu runner, CPU inference. Absolute timings vary with runner and device.
- Full machine-readable output: [JSON report](scifact-neural-dev-2026-11-28.json).

## Retrieval quality

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@5 | NDCG@5 (95% CI) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.712 | 0.872 | 0.931 | 0.790 | 0.807 (0.756–0.856) |
| TF-IDF | 0.626 | 0.869 | 0.905 | 0.734 | 0.761 (0.710–0.809) |
| Dense | 0.613 | 0.869 | 0.912 | 0.726 | 0.759 (0.710–0.809) |
| Hybrid RRF | 0.683 | 0.901 | 0.945 | 0.795 | 0.816 (0.771–0.860) |
| Hybrid RRF + CrossEncoder | 0.760 | 0.928 | 0.961 | 0.847 | 0.860 (0.819–0.898) |

The cross-encoder reranked hybrid’s NDCG@5 is higher than BM25 on this dev run (paired mean difference +0.053, two-sided paired sign-flip randomization (p=0.0086)). Hybrid RRF without reranking differs from BM25 by only 0.009 ((p=0.52769)). This is a single dev-set comparison; it does not establish generalization or production suitability.

## CPU performance at full corpus size

| Method | Index build (s) | Mean query (ms) | P95 query (ms) | Dense vector storage | Python traced peak heap |
|---|---:|---:|---:|---:|---:|
| BM25 | 1.16 | 22.7 | 35.6 | — | 59.2 MiB* |
| TF-IDF | 3.14 | 20.6 | 27.0 | — | 71.1 MiB* |
| Dense | 207.23 | 51.4 | 109.9 | 7.59 MiB | 131.4 MiB* |
| Hybrid RRF | 207.23 | 74.6 | 113.5 | 7.59 MiB | 131.4 MiB* |
| Hybrid RRF + CrossEncoder | 0.00 | 8303.8 | 9160.8 | 7.59 MiB | 6.1 MiB* |

* Python-traced heap excludes native library allocations and model weights. Dense vectors use 79,61,088 bytes. CrossEncoder query latency includes reranking up to 100 candidates: mean 8.30 seconds and P95 9.16 seconds on CPU. This makes reranking expensive for interactive use on this runner.

## Corpus-size profile

| Corpus docs | Method | Build (s) | Mean query (ms) | P95 query (ms) | Vector storage |
|---:|---|---:|---:|---:|---:|
| 100 | BM25 | 0.02 | 0.2 | 0.5 | — |
| 100 | TF-IDF | 0.04 | 0.3 | 0.4 | — |
| 100 | Dense | 3.63 | 10.3 | 12.7 | 0.15 MiB |
| 1,000 | BM25 | 0.20 | 2.7 | 5.0 | — |
| 1,000 | TF-IDF | 0.54 | 2.9 | 5.0 | — |
| 1,000 | Dense | 35.79 | 12.7 | 16.7 | 1.46 MiB |
| 5,183 | BM25 | 1.13 | 19.8 | 34.9 | — |
| 5,183 | TF-IDF | 3.08 | 21.0 | 29.1 | — |
| 5,183 | Dense | 204.77 | 58.3 | 124.1 | 7.59 MiB |

## Interpretation and limits

- BM25 remains a strong, fast lexical baseline. Hybrid RRF has the highest Recall@5 among methods without reranking; its NDCG@5 difference from BM25 is not statistically significant in this run.
- CrossEncoder reranking improves ranked evidence quality on this dev split, but its CPU query time is high. Consider GPU inference, candidate reduction, or a smaller reranker before any interactive deployment.
- Dense indexing takes roughly 207 seconds on the measured runner; the optional neural path has a meaningful setup cost.
- Evaluation is **document retrieval only**. It does not classify support/refute, assess scientific correctness, use the hidden test set, or establish real-world effectiveness.
- Results describe one reproducible run and are not a state-of-the-art claim. The demo remains BM25-only with fictional passages.

## Reproduction

Install the optional neural dependency, obtain the official SciFact dataset under its upstream terms, and run from the repository root:

```bash
python -m pip install -r requirements-dense.txt
python scripts/evaluate_scifact.py --data-dir data/scifact --split dev --include-neural --rerank --profile-sizes --output benchmarks/scifact-neural-dev-2026-11-28.json
```

The GitHub Actions workflow can also be started manually from the Actions tab. Its runner downloads dataset files temporarily and uploads only the JSON metrics report.
