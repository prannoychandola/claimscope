# ClaimScope — Scientific Evidence Retrieval

### Scientific evidence retrieval for claim review

**Inspect evidence, not just citations.**

> ClaimScope retrieves passages that may be relevant to a scientific claim and leaves support or contradiction judgments to a human reviewer. It is a research prototype, not an automatic fact-checker.

[🌐 Launch live SciFact retrieval](https://claimscope-live.onrender.com/) · [Instant static fallback](https://prannoychandola.github.io/claimscope/) · [View the GitHub repository](https://github.com/prannoychandola/claimscope) · [View benchmark report](benchmarks/scifact-neural-dev-2026-11-28.md) · [View CI checks](https://github.com/prannoychandola/claimscope/actions)

## Project at a glance

| Dimension | Implementation |
| --- | --- |
| Core | Python BM25, TF-IDF, optional dense retrieval, weighted RRF and cross-encoder reranking |
| Evaluation | SciFact dev: 5,183 abstracts, 188 evidence-bearing claims, five retrieval configurations |
| Review | Exact evidence snapshots, explicit manual verdicts, JSON export and reviewer agreement |
| Interfaces | Live Flask/Python API on Render; Python CLI and local HTTP API; static GitHub Pages fallback |
| Validation | Unit/HTTP checks, browser/Python ranking parity, reproducible benchmark reports |

**Result:** hybrid RRF + CrossEncoder achieved Recall@5 **0.928** versus BM25 **0.872**; the reranker's mean CPU query time was **8.30 seconds**. These measured dev-set results are relevance retrieval, not support/refute accuracy. [Read the full neural benchmark](benchmarks/scifact-neural-dev-2026-11-28.md).

## 📖 Overview

Scientific claims are easier to review when the sources behind them are surfaced directly. ClaimScope provides a Python-first local web app, Python command-line review workflow, an optional static browser demo, and reproducible lexical, dense, hybrid and cross-encoder retrieval experiments evaluated on the SciFact development split.

The live Render application searches all 5,183 SciFact abstracts using real Python BM25, TF-IDF, quantized ONNX MiniLM cosine and BM25/dense RRF. The local standard-library app and instant GitHub Pages fallback use a fictional six-passage corpus. Neither the public app, local fixture nor evaluator predicts whether evidence supports or refutes a claim.

## ✨ Features

- 🔎 Search 5,183 scientific abstracts on the live Python backend with BM25, TF-IDF, MiniLM int8 dense retrieval or hybrid RRF; the local/static fixtures also support standalone BM25.
- 🧾 Inspect ranked passage candidates and their retrieval signals.
- 👤 Mark passages for human review as supports, contradicts, partial, or insufficient.
- 📊 Compare BM25, unigram TF-IDF, MiniLM dense retrieval, hybrid RRF and cross-encoder reranking on the SciFact development split.
- 🧪 Run unit and HTTP integration checks, plus a demo-fixture evaluation.
- 🔐 The browser demo makes searches on-device; no account, API key, remote inference, or saved claims are used.
- ⚖️ Keep dataset attribution separate from the MIT license for the project code.

The static and local fixture demo papers, claims, values, and labels are fictional interface fixtures. They are not scientific sources and their scores are not empirical research results. The browser demo's review labels are temporary and disappear when the page is closed or refreshed unless the reviewer explicitly exports a JSON file.

## 🛠️ Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ (primary backend, retrieval, evaluation, review CLI and site build) |
| Server | Flask and Gunicorn for live retrieval; Python standard-library `http.server` for local fixture |
| Retrieval | BM25, unigram TF-IDF, optional Sentence Transformer dense embeddings, reciprocal-rank fusion, optional cross-encoder reranking |
| Interface | HTML, CSS, and vanilla JavaScript |
| Evaluation | SciFact dev split; Recall@k and MRR@k |
| Deployment | Render (free Docker web service), GitHub Pages fallback and GitHub Actions |
| Tests | Python `unittest` and GitHub Actions |

No third-party Python packages are required for the static/local BM25 fixture or core test suite. The live service uses Flask, NumPy, ONNX Runtime and tokenizers (see `requirements-hosted.txt`). For neural experiments, install the pinned optional dependency with `python -m pip install -r requirements-dense.txt`; the selected embedding and reranker models download on first run.

## 🧭 Architecture

The instant GitHub Pages fallback loads the fictional fixture corpus and ranks it locally in the browser. The Render service runs four real ranking methods on the complete SciFact corpus; an integrity-pinned build precomputes normalized 384-dimensional ONNX MiniLM embeddings. The local interface sends a claim to the Python server, which returns BM25 candidates. In both demos, relevance is only a retrieval signal and not a support verdict. SciFact evaluation runs separately over its abstract corpus.

```text
Hosted application
Browser UI → Flask API → BM25 / TF-IDF / MiniLM ONNX / hybrid RRF → SciFact abstracts → Human review

Static fallback
Browser UI → In-browser BM25 → Fictional passages → Human review

Local demo
Browser UI → Local HTTP API → BM25 retrieval → Fictional passages → Human review

Benchmark
SciFact claims + abstracts → lexical / dense / hybrid retrieval → optional reranking → retrieval metrics
```

## 📂 Project Structure

```text
claimscope/
├── app.py                         Local demo server and search API
├── retrieval.py                   Canonical lexical, dense, fusion and reranking implementations
├── claimscope_cli.py              CLI retrieval and review snapshot export
├── review_quality.py              Independent review agreement analysis
├── static/                        Local app browser interface
├── web/                           GitHub Pages browser demo
├── data/
│   ├── demo_corpus.json           Fictional passages for both demos
│   ├── eval_queries.json          Fictional evaluator examples
│   └── SCIFACT_DATA.md            Dataset terms and attribution notes
├── scripts/
│   ├── evaluate_demo.py           Demo-fixture evaluation
│   └── evaluate_scifact.py        SciFact retrieval evaluation
├── tests/                          Retrieval and HTTP checks
├── benchmarks/                     SciFact dev report and metrics
├── .github/workflows/
│   ├── pages.yml                  Publish the browser demo
│   └── tests.yml                  Automated checks on Python 3.10, 3.12, 3.13
├── requirements.txt                No third-party dependencies
├── requirements-dense.txt          Pinned optional neural retrieval dependency
└── README.md
```

## Python-first workflow

The canonical implementations of BM25, TF-IDF, dense retrieval, hybrid ranking, reranking, benchmark evaluation and reviewer-agreement analysis are in Python. The local HTTP app invokes the Python ranker. Use this command-line workflow if no browser is needed:

```bash
python -m claimscope_cli "hybrid retrieval evidence recall" --top-k 3 --output reports/review.json
```

The CLI exports the same evidence snapshot format as the browser review interface. Pass explicit reviewer labels using `--verdict ID=partial` (or supports, contradicts, insufficient) after inspecting returned candidates; unlabeled results remain null. It does not generate a support verdict from a retrieval score. Compare two independent reviews with the existing Python `review_quality.py` tool. Run `python scripts/build_pages.py` to assemble the static demo using Python.

JavaScript is retained for browser rendering and the standalone GitHub Pages BM25 fallback because static hosting cannot execute a server-side Python process. Its ranking is regression-tested against the canonical Python implementation. The hosted fixture is optional; no JavaScript or Node runtime is needed for the Python CLI, API or retrieval benchmarks.

## 🚀 Try the Live Demo

**[Open live ClaimScope](https://claimscope-live.onrender.com/)** · [Service health](https://claimscope-live.onrender.com/api/health) · [Hosted architecture and reproduction](docs/HOSTED.md) · [ONNX dev benchmark](benchmarks/scifact-hosted-onnx-dev-2026-12-19.json)

The free Render deployment uses the real SciFact corpus and real Python lexical/neural inference. Choose BM25, TF-IDF, quantized MiniLM or hybrid RRF, submit a sample claim, inspect source-linked abstract excerpts and record manual verdicts. The app does not persist claims or labels. The public ONNX int8 hybrid achieved **0.8982 Recall@5** (BM25 **0.8719**) on 188 evidence-bearing dev claims and all 5,183 abstracts. This is a distinct measured benchmark, not the original full-precision CrossEncoder result. Public cross-encoder inference is not enabled.

**Verified 19 December 2026:** Render built all 5,183 normalized 384-dimensional embeddings; live BM25, TF-IDF, neural and hybrid searches and manual labeling worked; 36 local Python tests and 3 browser parity tests passed, and [CI](https://github.com/prannoychandola/claimscope/actions/runs/50399486066) passed. Free service cold starts, bounded inference concurrency and shared usage quotas apply.

**Instant fallback:** [GitHub Pages](https://prannoychandola.github.io/claimscope/) runs BM25 entirely in the browser over six fictional passages and needs no server.

## 🖥️ Run Locally

Python 3.10 or newer is required. The local demo uses only the standard library.

**Windows PowerShell**

```powershell
py -3 app.py
```

**macOS / Linux**

```bash
python3 app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Stop the server with `Ctrl+C`. The local demo searches only the fictional six-passage corpus. Claims and review labels are not automatically saved.

### Local HTTP interface

- `GET /api/health`: readiness.
- `POST /api/search`: JSON claim and bounded result count, ranked by the canonical Python BM25 implementation.

See [app.py](app.py) for the request/response contract and [tests/test_app.py](tests/test_app.py) for validation cases. The server is a local research demo, not a public production service.

## 🧪 Checks

Run the project tests and demo fixture evaluation from the repository root:

```bash
python -m unittest discover -s tests -v
python scripts/evaluate_demo.py
```

GitHub Actions runs both commands on Python 3.10, 3.12, and 3.13 for pushes and pull requests. [See the workflow results](https://github.com/prannoychandola/claimscope/actions).

## 📊 SciFact Benchmark

SciFact contains scientific claims paired with evidence documents and sentence-level rationales. ClaimScope's evaluator uses the official dev split, ranks abstracts from the full corpus, and reports retrieval metrics for claims with annotated evidence documents. Claims without gold evidence are counted separately and skipped for retrieval metrics.

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.712 | 0.872 | 0.931 | 0.790 |
| Unigram TF-IDF | 0.626 | 0.869 | 0.905 | 0.734 |
| Dense MiniLM | 0.613 | 0.869 | 0.912 | 0.726 |
| Hybrid RRF | 0.683 | 0.901 | 0.945 | 0.795 |
| Hybrid RRF + CrossEncoder | 0.760 | 0.928 | 0.961 | 0.847 |

This run used 5,183 abstracts and 188 evidence-bearing claims. BM25 and TF-IDF were nearly tied on Recall@5; BM25 ranked the first relevant document higher on average. These are retrieval-only dev-set results, not support/refute classification, hidden test-set results, or state-of-the-art claims. The baseline report includes input SHA-256 hashes in [`benchmarks/scifact-dev-2026-11-12.md`](benchmarks/scifact-dev-2026-11-12.md). The completed [neural and hybrid evaluation](benchmarks/scifact-neural-dev-2026-11-28.md) reports Recall@k, MRR@k, NDCG@k, confidence intervals, paired significance tests, index build time, latency, and memory. It is document retrieval only, not support/refute classification. On this dev run the reranked hybrid improved NDCG@5 from 0.807 to 0.860 (paired randomization p=0.0086); mean BM25 query latency was 22.7 ms versus 8,303.8 ms for reranking. Dense indexing and model loading add setup and resource cost.

### Reproduce the benchmark

1. Download the official [AllenAI SciFact dataset](https://github.com/allenai/scifact) and review its dataset terms.
2. Extract the archive beneath `data/scifact/`. The evaluator locates `corpus.jsonl` and `claims_dev.jsonl` recursively.
3. Run the dev evaluation:

```bash
python scripts/evaluate_scifact.py --data-dir data/scifact --split dev
```

For neural runs, install the optional pinned dependencies first: `python -m pip install -r requirements-dense.txt`. The baseline command compares BM25 and TF-IDF. To include Sentence Transformer dense retrieval and BM25/dense reciprocal-rank fusion, add `--include-neural`. Add `--rerank` to rerank the top 100 hybrid candidates with the configured CrossEncoder. `--profile-sizes` measures index build time, mean/P95 query latency, Python-traced heap, and dense-vector storage bytes at up to three corpus sizes. Dense scoring uses NumPy when available and caches document tokens; cross-encoder inference batches 64 pairs by default. These options reproduce the benchmark and write measurements from your own machine; the linked November 28 report records the completed CPU experiment.

```bash
python scripts/evaluate_scifact.py --data-dir data/scifact --split dev --include-neural --rerank --profile-sizes --output benchmarks/scifact-neural-report.json
```

For a quick setup check, add `--limit 20`. The full evaluation uses the complete abstract corpus. Keep the downloaded dataset local; it is excluded from Git by `.gitignore`.

## ⚖️ Data and Licensing

ClaimScope's code is released under the [MIT License](LICENSE). SciFact has separate terms for its components: the claim annotations use CC BY 4.0, the abstract corpus is attributed to Semantic Scholar S2ORC under ODC-By 1.0, and upstream SciFact code uses Apache 2.0. The dataset is not bundled with this repository. Review [`data/SCIFACT_DATA.md`](data/SCIFACT_DATA.md) and the [upstream license](https://github.com/allenai/scifact/blob/master/LICENSE.md) before redistributing dataset files or derived artifacts.

## 🔬 Method and Limitations

BM25 uses term frequency and document length; TF-IDF ranks sparse unigram vectors by cosine similarity. The local research toolkit also provides optional normalized Sentence Transformer cosine retrieval, BM25/TF-IDF plus dense reciprocal-rank fusion, and a bounded optional cross-encoder reranker. These neural paths are separate from the static browser demo; the Render service provides a separately measured quantized ONNX MiniLM and hybrid implementation. The completed neural SciFact report links the measured configuration, input hashes, retrieval scores, uncertainty and CPU latency. A high retrieval score means lexical relevance, not that a passage supports a claim.

The static GitHub Pages page and local standard-library app use fictional demo passages; the live Render app uses actual SciFact abstracts. Review labels are not persisted automatically. Benchmark scores are from the dev split; the neural report includes query-bootstrap confidence intervals and paired NDCG@5 randomization tests. The official SciFact test labels are not public.

## 👨‍💻 Author

**Prannoy Chandola** · [GitHub](https://github.com/prannoychandola)

## 📜 License

MIT License for ClaimScope code. Dataset terms remain separate; see [Data and Licensing](data/SCIFACT_DATA.md).

**Input and interaction guarantees:** The local API rejects blank claims and invalid limits, including for stopword-only queries. Fusion validates finite weights and unique document IDs within each active ranking; disabling a ranking with zero weight removes it from fusion. Browser searches cannot overlap and the static demo reuses its loaded fixture. These are validation changes, not new benchmark scores.

**Browser/API parity:** The GitHub Pages demo builds a BM25 index once per page and sorts by unrounded scores, matching the Python API. Run `node --test tests/browser_retrieval.test.cjs` with Node.js and Python available to compare both implementations against the same checked-in fictional corpus. These checks also run in CI. The local HTTP endpoint requires JSON and limits request sizes and read time.

### Manual review and agreement

Choose verdicts on the retrieved passages and use **Export review JSON** to download the claim, exact evidence snapshots, rankings, and labels (unreviewed items are null). Nothing is persisted automatically or uploaded. To compare two independent manual reviews of the same evidence, run:

```bash
python review_quality.py reviewer-a.json reviewer-b.json
```

The report validates evidence identity, calculates paired coverage, exact agreement and Cohen's kappa, and lists disagreements by passage ID. Undefined kappa is reported as null. This supports human quality assurance; agreement is not evidence correctness or an automated entailment judgment.
