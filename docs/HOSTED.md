# ClaimScope live Python retrieval

The hosted Docker application uses the original canonical Python BM25 and TF-IDF implementations, plus the official MiniLM ONNX int8 model. The public corpus is **5,183 SciFact abstracts**. Both corpus and dev-claim file hashes match the previously documented benchmark. The build fetches the upstream archive, reads only the two named files, verifies their SHA-256 hashes, and downloads a pinned MiniLM model/tokenizer revision (also SHA-256 checked). It prepares the 384-dimensional normalized embeddings, with an ID and provenance manifest, before runtime. The corpus and model are not committed to Git.

The application serves BM25, TF-IDF, int8 MiniLM cosine and BM25 + int8 MiniLM RRF. The model uses attention-masked mean pooling, L2 normalization, and truncation at 256 tokens. Cross-encoder reranking remains in the separate original full-precision offline experiment. Exact abstract sentence windows are selected with query-word overlap; that heuristic does not constitute entailment detection or an annotated rationale. Human review stays browser-local unless exported. ClaimScope does not fact-check, diagnose, provide clinical guidance, or automatically verify scientific claims.

## Reproduce

```bash
pip install -r requirements-hosted.txt
python scripts/prepare_hosted_data.py
python scripts/evaluate_hosted.py
gunicorn --bind 127.0.0.1:10000 --workers 1 --threads 2 'hosted_app:create_app()'
```

The separate hosted dev benchmark measures 188 evidence-bearing claims over the same 5,183 abstracts: BM25 Recall@5 0.8719; TF-IDF 0.8690; quantized MiniLM 0.8632; quantized hybrid 0.8982. See the checked-in JSON report for confidence intervals, retrieval metrics and local CPU latency. The original full-precision hybrid + CrossEncoder Recall@5 0.928 is **not** the public quantized model's result.

The free Render service uses a single CPU worker, bounded body/result sizes, a single concurrent retrieval, and 30 searches per minute globally. Queries/reviews are not stored by the app. Do not submit confidential text. Shared workspace free instance-hour and bandwidth limits, cold starts, and transient outages apply. The static GitHub Pages demo remains available.

Dataset: Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020. [SciFact](https://github.com/allenai/scifact); sample claim annotations CC BY 4.0; abstract corpus Semantic Scholar S2ORC under ODC-By 1.0 ([upstream license](https://github.com/allenai/scifact/blob/master/LICENSE.md)). Model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41; see the upstream model card and model license.
