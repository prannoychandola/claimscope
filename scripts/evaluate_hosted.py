"""Reproduce the separate quantized hosted SciFact dev retrieval benchmark."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hosted_retrieval import HostedCorpus, METHODS, CORPUS_SHA, CLAIMS_SHA, MODEL_REVISION, MODEL_SHA, TOKENIZER_SHA
from scripts.evaluate_scifact import build_labeled_queries, score_retriever

def evaluate(directory):
    started = time.perf_counter()
    corpus = HostedCorpus(directory)
    ready_seconds = time.perf_counter() - started
    labeled, skipped = build_labeled_queries(corpus.dev_claims, set(corpus.docs))
    assert len(labeled) == 188
    methods = {}
    for key, ranker in corpus.rankers.items():
        scores = score_retriever(ranker, labeled, [1, 5, 10])
        print(key, scores.keys(), flush=True)
        per_k = scores["metrics"]
        methods[METHODS[key]] = {"recall_at_5":per_k["5"]["recall"]["mean"],
            "mrr_at_5":per_k["5"]["mrr"]["mean"], "ndcg_at_5":per_k["5"]["ndcg"]["mean"],
            "details":{k:v for k,v in scores.items() if k!="per_query"}}
    return {"dataset":"SciFact 2020 official dev", "documents":len(corpus.docs), "evaluated_claims":len(labeled),
            "skipped_without_gold":skipped, "corpus_sha256":CORPUS_SHA, "claims_sha256":CLAIMS_SHA,
            "model_revision":MODEL_REVISION, "model_sha256":MODEL_SHA, "tokenizer_sha256":TOKENIZER_SHA,
            "model":"all-MiniLM-L6-v2 quantized ONNX quint8 AVX2, mean pooled, L2 normalized, max length 256",
            "lexical_fusion":"equal-weight BM25 + MiniLM cosine RRF, candidate depth 100, k=60",
            "load_seconds_local":round(ready_seconds,3), "peak_rss_mib_local":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
            "methods":methods,"notice":"Dev-set evidence-document retrieval only. This is a separate quantized experiment, not the original full-precision or CrossEncoder run. Local CPU latency is not Render service latency."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",default="hosted-data")
    p.add_argument("--output",default="benchmarks/scifact-hosted-onnx-dev-2026-12-19.json")
    args=p.parse_args()
    result=evaluate(args.data_dir)
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:{n:v for n,v in m.items() if n!="details"} for k,m in result["methods"].items()}),flush=True)
