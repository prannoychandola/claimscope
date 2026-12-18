"""Fetch integrity-pinned upstream files and produce a normalized dense index."""
from __future__ import annotations
import argparse
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hosted_retrieval import (CORPUS_SHA, CLAIMS_SHA, MODEL_SHA, TOKENIZER_SHA, MODEL_REVISION,
                              OnnxMiniLM, documents, document_text, digest, verify)

SOURCE = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
MODEL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{MODEL_REVISION}/"

def fetch(url, limit):
    req = urllib.request.Request(url, headers={"User-Agent": "ClaimScope-reproducible-build/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response:
        blob = response.read(limit + 1)
    if len(blob) > limit:
        raise ValueError("Unexpected upstream download size")
    return blob

def prepare(directory):
    import numpy as np
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    files = (("corpus.jsonl", CORPUS_SHA), ("claims_dev.jsonl", CLAIMS_SHA))
    if any(not (root / name).exists() for name, _ in files):
        with tarfile.open(fileobj=io.BytesIO(fetch(SOURCE, 16_000_000)), mode="r:gz") as archive:
            for name, _ in files:
                member = archive.getmember("data/" + name)
                if not member.isfile() or member.size > 20_000_000:
                    raise ValueError("Unexpected corpus archive member")
                (root / name).write_bytes(archive.extractfile(member).read())
    for name, sha in files:
        verify(root / name, sha)
    for name, path, sha, size in (("minilm.onnx", "onnx/model_quint8_avx2.onnx", MODEL_SHA, 32_000_000),
                                  ("tokenizer.json", "tokenizer.json", TOKENIZER_SHA, 2_000_000)):
        if not (root / name).exists():
            (root / name).write_bytes(fetch(MODEL + path, size))
        verify(root / name, sha)

    docs = documents(root)
    ids = list(docs)
    texts = [document_text(d) for d in docs.values()]
    embedder = OnnxMiniLM(root, threads=int(os.getenv("ORT_THREADS", "2")))
    vectors = np.empty((len(ids), 384), dtype=np.float32)
    # Sorting by approximate length reduces padding, but indices retain corpus order.
    order = sorted(range(len(ids)), key=lambda i: len(texts[i]))
    for first in range(0, len(order), 16):
        ids_batch = order[first:first+16]
        vectors[ids_batch] = embedder.encode([texts[i] for i in ids_batch])
        if first % 800 == 0:
            print(f"Embedded {first}/{len(ids)}", flush=True)
    np.save(root / "embeddings.npy", vectors, allow_pickle=False)
    (root / "embeddings.json").write_text(json.dumps({"corpus_sha256": CORPUS_SHA, "model_sha256": MODEL_SHA,
        "tokenizer_sha256": TOKENIZER_SHA, "embeddings_sha256": digest(root / "embeddings.npy"), "ids": ids}))
    print(f"Prepared {len(ids)} normalized 384-dimensional embeddings", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="hosted-data")
    prepare(parser.parse_args().directory)
