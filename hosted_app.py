"""Bounded public Flask service; existing local and static demos stay unchanged."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from hosted_retrieval import HostedCorpus, METHODS, CORPUS_SHA, MODEL_REVISION
from retrieval import tokenize

ROOT = Path(__file__).resolve().parent

def create_app(corpus=None):
    if corpus is None:
        corpus = HostedCorpus(os.getenv("CLAIMSCOPE_DATA_DIR", str(ROOT / "hosted-data")))
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 16_384
    search_slot = BoundedSemaphore(1)
    slots = deque()
    limit_lock = Lock()

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def large(_error):
        return jsonify(error="Request must be at most 16 KB"), 413

    @app.get("/")
    def home():
        return send_from_directory(ROOT / "hosted_web", "index.html")

    @app.get("/app.js")
    def js():
        return send_from_directory(ROOT / "hosted_web", "app.js")

    @app.get("/styles.css")
    def styles():
        return send_from_directory(ROOT / "hosted_web", "styles.css")

    @app.get("/review.js")
    def reviews():
        return send_from_directory(ROOT / "web", "review.js")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", documents=len(corpus.docs), corpus="SciFact 2020", methods=METHODS,
                       corpus_sha256=CORPUS_SHA, model_revision=MODEL_REVISION)

    @app.get("/api/config")
    def config():
        # Fixed public dev-claim IDs; their labels/evidence are not sent to the UI.
        sample_ids = (1, 3, 36)
        samples = [{"id": c["id"], "text": c["claim"]} for c in corpus.dev_claims if c.get("id") in sample_ids]
        report_file = ROOT / "benchmarks" / "scifact-hosted-onnx-dev-2026-12-19.json"
        benchmark = json.loads(report_file.read_text()) if report_file.is_file() else None
        return jsonify(documents=len(corpus.docs), samples=samples, methods=METHODS,
                       corpus="SciFact 2020", corpus_sha256=CORPUS_SHA, model_revision=MODEL_REVISION,
                       hosted_benchmark=benchmark)

    @app.post("/api/search")
    def search():
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json"), 415
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send a JSON object"), 400
        claim, method, top_k = data.get("claim"), data.get("method", "hybrid"), data.get("top_k", 5)
        if (not isinstance(claim, str) or not claim.strip() or len(claim) > 2000
                or not tokenize(claim) or not isinstance(method, str) or method not in METHODS
                or isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10):
            return jsonify(error="Provide a non-empty claim, a supported method and a result count of 1–10"), 400
        # One inference per free CPU, bounded global throughput without storing claims or IP addresses.
        if not search_slot.acquire(blocking=False):
            return jsonify(error="The free demo is handling another query. Please retry shortly."), 429, {"Retry-After": "3"}
        try:
            with limit_lock:
                now = monotonic()
                while slots and slots[0] <= now - 60:
                    slots.popleft()
                if len(slots) >= 30:
                    return jsonify(error="Demo request capacity reached. Retry in a minute."), 429, {"Retry-After": "60"}
                slots.append(now)
            start = monotonic()
            candidates = corpus.candidates(claim.strip(), method, top_k)
            return jsonify(claim=claim.strip(), candidates=candidates, method=METHODS[method], method_id=method,
                           corpus="SciFact 2020", corpus_sha256=CORPUS_SHA, model_revision=MODEL_REVISION,
                           elapsed_ms=round((monotonic()-start)*1000),
                           notice="Retrieval ranks relevance; it does not verify scientific claims or provide medical advice.")
        finally:
            search_slot.release()

    return app
