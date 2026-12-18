"""Compare independent manual reviews of exactly the same evidence snapshot."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from hosted_retrieval import CORPUS_SHA

LABELS = ("supports", "contradicts", "partial", "insufficient")


def read_review(payload: dict) -> tuple[str, dict]:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1 or payload.get("corpus") not in ("fictional demo corpus", "SciFact 2020"):
        raise ValueError("Unsupported review format.")
    if payload["corpus"] == "SciFact 2020" and payload.get("corpus_sha256") != CORPUS_SHA:
        raise ValueError("Unknown SciFact corpus revision.")
    claim = payload.get("claim")
    candidates = payload.get("candidates")
    if not isinstance(claim, str) or not claim.strip() or not isinstance(candidates, list):
        raise ValueError("Review requires a claim and candidate list.")
    indexed = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Invalid review candidate.")
        doc_id = candidate.get("id")
        if not isinstance(doc_id, str) or not doc_id or doc_id in indexed:
            raise ValueError("Candidate IDs must be nonempty and unique.")
        if candidate.get("verdict") not in (*LABELS, None):
            raise ValueError("Invalid manual verdict.")
        if any(not isinstance(candidate.get(field), str) for field in ("title", "section", "text")):
            raise ValueError("Evidence snapshot is incomplete.")
        indexed[doc_id] = candidate
    return claim, indexed


def compare_reviews(first: dict, second: dict) -> dict:
    claim_a, a = read_review(first)
    claim_b, b = read_review(second)
    if first.get("corpus") != second.get("corpus") or claim_a != claim_b or set(a) != set(b):
        raise ValueError("Reviews must cover the same claim and candidate IDs.")
    for doc_id in a:
        if any(a[doc_id][field] != b[doc_id][field] for field in ("title", "section", "text")):
            raise ValueError("Reviews refer to different evidence snapshots.")
    pairs = [(doc_id, a[doc_id].get("verdict"), b[doc_id].get("verdict")) for doc_id in sorted(a)]
    paired = [(doc_id, left, right) for doc_id, left, right in pairs if left is not None and right is not None]
    n = len(paired)
    matrix = {left: {right: 0 for right in LABELS} for left in LABELS}
    for _, left, right in paired:
        matrix[left][right] += 1
    first_counts = Counter(left for _, left, _ in paired)
    second_counts = Counter(right for _, _, right in paired)
    agreement = sum(left == right for _, left, right in paired) / n if n else None
    chance = sum(first_counts[label] * second_counts[label] for label in LABELS) / (n*n) if n else None
    kappa = (agreement - chance) / (1 - chance) if n and chance < 1 else None
    return {
        "candidate_count": len(pairs), "paired_count": n,
        "first_reviewed": sum(left is not None for _, left, _ in pairs),
        "second_reviewed": sum(right is not None for _, _, right in pairs),
        "paired_coverage": n / len(pairs) if pairs else None,
        "observed_agreement": agreement, "cohens_kappa": kappa, "confusion_matrix": matrix,
        "disagreements": [{"id": doc_id, "first": left, "second": right}
                           for doc_id, left, right in paired if left != right],
        "notice": "Agreement measures consistency, not correctness; unpaired candidates are excluded. Kappa is null when undefined.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    try:
        result = compare_reviews(json.loads(args.first.read_text(encoding="utf-8")),
                                 json.loads(args.second.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
