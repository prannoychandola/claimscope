"""Python-only search and explicit human-review export for the demo corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import rank_evidence
from review_quality import LABELS, read_review


def review_session(claim, top_k=5, verdicts=None):
    if not isinstance(claim,str) or not claim.strip() or len(claim)>2000:
        raise ValueError("Claim must be nonempty text up to 2,000 characters.")
    candidates=rank_evidence(claim.strip(),top_k)
    verdicts={} if verdicts is None else verdicts
    ids={row["id"] for row in candidates}
    if not set(verdicts).issubset(ids) or any(label not in LABELS for label in verdicts.values()):
        raise ValueError("Review labels must refer to returned candidates and valid manual verdicts.")
    # Same portable export schema as the existing browser review interface.
    payload={"schema_version":1,"corpus":"fictional demo corpus","claim":claim.strip(),"method":"BM25",
             "candidates":[{"id":row["id"],"rank":rank,"title":row["title"],"section":row["section"],
                            "text":row["text"],"retrieval_score":row["retrieval_score"],
                            "verdict":verdicts.get(row["id"])} for rank,row in enumerate(candidates,1)]}
    read_review(payload)
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__,
        epilog="Relevance scores do not establish support. Every verdict is supplied by the reviewer.")
    parser.add_argument("claim")
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--verdict",action="append",default=[],metavar="ID=LABEL",
                        help="Optional explicit human verdict: supports, contradicts, partial, insufficient.")
    parser.add_argument("--output",type=Path,help="Write a new review JSON; otherwise print to stdout.")
    args=parser.parse_args()
    labels={}
    try:
        for argument in args.verdict:
            doc_id,separator,label=argument.partition("=")
            if not separator or not doc_id or doc_id in labels:
                raise ValueError("Provide distinct ID=LABEL arguments.")
            labels[doc_id]=label
        session=review_session(args.claim,args.top_k,labels)
    except (TypeError,ValueError) as exc:
        parser.error(str(exc))
    content=json.dumps(session,ensure_ascii=False,indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf-8") as handle:handle.write(content)
    else:
        print(content,end="")


if __name__=="__main__":main()
