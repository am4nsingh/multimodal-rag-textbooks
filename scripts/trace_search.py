"""Show where the right page gets lost during search.

For each question with known pages, prints the best rank of a correct page in the
meaning-based search (bge-m3), in the word search (BM25), after both are combined, and
after the reranker, with the reranker's score. "-" means it was not there at all.

    python scripts/trace_search.py                       # all test questions
    python scripts/trace_search.py --only "Navier"       # questions containing a word
    python scripts/trace_search.py -q "What is ...?" --pages 331
    python scripts/trace_search.py --only viscosity -v   # also list what ranked on top
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.retriever.hybrid_retriever import (  # noqa: E402
    HybridRetrieverPipeline,
    file_sha256,
    rerank_text,
    weighted_rrf,
)
from src.retriever.parsing import pages_from_metadata  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", default="sample.pdf")
    ap.add_argument("--questions", default="eval/questions_book.json")
    ap.add_argument("--only")
    ap.add_argument("-q", "--question")
    ap.add_argument("--pages", type=int, nargs="*", default=[])
    ap.add_argument("--depth", type=int, default=100, help="how deep to look")
    ap.add_argument("--candidates", type=int, default=40, help="how many the reranker reads")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.question:
        questions = [{"question": args.question, "relevant_pages": args.pages}]
    else:
        questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
        questions = [q for q in questions if q["relevant_pages"]
                     and (not args.only or args.only.lower() in q["question"].lower())]

    pipe = HybridRetrieverPipeline(load_config())
    sources = [file_sha256(args.pdf)[:16]]
    print("meaning  words  combined  reranked  score   question")
    for q in questions:
        text, gold = q["question"], set(q["relevant_pages"])
        dense = pipe._dense_rankings([text], sources, args.depth, False)[0]
        sparse = pipe._sparse_rankings([text], sources, args.depth, False)[0]
        rcfg = pipe.config["retrieval"]
        fused = weighted_rrf([(dense, rcfg["vector_weight"]), (sparse, rcfg["bm25_weight"])])
        by_key = {k: d for k, d in zip(fused, pipe.docstore.mget(fused)) if d is not None}

        def rank(keys):
            return next((i for i, k in enumerate(keys, 1) if k in by_key
                         and gold & set(pages_from_metadata(by_key[k].metadata))), None)

        top = [k for k in fused[:args.candidates] if k in by_key]
        scores = dict(zip(top, pipe.reranker.score(
            text, [rerank_text(by_key[k], text) for k in top])))
        order = sorted(top, key=lambda k: -scores[k])
        r = rank(order)
        best = f"{scores[order[r - 1]]:.3f}" if r else "  -  "
        print(f"{rank(dense) or '-':>7}  {rank(sparse) or '-':>5}  {rank(fused) or '-':>8}  "
              f"{r or '-':>8}  {best}   {text[:90]}")
        if args.verbose:
            for i, k in enumerate(order[:8], 1):
                md = by_key[k].metadata
                body = md.get("caption") or md.get("summary") or by_key[k].page_content
                print(f"      {i}. {scores[k]:.3f} {md['data_type']:5} p{pages_from_metadata(md)} "
                      f"{md.get('section', '')[-40:]} | {body[:90]!r}")


if __name__ == "__main__":
    main()
