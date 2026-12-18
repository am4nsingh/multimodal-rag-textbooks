"""Measure search on its own: does a page with the answer reach the model, and how high?

For every answerable question it finds the rank of the first source that is on an evidence
page (where a required fact is printed) at each stage:

  meaning    bge-m3 search over the indexed pieces (passages, tables, figures)
  words      BM25 word search
  combined   both lists merged (weighted reciprocal rank fusion)
  reranked   the reranker's order of the combined candidates
  final      what the answering model is given (after exact look-ups, example joining and
             the context budget); at most 5 sources
  naive / naive_parsed   the baselines' top-20 meaning search (see src/evaluation/baseline.py)

and reports recall@5, recall@20 (share of questions with an evidence page in the top 5 / 20)
and MRR (mean of 1/rank of the first evidence page within the top 20; 0 if none). No answer
model is used, so this is deterministic and takes a few minutes.

    python eval/search_metrics.py --pdf sample.pdf --name dev \
        eval/questions_book.json eval/questions_book_hard.json
    python eval/search_metrics.py --pdf books/university-physics-volume-1.pdf \
        eval/heldout/questions_heldout.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.evaluation.quick_eval import gold_pages  # noqa: E402
from src.retriever.hybrid_retriever import (  # noqa: E402
    HybridRetrieverPipeline,
    file_sha256,
    rerank_text,
    weighted_rrf,
)
from src.retriever.parsing import pages_from_metadata  # noqa: E402

DEPTH = 20
STAGES = ["naive", "naive_parsed", "meaning", "words", "combined", "reranked", "final"]


def first_hit(docs, gold) -> Optional[int]:
    return next((i for i, d in enumerate(docs, 1)
                 if d is not None and gold & set(pages_from_metadata(d.metadata))), None)


def stage_ranks(pipe, naive: Dict, question: str, gold: set, sources: List[str]) -> Dict:
    rcfg = pipe.config["retrieval"]
    dense = pipe._dense_rankings([question], sources, DEPTH, False)[0]
    sparse = pipe._sparse_rankings([question], sources, DEPTH, False)[0]
    fused = weighted_rrf([(dense, rcfg["vector_weight"]), (sparse, rcfg["bm25_weight"])])
    cands = [k for k in fused[: rcfg["candidate_k"]]]
    docs = dict(zip(cands, pipe.docstore.mget(cands)))
    docs.update(zip(dense, pipe.docstore.mget(dense)))
    docs.update(zip(sparse, pipe.docstore.mget(sparse)))
    scored = [k for k in cands if docs.get(k) is not None]
    scores = dict(zip(scored, pipe.reranker.score(
        question, [rerank_text(docs[k], question) for k in scored])))
    reranked = sorted(scored, key=lambda k: -scores[k])
    ranks = {
        "meaning": first_hit([docs.get(k) for k in dense], gold),
        "words": first_hit([docs.get(k) for k in sparse], gold),
        "combined": first_hit([docs.get(k) for k in fused[:DEPTH]], gold),
        "reranked": first_hit([docs[k] for k in reranked[:DEPTH]], gold),
        "final": first_hit(pipe.retrieve(question, source_ids=sources), gold),
    }
    for mode, retriever in naive.items():
        ranks[mode] = first_hit(retriever.ranked(question, DEPTH), gold)
    return ranks


def summarise(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    out = {}
    for stage in STAGES:
        ranks = [r["ranks"][stage] for r in rows if stage in r["ranks"]]
        if not ranks:
            continue
        n = len(ranks)
        out[stage] = {
            "recall@5": round(sum(1 for x in ranks if x and x <= 5) / n, 3),
            "recall@20": round(sum(1 for x in ranks if x and x <= 20) / n, 3),
            "mrr": round(sum(1 / x for x in ranks if x and x <= 20) / n, 3),
            "n": n,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--pdf", default="sample.pdf")
    ap.add_argument("--name", help="output name (default: from the first question file)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")

    from src.evaluation.baseline import NaiveRetriever
    from src.llm import make_llm

    config = load_config()
    pipe = HybridRetrieverPipeline(config)
    source = file_sha256(args.pdf)[:16]
    # The models are only needed to match the saved index (and to build the parsed baseline
    # from cached answers); no answers are generated here.
    text, vision = make_llm(config, "text"), make_llm(config, "vision")
    pipe.build_index(args.pdf, text, vision)
    naive = {m: NaiveRetriever(pipe, args.pdf, source, m, text, vision)
             for m in ("naive", "naive_parsed")}
    rows = []
    for path in args.questions:
        for q in json.loads(Path(path).read_text(encoding="utf-8")):
            gold = set(gold_pages(q))
            if q.get("unanswerable") or not gold:
                continue
            rows.append({"question": q["question"], "gold": sorted(gold),
                         "ranks": stage_ranks(pipe, naive, q["question"], gold, [source])})
    summary = summarise(rows)
    print(f"| Stage | recall@5 | recall@20 | MRR |  (n = {len(rows)})\n|---|---|---|---|")
    for stage, m in summary.items():
        r20 = "-" if stage == "final" else f"{m['recall@20']:.0%}"
        print(f"| {stage} | {m['recall@5']:.0%} | {r20} | {m['mrr']:.2f} |")
    name = args.name or Path(args.questions[0]).stem
    out = Path("eval/runs") / f"search_{name}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
