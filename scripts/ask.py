"""Ask one question from the command line and see every step.

    python scripts/ask.py "What does Eq. 2.7 state?"
    python scripts/ask.py --context "How thick is the laminar boundary layer?"

Prints the passages that were found (score, page, section), the answer and the timings.
``--context`` also prints the exact text given to the model. If the right page is not in
the list, the problem is retrieval; if it is there and the answer is still wrong, the
problem is the prompt or the model.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--pdf", default="sample.pdf")
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value")
    parser.add_argument("--context", action="store_true", help="Print what the model reads")
    parser.add_argument("--no-answer", action="store_true", help="Only show what is retrieved")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    from src.config import load_config
    from src.evaluation.quick_eval import apply_settings, build_chain
    from src.retriever.parsing import pages_from_metadata

    chain, _ = build_chain(apply_settings(load_config(), args.set), args.pdf)
    chain.retrieve("warm up")
    t0 = time.perf_counter()
    docs = chain.retrieve(args.question)
    t1 = time.perf_counter()
    print(f"\nFound {len(docs)} sources in {t1 - t0:.1f} s")
    for i, d in enumerate(docs, 1):
        md = d.metadata
        how = "exact look-up" if md.get("exact_match") else f"score {md.get('rerank_score', 0):.3f}"
        title = (md.get("caption") or md.get("section", "").split(" > ")[-1])[:70]
        print(f"  S{i} {md['data_type']:5} p.{pages_from_metadata(md)} {how:15} {title}")
    prep = chain.prepare_from_docs(args.question, docs)
    if args.context:
        print("\n--- text given to the model ---\n" + prep.context)
    if not args.no_answer:
        answer = chain.generate(prep)
        print(f"\n{answer}\n\n(answered in {time.perf_counter() - t1:.1f} s)")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
