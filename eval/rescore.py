"""Re-score saved runs with the current answer keys and print the comparison table.

The answers in eval/runs/*.json are kept as they were; only the scoring is redone, so a key
that was widened later (a second accepted spelling) applies to every run alike.

    python eval/rescore.py                       # the settings comparison (Markdown table)
    python eval/rescore.py --show book_hard_top5 # also list that run's failures
    python eval/rescore.py --runs before after   # your own runs, saved as
                                                 # <set>_before.json and <set>_after.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.quick_eval import declined, has_fact  # noqa: E402

SETS = {"book": "eval/questions_book.json", "book_hard": "eval/questions_book_hard.json"}
RUNS = ["top5", "top3", "top2", "top5_trim", "top3_trim", "no_examples", "no_rows"]


def score(set_name: str, run: str):
    path = Path(f"eval/runs/{set_name}_{run}.json")
    if not path.exists():
        return None
    questions = json.loads(Path(SETS[set_name]).read_text(encoding="utf-8"))
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    out = []
    for q, r in zip(questions, rows):
        assert q["question"] == r["question"], path
        if q.get("unanswerable"):
            ok = declined(r["answer"])
        else:
            ok = all(has_fact(r["answer"], alts) for alts in q["key_facts"])
        out.append({**r, "ok": ok, "unanswerable": bool(q.get("unanswerable")),
                    "key_facts": q.get("key_facts")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="list the failures of one run, e.g. book_hard_top5")
    ap.add_argument("--runs", nargs="*", default=RUNS, help="run names without the set prefix")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    print("| Setting | Answerable correct | Declined when not in book "
          "| Context (characters) | Seconds per question |")
    print("|---|---|---|---|---|")
    for run in args.runs:
        rows = [r for s in SETS for r in (score(s, run) or [])]
        if not rows:
            continue
        real = [r for r in rows if not r["unanswerable"]]
        none = [r for r in rows if r["unanswerable"]]
        seconds = statistics.mean(r["retrieval_s"] + r["answer_s"] for r in rows)
        context = statistics.mean(r["context_chars"] for r in rows)
        print(f"| {run} | {sum(r['ok'] for r in real)}/{len(real)} "
              f"({sum(r['ok'] for r in real) / len(real):.0%}) | "
              f"{sum(r['ok'] for r in none)}/{len(none)} | {context:,.0f} | {seconds:.1f} |")

    if args.show:
        set_name = next(s for s in sorted(SETS, key=len, reverse=True)
                        if args.show.startswith(s + "_"))
        run = args.show[len(set_name) + 1:]
        for r in score(set_name, run) or []:
            if not r["ok"]:
                print(f"\n- {r['type']}: {r['question']}\n  needs {r['key_facts']}, pages used "
                      f"{r['pages']}\n  {r['answer'][:500]!r}")


if __name__ == "__main__":
    main()
