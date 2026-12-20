"""Summarise the evaluation ladder with honest statistics.

For each step of the ladder (eval/run_ladder.sh) and each question set it prints:

  correct      answerable questions fully right: mean over the repeated runs, and the range
  95% CI       Wilson interval for the majority result (right in at least 2 of 3 runs);
               with 40 questions it is about +-11 points, with 101 about +-6
  declined     unanswerable questions declined (mean over runs)
  seconds      per question, search + answer
  vs previous  exact McNemar test against the step before, on the same questions (majority
               results). p < 0.05 means the difference is unlikely to be chance.

Answers are scored with the current scorer and answer keys, so a fix applies to every
run.

    python eval/report.py            # development and held-out sets
    python eval/report.py --sets dev
    python eval/report.py --sets test test_up2 test_sn
    python eval/report.py --variants # candidate changes on the second development set
                                     # (eval/run_variants.sh), each against the full pipeline
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.evaluation import quick_eval  # noqa: E402

RUNGS = [
    ("L0_naive", "Naive RAG: pypdf text, 1000/200 chunks, top-5 meaning search"),
    ("L1_naive_parsed", "+ exact reader (same naive chunks and search)"),
    ("L2_structured", "+ structured index (sections, tables, figures), meaning search only"),
    ("L3_words", "+ word search (hybrid)"),
    ("L4_reranker", "+ reranker and exact look-ups"),
    ("L5_full", "+ table rows and whole examples (full pipeline)"),
    ("L6_calc", "+ calculator (model writes the sum, code works it out)"),
    ("L7_units", "+ calculator with units, a unit check and stating the result"),
]
# heldout: the one out-of-the-box run (commit f4c38cf, before book profiles existed).
# heldout_setup: the same frozen questions after the open book got its profile.
# test: the test set's one run on two unseen books (eval/run_testset.sh), each book alone
# and both together.
SETS = {"dev": ["book", "book_hard"], "heldout": ["heldout"],
        "heldout_setup": ["heldout_setup"],
        "test_up2": ["test_up2"], "test_sn": ["test_sn"], "test": ["test_up2", "test_sn"],
        "dev3_up2": ["dev3_up2"], "dev3_sn": ["dev3_sn"], "dev3": ["dev3_up2", "dev3_sn"]}
QUESTIONS = {"book": "eval/questions_book.json", "book_hard": "eval/questions_book_hard.json",
             "heldout": "eval/heldout/questions_heldout.json",
             "heldout_setup": "eval/heldout/questions_heldout.json",
             "dev2": "eval/dev_up1/questions_dev_up1.json",
             "test_up2": "eval/testset/questions_up2.json",
             "test_sn": "eval/testset/questions_sn.json",
             "dev3_up2": "eval/dev3/questions_dev3_up2.json",
             "dev3_sn": "eval/dev3/questions_dev3_sn.json"}
VARIANTS = [
    ("naive", "Naive RAG (for scale)"),
    ("full", "Full pipeline"),
    ("printed", "+ give the book's printed result"),
    ("quote", "+ quote the evidence, then answer"),
    ("answer9b", "+ 9B answer model (qwen3.5:latest)"),
    ("calc1", "+ calculator, first version (no math. prefix, 'rounded sensibly')"),
    ("calc", "+ calculator (model writes the sum, code works it out)"),
    ("units", "+ calculator with units, a unit check and stating the result"),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(a: List[bool], b: List[bool]) -> Optional[float]:
    """Exact two-sided McNemar test (binomial test on the questions where the two differ)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return None
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def questions(set_name: str) -> List[Dict]:
    return json.loads(Path(QUESTIONS[set_name]).read_text(encoding="utf-8"))


def verdict(scorer, q: Dict, answer: str) -> bool:
    if q.get("unanswerable"):
        return scorer.declined(answer)
    if scorer is quick_eval:
        return bool(q["key_facts"]) and all(
            quick_eval.has_fact(answer, a, q["key_facts"], q["question"]) for a in q["key_facts"])
    return bool(q["key_facts"]) and all(scorer.has_fact(answer, a) for a in q["key_facts"])


def load(set_names: List[str], rung: str) -> Optional[List[Dict]]:
    """One list of scored rows per repeat, the set files concatenated in a fixed order."""
    repeats = []
    for i in range(1, 10):
        rows = []
        for s in set_names:
            path = Path(f"eval/runs/{s}_{rung}_r{i}.json")
            if not path.exists():
                rows = None
                break
            qs = questions(s)
            for q, r in zip(qs, json.loads(path.read_text(encoding="utf-8"))["rows"]):
                rows.append({"ok": verdict(quick_eval, q, r["answer"]),
                             "unanswerable": bool(q.get("unanswerable")),
                             "type": q.get("type", ""),
                             "seconds": r["retrieval_s"] + r["answer_s"]})
        if rows is None:
            break
        repeats.append(rows)
    return repeats or None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--variants", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.variants:
        report_variants()
        return
    for set_key in args.sets:
        print(f"\n### {set_key}\n")
        print("| Step | Correct (mean, range) | 95% CI "
              "| Declined | Seconds | vs previous |")
        print("|---|---|---|---|---|---|")
        previous = None
        for rung, label in RUNGS:
            repeats = load(SETS[set_key], rung)
            if not repeats:
                continue
            answerable = [i for i, r in enumerate(repeats[0]) if not r["unanswerable"]]
            unanswerable = [i for i, r in enumerate(repeats[0]) if r["unanswerable"]]
            n = len(answerable)
            counts = [sum(rows[i]["ok"] for i in answerable) for rows in repeats]
            majority = [sum(rows[i]["ok"] for rows in repeats) * 2 > len(repeats)
                        for i in answerable]
            low, high = wilson(sum(majority), n)
            declines = sum(sum(rows[i]["ok"] for i in unanswerable) for rows in repeats) \
                / len(repeats)
            seconds = sum(r["seconds"] for rows in repeats for r in rows) \
                / sum(len(rows) for rows in repeats)
            mean = sum(counts) / len(counts)
            spread = f"{min(counts)}–{max(counts)}" if len(counts) > 1 else "1 run"
            versus = ""
            if previous is not None:
                p = mcnemar(previous, majority)
                versus = "no difference" if p is None else f"p = {p:.3f}"
            print(f"| {label} | {mean:.1f}/{n} ({mean / n:.0%}), {spread} | "
                  f"{low:.0%}–{high:.0%} | {declines:.1f}/{len(unanswerable)} | "
                  f"{seconds:.1f} | {versus} |")
            previous = majority


def summarise(repeats: List[List[Dict]]) -> Dict:
    answerable = [i for i, r in enumerate(repeats[0]) if not r["unanswerable"]]
    unanswerable = [i for i, r in enumerate(repeats[0]) if r["unanswerable"]]
    counts = [sum(rows[i]["ok"] for i in answerable) for rows in repeats]
    majority = [sum(rows[i]["ok"] for rows in repeats) * 2 > len(repeats) for i in answerable]
    examples = [i for i in answerable if repeats[0][i]["type"] == "example"]
    return {
        "n": len(answerable), "counts": counts, "majority": majority,
        "mean": sum(counts) / len(counts),
        "examples": (sum(sum(rows[i]["ok"] for i in examples) for rows in repeats)
                     / len(repeats), len(examples)),
        "declined": (sum(sum(rows[i]["ok"] for i in unanswerable) for rows in repeats)
                     / len(repeats), len(unanswerable)),
        "seconds": sum(r["seconds"] for rows in repeats for r in rows)
        / sum(len(rows) for rows in repeats),
    }


def report_variants() -> None:
    print("\n### Candidate changes, second development set\n")
    print("| Variant | Correct (mean, range) | 95% CI "
          "| Worked examples | Declined | Seconds | vs full: won / lost, p |")
    print("|---|---|---|---|---|---|---|")
    base = load(["dev2"], "full")
    base_majority = summarise(base)["majority"] if base else None
    for variant, label in VARIANTS:
        repeats = load(["dev2"], variant)
        if not repeats:
            continue
        r = summarise(repeats)
        n, mean, counts = r["n"], r["mean"], r["counts"]
        low, high = wilson(sum(r["majority"]), n)
        versus = ""
        if base_majority is not None and variant != "full":
            won = sum(b and not a for a, b in zip(base_majority, r["majority"]))
            lost = sum(a and not b for a, b in zip(base_majority, r["majority"]))
            p = mcnemar(base_majority, r["majority"])
            versus = f"{won} / {lost}, " + ("no difference" if p is None else f"p = {p:.3f}")
        spread = f"{min(counts)}–{max(counts)}" if len(counts) > 1 else "1 run"
        ex, n_ex = r["examples"]
        dec, n_dec = r["declined"]
        print(f"| {label} | {mean:.1f}/{n} ({mean / n:.0%}), {spread} "
              f"| {low:.0%}–{high:.0%} "
              f"| {ex:.1f}/{n_ex} | {dec:.1f}/{n_dec} | {r['seconds']:.1f} | {versus} |")


if __name__ == "__main__":
    main()
