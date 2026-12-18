"""Find the evidence pages of the development questions: where a required fact is printed.

The development sets list "relevant pages" (pages about the topic). Search is measured
against the stricter *evidence* pages. For each question this script looks for the
required facts in the printed text of the listed pages and their neighbours (text, tables,
labels in figures, from the saved page reading), and proposes the pages where at least one
fact is printed. Questions where nothing is found are printed for a person to check; the
decided pages are written to the question file as ``evidence_pages`` (with ``--write``).

    python eval/find_evidence.py eval/questions_book_hard.json [--write]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.quick_eval import has_fact  # noqa: E402

PARSE = Path("data/index/parse/8eda7335c2483b6d_v8_min120_p40")


def page_texts() -> dict:
    pages: dict = {}
    for f in sorted(PARSE.glob("pages_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for b in d["blocks"]:
            pages.setdefault(int(b["page"]), []).append(b["text"])
        for t in d["tables"]:
            pages.setdefault(int(t["page"]), []).append(t["text"])
        for i in d["images"]:
            pages.setdefault(int(i["page"]), []).append(
                f"{i.get('caption', '')} {i.get('ocr_text', '')}")
    return {p: "\n".join(x) for p, x in pages.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    texts = page_texts()
    path = Path(args.questions)
    questions = json.loads(path.read_text(encoding="utf-8"))
    for n, q in enumerate(questions):
        if q.get("unanswerable") or "evidence_pages" in q:
            continue
        near = sorted({p + d for p in q["relevant_pages"] for d in (-1, 0, 1)})
        found = [p for p in near if p in texts
                 and any(has_fact(texts[p], alts) for alts in q["key_facts"])]
        # A page that holds every required fact beats pages that hold one each.
        full = [p for p in found if all(has_fact(texts[p], a) for a in q["key_facts"])]
        q["evidence_pages"] = full or found
        mark = "" if found else "   <-- CHECK BY HAND"
        print(f"{n:3d} {str(q['evidence_pages']):18s} listed {q['relevant_pages']}{mark}  "
              f"{q['question'][:70]}")
    if args.write:
        path.write_text(json.dumps(questions, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
