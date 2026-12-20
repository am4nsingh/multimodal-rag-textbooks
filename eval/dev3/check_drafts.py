"""Check the writer's drafts against the book: is every required fact printed on its
evidence pages, and do the proposed unanswerable topics really not appear in the book?

Each key fact is looked for in the PDF text of its evidence pages with the scorer's own
matching (quick_eval.has_fact). Facts not found there are listed for a check against the
page picture (the text misses drawn maths). Unanswerable topics: every search term is looked
for in the text of every page.

    python eval/dev3/check_drafts.py simple-nature
"""

import json
import re
import sys
from pathlib import Path

import pypdfium2 as pdfium

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.quick_eval import has_fact  # noqa: E402

HERE = Path(__file__).parent

if __name__ == "__main__":
    book = sys.argv[1]
    pdf = pdfium.PdfDocument(f"books/{book}.pdf")
    text = {}

    def page_text(p):
        if p not in text:
            text[p] = pdf[p - 1].get_textpage().get_text_range() if 0 < p <= len(pdf) else ""
        return text[p]

    drafts = [json.loads(line) for line in
              (HERE / "drafts" / f"{book}_sonnet.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    missing = 0
    for d in drafts:
        q = d["draft"]
        if q.get("skip"):
            continue
        pages = q.get("evidence_pages") or [d["drawn_page"]]
        body = "\n".join(page_text(p) for p in pages)
        for fact in q["key_facts"]:
            in_question = has_fact(q["question"], fact)
            if not has_fact(body, fact) or in_question:
                missing += 1
                why = "IN QUESTION" if in_question else "not in page text"
                print(f"draw {d['draw_order']} p{pages}: {why}: {fact}")
    print(f"{missing} facts to check against the picture")

    print("\nUnanswerable topics (pages whose text has a search term):")
    path = HERE / "drafts" / f"{book}_sonnet_unanswerable.jsonl"
    every = [page_text(p) for p in range(1, len(pdf) + 1)]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        u = json.loads(line)
        hits = {t: [i + 1 for i, s in enumerate(every) if re.search(re.escape(t), s, re.I)]
                for t in u["search_terms"]}
        print(f"{'ABSENT ' if not any(hits.values()) else 'FOUND  '}{u['question'][:70]}  "
              f"{ {t: h[:6] for t, h in hits.items() if h} }")
