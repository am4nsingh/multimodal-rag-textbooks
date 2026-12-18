"""Have the writer model propose questions the book does NOT answer.

The writer sees the book's table of contents and proposes questions that sound like they
belong to the book but that it most likely does not cover. Each proposal comes with a few
distinctive search words; every page of the book is then searched for them, and the hits are
saved next to the proposal so the check can be repeated. A proposal is kept only if the
book has no passage that answers it (decided by reading the hits, recorded in the review).

    python eval/testset/write_unanswerable.py university-physics-volume-2 --want 20
"""

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import pypdf

HERE = Path(__file__).parent
WRITER = "gemma4:e4b"
OLLAMA = "http://127.0.0.1:11434/api/chat"
CONTENTS = {"university-physics-volume-2": (7, 12), "simple-nature": (5, 12)}

PROMPT = """You are writing questions for a test of a question-answering system about a \
physics textbook. The system must say "the book does not cover this" when the book has no \
answer. Below is the book's table of contents.

Write {n} questions that sound like they could be asked about this book, but that the book \
almost certainly does NOT answer. Each must be a concrete question with one definite answer \
in the real world: a specific measured value of one particular material or object, a named \
person, date or historical event, a specific device or technology, or a named effect that \
is close to a chapter's topic but beyond what this book covers. Examples of the style: \
"What is the Curie temperature of nickel?", "Who built the first practical lithium-ion \
battery?". Do NOT ask for calculations (the book's formulas could answer those), do NOT ask \
vague or open-ended questions, and avoid anything the chapter titles suggest is explained. \
No yes/no questions.

For each, give 2 to 4 single search words (lowercase, one word each, the most distinctive \
nouns or names) that a passage answering it would have to contain.

Reply with JSON only: {{"questions": [{{"question": "...", "search_words": ["...", "..."]}}]}}

TABLE OF CONTENTS:
"""


def ask(prompt: str) -> dict:
    body = {"model": WRITER, "stream": False, "format": "json", "think": True,
            "options": {"temperature": 0.7, "num_ctx": 16384},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(json.loads(r.read())["message"]["content"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("--want", type=int, default=30)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    reader = pypdf.PdfReader(f"books/{args.book}.pdf")
    first, last = CONTENTS[args.book]
    toc = "\n".join(reader.pages[i - 1].extract_text() or "" for i in range(first, last + 1))
    proposals = ask(PROMPT.format(n=args.want) + toc[:30000])["questions"]

    pages = [re.sub(r"\s+", " ", (p.extract_text() or "").lower()) for p in reader.pages]
    rows = []
    for item in proposals:
        hits = {}
        for word in item.get("search_words", []):
            w = word.lower().strip()
            found = [i + 1 for i, text in enumerate(pages) if w and w in text]
            hits[w] = found[:30]
        # pages where every search word appears together are the ones to read
        together = sorted(set.intersection(*[set(v) for v in hits.values()])) if hits else []
        rows.append({"book": args.book, "writer": WRITER, "draft": item, "hits": hits,
                     "pages_with_all_words": together})
        print(f"{len(together):3d} pages with all words | {item['question']}  {hits}")
    out = HERE / "drafts" / f"{args.book}_unanswerable.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
