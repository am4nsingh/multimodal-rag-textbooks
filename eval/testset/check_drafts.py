"""First, mechanical check of the writer's drafts: is each required fact printed on its page?

For every draft that was not skipped, each key fact (a list of accepted spellings) is looked
for in the text of its evidence pages, after the same normalisation the scorer uses. Facts
that are not found (often because the book draws its maths, so the text has no equations)
are listed for checking against the page picture; so are keys the question already
contains and drafts from homework pages.

    python eval/testset/check_drafts.py university-physics-volume-2
"""

import json
import re
import sys
from pathlib import Path

import pypdf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.quick_eval import has_fact  # noqa: E402

HERE = Path(__file__).parent

# Homework sections: from the heading that starts them until the next chapter starts.
HOMEWORK_START = {
    "university-physics-volume-2": r"^(Conceptual Questions|Problems|Additional Problems|"
                                   r"Challenge Problems)\s*$",
    "simple-nature": r"^Problems\s*$|^Problems The symbols",
}
CHAPTER_START = {
    "university-physics-volume-2": r"^(Chapter Outline|CHAPTER OUTLINE)\s*$|^\d+\.1 ",
    "simple-nature": r"^Chapter \d+$|^\d+\.1 ",
}


def homework_pages(book: str, texts: list) -> set:
    """Pages inside a chapter's homework section (lists of problems, no answers)."""
    pages, inside = set(), False
    for number, text in enumerate(texts, 1):
        if re.search(CHAPTER_START[book], text, re.M):
            inside = False
        starts = re.search(HOMEWORK_START[book], text, re.M)
        if inside or starts:
            pages.add(number)
        inside = inside or bool(starts)
    return pages


def main(book: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    reader = pypdf.PdfReader(f"books/{book}.pdf")
    rows = [json.loads(line) for line in (HERE / "drafts" / f"{book}_sonnet.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    texts = [p.extract_text() or "" for p in reader.pages]
    homework = homework_pages(book, texts)
    flagged = drafted = 0
    for row in rows:
        d = row["draft"]
        if d.get("skip"):
            continue
        drafted += 1
        page = row["drawn_page"]
        pages = d.get("evidence_pages") or [page]
        text = "\n".join(texts[p - 1] for p in pages if 0 < p <= len(texts))
        facts = d.get("key_facts") or []
        status = [has_fact(text, f) for f in facts]
        flags = [name for name, bad in (
            ("NOT-IN-TEXT", not all(status) or not facts),
            ("KEY-IN-QUESTION", any(has_fact(d["question"], f) for f in facts)),
            ("HOMEWORK-PAGE", page in homework)) if bad]
        flagged += bool(flags)
        print(f"{' '.join(flags) or 'ok'} p{page} [{d.get('type')}] {d.get('question')}")
        print(f"      answer: {d.get('answer')}")
        for f, s_ in zip(facts, status):
            print(f"      {'found' if s_ else 'NOT FOUND'}: {f}")
    print(f"\n{drafted - flagged}/{drafted} drafts pass; the rest need the page picture")


if __name__ == "__main__":
    main(sys.argv[1])
