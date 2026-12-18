"""First, mechanical check of the writer's drafts: is each required fact printed on its page?

For every draft that was not skipped, each key fact is looked for in the text of the drawn
page and the next page (worked examples sometimes end there), after the same normalisation
the scorer uses. Facts that are not found (often because the book draws its maths, so the
text has no equations) are listed for checking against the page picture.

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
    rows = [json.loads(line) for line in
            (HERE / "drafts" / f"{book}.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [p.extract_text() or "" for p in reader.pages]
    homework = homework_pages(book, texts)
    found_all = 0
    for row in rows:
        d = row["draft"]
        if d.get("skip"):
            continue
        page = row["drawn_page"]
        text = "\n".join(texts[p - 1] for p in (page, page + 1) if p <= len(texts))
        facts = d.get("key_facts") or []
        status = [has_fact(text, [f]) for f in facts]
        found_all += all(status) and bool(facts)
        mark = "ok " if all(status) and facts else "CHECK"
        if page in homework:
            mark += " HOMEWORK-PAGE"
        print(f"{mark} p{page} [{d.get('type')}] {d.get('question')}")
        print(f"      answer: {d.get('answer')}")
        for f, s in zip(facts, status):
            print(f"      {'found' if s else 'NOT FOUND'}: {f}")
    drafted = sum(not r["draft"].get("skip") for r in rows)
    print(f"\n{found_all}/{drafted} drafts have every key fact in the page text")


if __name__ == "__main__":
    main(sys.argv[1])
