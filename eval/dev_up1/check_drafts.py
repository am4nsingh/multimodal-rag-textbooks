"""Mechanical check of the development drafts: is each required fact printed on its page?

Same check as eval/testset/check_drafts.py, for Vol. 1. Vol. 1 draws its maths as shapes,
so the PDF text has no equations; facts not found there are also looked for in the
index's transcription of the page (a JSON file {page: transcribed text} taken from the cached index, given as the argument), and
marked "found (transcribed)" so they can be checked against the page picture.

    python eval/dev_up1/check_drafts.py [transcribed.json]
"""

import json
import sys
from pathlib import Path

import pypdf

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "testset"))
import check_drafts as base  # noqa: E402
from src.evaluation.quick_eval import has_fact  # noqa: E402

BOOK = "university-physics-volume-1"
base.HOMEWORK_START[BOOK] = base.HOMEWORK_START["university-physics-volume-2"]
base.CHAPTER_START[BOOK] = base.CHAPTER_START["university-physics-volume-2"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    texts = [p.extract_text() or "" for p in pypdf.PdfReader(f"books/{BOOK}.pdf").pages]
    extra = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else {}
    homework = base.homework_pages(BOOK, texts)
    rows = [json.loads(line) for line in
            (HERE / "drafts" / f"{BOOK}.jsonl").read_text(encoding="utf-8").splitlines()]
    counts = {"ok": 0, "transcribed": 0, "missing": 0}
    for row in rows:
        d = row["draft"]
        if d.get("skip"):
            continue
        page = row["drawn_page"]
        pages = [p for p in (page, page + 1) if p <= len(texts)]
        text = "\n".join(texts[p - 1] for p in pages)
        tran = "\n".join(extra.get(str(p), "") for p in pages)
        facts = d.get("key_facts") or []
        status = ["found" if has_fact(text, [f]) else
                  "found (transcribed)" if has_fact(tran, [f]) else "NOT FOUND" for f in facts]
        kind = ("missing" if "NOT FOUND" in status or not facts else
                "transcribed" if "found (transcribed)" in status else "ok")
        counts[kind] += 1
        mark = {"ok": "ok   ", "transcribed": "TRANS", "missing": "CHECK"}[kind]
        if page in homework:
            mark += " HOMEWORK-PAGE"
        print(f"{mark} p{page} #{row['draw_order']} [{d.get('type')}] {d.get('question')}")
        print(f"      answer: {d.get('answer')}")
        for f, s in zip(facts, status):
            print(f"      {s}: {f}")
    print("\n", counts)


if __name__ == "__main__":
    main()
