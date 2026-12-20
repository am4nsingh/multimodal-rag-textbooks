"""Pick the random pages the third development set is written from.

The test set (eval/testset) was written from the first 135 drawn pages of Volume 2 and the
first 74 of Simple Nature (its README). Those pages, the pages next to them, and every page
a test question names as evidence (with its neighbours) are left out here, so no
development question shares a page with a test question. Only page numbers are read from
the test files, never the questions.

    python eval/dev3/sample_pages.py      # writes pages.json
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).parent
TEST = HERE.parent / "testset"
BOOKS = {  # book: (seed, first page, last page, pages to draw, test draws used, test file)
    "university-physics-volume-2": (20261222, 17, 710, 180, 135, "questions_up2.json"),
    "simple-nature": (20261223, 13, 1017, 140, 74, "questions_sn.json"),
}

if __name__ == "__main__":
    drawn = json.loads((TEST / "pages.json").read_text(encoding="utf-8"))
    out = {}
    for book, (seed, first, last, n, used, qfile) in BOOKS.items():
        pages = set(drawn[book]["pages"][:used])
        for q in json.loads((TEST / qfile).read_text(encoding="utf-8")):
            pages.update(q.get("evidence_pages") or [])
            if q.get("drawn_page"):
                pages.add(q["drawn_page"])
        banned = {p + d for p in pages for d in (-1, 0, 1)}
        pool = [p for p in range(first, last + 1) if p not in banned]
        out[book] = {"seed": seed, "range": [first, last], "excluded": sorted(banned),
                     "pages": random.Random(seed).sample(pool, n)}
        print(book, len(pool), "pages in the pool, drew", n)
    (HERE / "pages.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
