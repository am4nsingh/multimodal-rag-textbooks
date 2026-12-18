"""Pick the random pages the test questions are written from.

Pages are drawn with a fixed seed from the chapter pages of each test book (front matter,
appendices, answer keys and index excluded), so anyone can check they were not chosen by
hand. More pages are drawn than needed, because the writer skips pages with nothing to ask
(lists of homework problems, full-page pictures). See README.md.

    python eval/testset/sample_pages.py      # writes pages.json
"""

import json
import random
from pathlib import Path

BOOKS = {
    # name: (seed, first chapter page, last chapter page, pages to draw)
    "university-physics-volume-2": (20261219, 17, 710, 150),  # Ch. 1 p.17; Appendix A p.711
    "simple-nature": (20261220, 13, 1017, 100),                # Ch. 0 p.13; Appendix 1 p.1018
}

if __name__ == "__main__":
    out = {}
    for name, (seed, first, last, drawn) in BOOKS.items():
        pages = random.Random(seed).sample(range(first, last + 1), drawn)
        out[name] = {"seed": seed, "range": [first, last], "pages": pages}
        print(name, pages[:10], "...")
    Path(__file__).with_name("pages.json").write_text(json.dumps(out, indent=1),
                                                       encoding="utf-8")
