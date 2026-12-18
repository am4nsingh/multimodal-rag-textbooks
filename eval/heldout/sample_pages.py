"""Pick the random pages the held-out questions are written from.

The pages are drawn with a fixed seed from the chapters of the open book (front matter,
appendices, answer key and index excluded), so anyone can check that they were not chosen
by hand. Questions are written in draw order; a page is skipped only if it has nothing
to ask about (a list of homework problems, a blank page). See README.md.

    python eval/heldout/sample_pages.py      # prints the pages, writes pages.json
"""

import json
import random
from pathlib import Path

SEED = 20261218
FIRST, LAST = 17, 874      # Chapter 1 starts on page 17; Appendix A on page 875
DRAWN = 70                 # more than needed, because some pages are skipped

if __name__ == "__main__":
    pages = random.Random(SEED).sample(range(FIRST, LAST + 1), DRAWN)
    out = Path(__file__).with_name("pages.json")
    out.write_text(json.dumps({"seed": SEED, "range": [FIRST, LAST], "pages": pages}, indent=1),
                   encoding="utf-8")
    print(pages)
