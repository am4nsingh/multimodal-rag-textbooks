"""Pick the random Vol. 1 pages the second development set is written from.

The held-out set (eval/heldout) was written from the first 47 pages its seed drew. Those
pages and the pages next to them (where a worked example may end) are left out here, so no
development question can share a page with a held-out question.

    python eval/dev_up1/sample_pages.py      # writes pages.json
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).parent
SEED, FIRST, LAST, DRAWN = 20261221, 17, 874, 240
HELDOUT_USED = 47  # held-out questions came from the first 47 drawn pages (its README)

if __name__ == "__main__":
    heldout = json.loads((HERE.parent / "heldout" / "pages.json").read_text(encoding="utf-8"))
    used = heldout["pages"][:HELDOUT_USED]
    banned = {p + d for p in used for d in (-1, 0, 1)}
    pool = [p for p in range(FIRST, LAST + 1) if p not in banned]
    pages = random.Random(SEED).sample(pool, DRAWN)
    out = {"university-physics-volume-1": {"seed": SEED, "range": [FIRST, LAST],
                                           "excluded": sorted(banned), "pages": pages}}
    (HERE / "pages.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(pool), "pages in the pool;", pages[:10], "...")
