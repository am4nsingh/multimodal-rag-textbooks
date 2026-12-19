"""Draft the second development set with the same writer and prompt as the test set.

Reuses eval/testset/write_questions.py unchanged (gemma4:e4b, page picture + text), on the
Vol. 1 pages drawn by sample_pages.py. Raw drafts go to drafts/<book>.jsonl.

    python eval/dev_up1/write_questions.py --want 160
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pypdf
import pypdfium2 as pdfium

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "testset"))
from write_questions import PROMPT, WRITER, ask, page_png  # noqa: E402

BOOK = "university-physics-volume-1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pages = json.loads((HERE / "pages.json").read_text(encoding="utf-8"))[BOOK]["pages"]
    pdf_path = Path("books") / f"{BOOK}.pdf"
    reader, pdf = pypdf.PdfReader(str(pdf_path)), pdfium.PdfDocument(str(pdf_path))
    out = HERE / "drafts" / f"{BOOK}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["drawn_page"]] = row
    written = sum(not r["draft"].get("skip") for r in done.values())
    for n, page in enumerate(pages, 1):
        if written >= args.want:
            break
        if page in done:
            continue
        text = reader.pages[page - 1].extract_text() or ""
        start = time.time()
        try:
            draft = ask(PROMPT + text[:6000], page_png(pdf, page))
        except Exception as e:
            print(f"page {page}: writer failed ({e})")
            continue
        row = {"book": BOOK, "draw_order": n, "drawn_page": page, "writer": WRITER,
               "draft": draft}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += not draft.get("skip")
        what = f"skip ({draft.get('skip_reason')})" if draft.get("skip") else \
            f"{draft.get('type')}: {draft.get('question')}"
        print(f"[{written}/{args.want}] p{page} {time.time() - start:.0f}s {what}", flush=True)


if __name__ == "__main__":
    main()
