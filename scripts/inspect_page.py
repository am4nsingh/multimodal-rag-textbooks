"""See what the parser sees: draws its boxes on a page and prints the text of each one.

    python scripts/inspect_page.py sample.pdf 39 --out page39.png

Boxes are numbered in reading order. Blue = text, orange = heading, magenta = equation,
green = table, red = figure, purple = caption. This is the first thing to run when an
answer looks wrong: if the box or its text is wrong here, the problem is parsing; if it is
right here, look at retrieval next (``python scripts/ask.py``).
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COLOURS = {"text": "blue", "figure": "red", "table": "green", "equation": "magenta",
           "heading": "orange", "caption": "purple"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf")
    parser.add_argument("page", type=int, help="PDF page number (1-based)")
    parser.add_argument("--out", help="Save the picture with boxes here (PNG)")
    args = parser.parse_args()

    from PIL import ImageDraw

    from src.retriever.layout_parser import PageRenderer, parse_layout
    from src.retriever.parsing import straighten_sideways_pages, write_page_range

    fd, tmp = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    try:
        write_page_range(args.pdf, args.page, args.page, tmp)
        if straighten_sideways_pages(tmp):
            print("(sideways page: rotated)")
        renderer = PageRenderer(tmp)
        page = parse_layout(tmp, renderer)[0]
        picture = renderer.page(0, 150).copy()
        renderer.close()
    finally:
        Path(tmp).unlink(missing_ok=True)

    draw, k = ImageDraw.Draw(picture), 150 / 72
    for i, r in enumerate(page.regions):
        number = f" ({r.number})" if r.number else ""
        print(f"[{i}] {r.kind}{number}: {r.text}\n")
        draw.rectangle([v * k for v in r.bbox], outline=COLOURS.get(r.kind, "black"), width=3)
        draw.text((r.bbox[0] * k, max(0, r.bbox[1] * k - 28)), str(i), fill="red", font_size=26)
    if args.out:
        picture.save(args.out)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
