"""Download the open books used for the demo and the tests. They are never committed
(``books/`` is in .gitignore); the license is read from the publisher's catalogue and printed.

    python scripts/get_open_book.py                         # the demo and held-out book
    python scripts/get_open_book.py university-physics-volume-2 simple-nature
    python scripts/get_open_book.py --all

Books and attribution:

* ``university-physics-volume-1`` and ``-2``: "University Physics Volume 1/2" by Ling, Sanny
  and Moebs, OpenStax (Rice University), CC BY-NC-SA 4.0.
  Download for free at https://openstax.org/details/books/university-physics-volume-1 (or -2).
* ``simple-nature``: "Simple Nature" by Benjamin Crowell (Light and Matter), CC BY-SA 4.0,
  https://archive.org/details/simple_nature (made with LaTeX, so its maths uses real fonts).
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HEADERS = {"User-Agent": "multimodal-rag-book-downloader"}
OPENSTAX = ("https://openstax.org/apps/cms/api/v2/pages/?type=books.Book&slug={slug}"
            "&fields=title,high_resolution_pdf_url,license_name,license_version,license_url")
ARCHIVE = "https://archive.org/metadata/{item}"
BOOKS = {
    "university-physics-volume-1": ("openstax", "university-physics-volume-1"),
    "university-physics-volume-2": ("openstax", "university-physics-volume-2"),
    "simple-nature": ("archive", "simple_nature"),
}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=300) as r:
        return r.read()


def _locate(source: str, key: str):
    """(title, license, pdf url) from the publisher's catalogue."""
    if source == "openstax":
        item = json.loads(_get(OPENSTAX.format(slug=key)))["items"][0]
        return (item["title"], f"{item['license_name']} {item['license_version']} "
                f"({item['license_url']})", item["high_resolution_pdf_url"])
    meta = json.loads(_get(ARCHIVE.format(item=key)))
    pdfs = [f["name"] for f in meta["files"] if f["name"].lower().endswith(".pdf")]
    if len(pdfs) != 1:
        sys.exit(f"Expected one PDF in archive.org item {key}, found {pdfs}")
    return (meta["metadata"]["title"], meta["metadata"].get("licenseurl", "?"),
            f"https://archive.org/download/{key}/{pdfs[0]}")


def fetch(name: str) -> None:
    source, key = BOOKS[name]
    title, license_text, url = _locate(source, key)
    out = Path("books") / f"{name}.pdf"
    print(f"{title}: {license_text}")
    if out.exists():
        print(f"Already downloaded: {out}")
    else:
        out.parent.mkdir(exist_ok=True)
        print(f"Downloading {url} ...")
        out.write_bytes(_get(url))
    data = out.read_bytes()
    if not data.startswith(b"%PDF"):
        out.unlink()
        sys.exit("The download is not a PDF; try again later.")
    print(f"{out}  {len(data) / 1e6:.1f} MB  sha256 {hashlib.sha256(data).hexdigest()[:16]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("books", nargs="*", default=[],
                    help=f"any of {', '.join(BOOKS)} (default: university-physics-volume-1)")
    ap.add_argument("--all", action="store_true", help="download every book")
    args = ap.parse_args()
    unknown = [b for b in args.books if b not in BOOKS]
    if unknown:
        ap.error(f"unknown book(s): {', '.join(unknown)}")
    for name in BOOKS if args.all else (args.books or ["university-physics-volume-1"]):
        fetch(name)


if __name__ == "__main__":
    main()
