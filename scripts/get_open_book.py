"""Download the open demo book: OpenStax "University Physics Volume 1".

The book is published by OpenStax (Rice University) under the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 license (CC BY-NC-SA 4.0); the license is read
from the publisher's catalogue at download time and printed. The PDF is downloaded from
the publisher, never committed to this repository (``books/`` is in .gitignore).

    python scripts/get_open_book.py            # -> books/university-physics-volume-1.pdf

Attribution: "University Physics Volume 1" by Ling, Sanny and Moebs, OpenStax.
Download for free at https://openstax.org/details/books/university-physics-volume-1
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

SLUG = "university-physics-volume-1"
CATALOGUE = ("https://openstax.org/apps/cms/api/v2/pages/?type=books.Book&slug=" + SLUG +
             "&fields=title,high_resolution_pdf_url,license_name,license_version,license_url")
OUT = Path("books") / f"{SLUG}.pdf"
HEADERS = {"User-Agent": "multimodal-rag-book-downloader"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r:
        return r.read()


def main() -> None:
    item = json.loads(_get(CATALOGUE))["items"][0]
    print(f"{item['title']}: {item['license_name']} {item['license_version']}")
    print(f"License: {item['license_url']}")
    if OUT.exists():
        print(f"Already downloaded: {OUT}")
    else:
        OUT.parent.mkdir(exist_ok=True)
        print(f"Downloading {item['high_resolution_pdf_url']} ...")
        OUT.write_bytes(_get(item["high_resolution_pdf_url"]))
    data = OUT.read_bytes()
    if not data.startswith(b"%PDF"):
        OUT.unlink()
        sys.exit("The download is not a PDF; try again later.")
    print(f"{OUT}  {len(data) / 1e6:.1f} MB  sha256 {hashlib.sha256(data).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
