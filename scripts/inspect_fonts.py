"""Find symbol-font characters that the decoder does not know yet.

Run this once for every new book:

    python scripts/inspect_fonts.py book.pdf --out glyphs.png

It lists characters that come out as nothing, or that belong to maths fonts without a
table, and saves a contact sheet with each one circled in its context. Look at the sheet,
then add the missing entries to ``src/retriever/glyph_maps.py``.
"""

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def collect(pdf_path: str, max_pages: int):
    """{(font, glyph name, extracted text): [(page index, bbox)]} for undecoded glyphs."""
    from pdfminer.converter import PDFLayoutAnalyzer
    from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
    from pdfminer.pdfpage import PDFPage

    from src.retriever.glyph_maps import FONT_MAPS, MATHPI, is_math_font
    from src.retriever.native_text import _glyph_names

    found, counts = collections.defaultdict(list), collections.Counter()

    class Resources(PDFResourceManager):
        def get_font(self, objid, spec):
            font = super().get_font(objid, spec)
            if not hasattr(font, "_glyph_names"):
                font._glyph_names = _glyph_names(spec)
            return font

    class Device(PDFLayoutAnalyzer):
        index = 0

        def end_page(self, page):
            self._stack.clear()

        def render_char(self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate):
            width = super().render_char(matrix, font, fontsize, scaling, rise, cid, ncs,
                                        graphicstate)
            item = self.cur_item._objs.pop()
            name = (font.fontname or "").split("+")[-1]
            glyph, text = font._glyph_names.get(cid) or f"code{cid}", item.get_text()
            table = FONT_MAPS.get(name) or FONT_MAPS.get(name.rstrip("0123456789"), {})
            known = glyph in MATHPI or text in table
            # These maths fonts store ordinary Unicode values, so they need no table (TeX
            # fonts: only their "(cid:N)" characters need one).
            plain = name in ("Symbol", "SymbolPS", "CoreTTI") or name.startswith(("CM", "EU", "MS"))
            suspicious = text.startswith("(cid:") or (
                is_math_font(name) and not plain and text.isascii() and not text.isspace())
            if suspicious and not known:
                key = (name, glyph, text)
                counts[key] += 1
                if len(found[key]) < 1:
                    found[key].append((self.index, item.bbox))
            return width

    manager = Resources()
    device = Device(manager, laparams=None)
    interpreter = PDFPageInterpreter(manager, device)
    with open(pdf_path, "rb") as fh:
        for i, page in enumerate(PDFPage.get_pages(fh)):
            if max_pages and i >= max_pages:
                break
            device.index = i
            interpreter.process_page(page)
    return found, counts


def contact_sheet(pdf_path: str, found, counts, out: str) -> None:
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    doc = pdfium.PdfDocument(pdf_path)
    keys = [k for k, _ in counts.most_common(120)]
    cols, cw, ch, zoom = 8, 210, 120, 4
    sheet = Image.new("RGB", (cols * cw, ((len(keys) + cols - 1) // cols) * ch), "white")
    draw = ImageDraw.Draw(sheet)
    for n, key in enumerate(keys):
        index, (x0, y0, x1, y1) = found[key][0]
        page = doc[index]
        crop = page.get_cropbox()
        picture = page.render(scale=zoom).to_pil().convert("RGB")
        box = [(x0 - crop[0]) * zoom, (crop[3] - y1) * zoom,
               (x1 - crop[0]) * zoom, (crop[3] - y0) * zoom]
        ImageDraw.Draw(picture).rectangle([box[0] - 3, box[1] - 1, box[2] + 3, box[3] + 1],
                                          outline="red", width=2)
        part = picture.crop([int(box[0] - 90), int(box[1] - 36), int(box[2] + 90),
                             int(box[3] + 36)])
        part.thumbnail((cw - 6, ch - 24))
        x, y = n % cols * cw, n // cols * ch
        sheet.paste(part, (x + 2, y + 2))
        draw.text((x + 2, y + ch - 20), f"{key[0][-12:]} {key[1]}", fill="blue", font_size=13)
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf")
    parser.add_argument("--out", default="glyphs.png")
    parser.add_argument("--max-pages", type=int, default=0, help="0 = whole document")
    args = parser.parse_args()
    found, counts = collect(args.pdf, args.max_pages)
    if not counts:
        print("Every symbol in this PDF is decoded. Nothing to do.")
        return
    for (font, glyph, text), n in counts.most_common():
        print(f"{n:6}  font={font}  glyph={glyph}  extracted as {text!r}")
    contact_sheet(args.pdf, found, counts, args.out)
    print(f"\n{len(counts)} unknown symbols. Contact sheet: {args.out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
