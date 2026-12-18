"""Exact text from a digital PDF: decoded characters -> lines -> paragraphs.

No OCR is involved. Each character keeps its position, size and baseline, which is
enough to rebuild spaces, superscripts (``ft^3``) and subscripts (``p_1``).
Coordinates are PDF points with the origin at the *top left* of the page.
"""

import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.retriever.glyph_maps import decode_glyph, is_math_font

logger = logging.getLogger(__name__)

BBox = Tuple[float, float, float, float]  # x0, top, x1, bottom


@dataclass
class Char:
    text: str
    x0: float
    x1: float
    baseline: float   # distance from the top of the page
    size: float
    font: str
    upright: bool = True
    climbs: bool = False  # sideways text that reads from bottom to top

    @property
    def anchor(self) -> Tuple[float, float]:
        """A point inside the character, used to assign it to a region."""
        return (self.x0 + self.x1) / 2, self.baseline - 0.3 * self.size


@dataclass
class Line:
    text: str
    bbox: BBox
    math_ratio: float  # share of characters drawn with a maths font


# --------------------------------------------------------------------------
# Reading characters
# --------------------------------------------------------------------------

def _glyph_names(spec: Dict) -> Dict[int, str]:
    """Code -> glyph name from a font's /Encoding /Differences array."""
    from pdfminer.pdftypes import resolve1
    from pdfminer.psparser import PSLiteral

    enc = resolve1(spec.get("Encoding")) if spec else None
    names: Dict[int, str] = {}
    if isinstance(enc, dict):
        code = 0
        for item in resolve1(enc.get("Differences")) or []:
            item = resolve1(item)
            if isinstance(item, (int, float)):
                code = int(item)
            elif isinstance(item, PSLiteral):
                name = item.name
                names[code] = name if isinstance(name, str) else name.decode("latin-1")
                code += 1
    return names


DRAWN_GLYPH_MAX = 14.0  # points; a filled shape smaller than this is a drawn letter/symbol


def read_chars(pdf_path: str, visible_only: bool = True, drawn: Optional[list] = None
               ) -> List[Tuple[Tuple[float, float], List[Char]]]:
    """``[((page_width, page_height), chars), ...]`` for every page of the PDF.

    With a list as ``drawn``, the boxes (top-down, in points) of small filled shapes are
    appended to it, one list per page. Some books draw their mathematics as such shapes
    instead of characters; ``layout_parser`` uses them to find text with drawn maths.
    """
    from pdfminer.converter import PDFLayoutAnalyzer
    from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
    from pdfminer.pdfpage import PDFPage

    class Resources(PDFResourceManager):
        def get_font(self, objid, spec):
            font = super().get_font(objid, spec)
            if not hasattr(font, "_glyph_names"):
                try:
                    font._glyph_names = _glyph_names(spec)
                except Exception:  # malformed font dictionary: decode without names
                    font._glyph_names = {}
            return font

    class Collector(PDFLayoutAnalyzer):
        def begin_page(self, page, ctm):
            super().begin_page(page, ctm)
            x0, y0, x1, y1 = self.cur_item.bbox
            self.page_size = (x1 - x0, y1 - y0)
            self.chars: List[Char] = []
            self.shapes: List[Tuple[float, float, float, float]] = []

        def end_page(self, page):
            self._stack.clear()

        def paint_path(self, gstate, stroke, fill, evenodd, path):
            before = len(self.cur_item._objs)
            super().paint_path(gstate, stroke, fill, evenodd, path)
            new = self.cur_item._objs[before:]
            del self.cur_item._objs[before:]  # only their boxes are needed
            if drawn is not None and fill:
                h = self.page_size[1]
                self.shapes.extend(
                    (o.x0, h - o.y1, o.x1, h - o.y0) for o in new
                    if o.width < DRAWN_GLYPH_MAX and o.height < DRAWN_GLYPH_MAX)

        def render_char(self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate):
            width = super().render_char(matrix, font, fontsize, scaling, rise, cid, ncs,
                                        graphicstate)
            item = self.cur_item._objs.pop()  # the LTChar just added
            name = (font.fontname or "").split("+")[-1]
            text = decode_glyph(name, font._glyph_names.get(cid), item.get_text())
            if text:
                a, b, c, d, _, y = item.matrix
                self.chars.append(Char(
                    text=text, x0=item.x0, x1=item.x1, baseline=self.page_size[1] - y,
                    size=item.size, font=name, upright=a > 0 and abs(b) < 1e-3 * abs(a) + 1e-6,
                    climbs=b > 0 and abs(a) < 1e-3 * abs(b) + 1e-6,
                ))
            return width

    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    manager = Resources()
    device = Collector(manager, laparams=None)
    interpreter = PDFPageInterpreter(manager, device)
    pages = []
    with open(pdf_path, "rb") as fh:
        for page in PDFPage.get_pages(fh):
            interpreter.process_page(page)
            w, h = device.page_size
            # Printer's marks and file stamps sit outside the visible page.
            visible = [c for c in device.chars if not visible_only
                       or 0 <= c.anchor[0] <= w and 0 <= c.anchor[1] <= h]
            pages.append(((w, h), visible))
            if drawn is not None:
                drawn.append(device.shapes)
    return pages


# --------------------------------------------------------------------------
# Characters -> lines
# --------------------------------------------------------------------------

def _main_size(chars: Sequence[Char]) -> float:
    sizes = Counter()
    for c in chars:
        if c.text.strip():
            sizes[round(c.size * 2) / 2] += 1
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _script(text: str, mark: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return f"{mark}{text}" if len(text) == 1 else f"{mark}{{{text}}}"


def _render_line(chars: List[Char], baseline: float, main: float) -> str:
    chars = sorted(chars, key=lambda c: c.x0)
    letter_spaced = _is_letter_spaced(chars)
    out: List[str] = []
    state, pending = "", ""   # "" = normal, "^" = superscript, "_" = subscript

    def close():
        nonlocal pending, state
        if state:
            while out and out[-1].isspace():
                out.pop()  # "T ^{-2}" -> "T^{-2}"
            out.append(_script(pending, state))
        pending, state = "", ""

    prev: Optional[Char] = None
    for c in chars:
        offset = baseline - c.baseline
        small = c.size < 0.85 * main
        new = ("^" if offset > 0.15 * main else "_" if offset < -0.08 * main else "") \
            if small and c.text != "°" else ""
        if c.text.isspace() and state:
            new = state  # a space never ends a script by itself
        gap = c.x0 - prev.x1 if prev else 0.0
        limit = letter_spaced or 0.15 * min(main, c.size if not small else main)
        if new != state:
            close()
            state = new
            if gap > limit and not new and not c.text.isspace():
                out.append(" ")
        elif prev and gap > limit and not c.text.isspace() and not prev.text.isspace():
            if state:
                pending += " "
            else:
                out.append(" ")
        if letter_spaced and c.text.isspace():
            continue  # explicit spaces between spaced-out letters carry no meaning
        if state:
            pending += c.text
        else:
            out.append(c.text)
        prev = c
    close()
    text = re.sub(r"\s+", " ", "".join(out)).strip()
    return _INLINE_FRACTION.sub(lambda m: f"{m.group(1).strip('{}')}/{m.group(2).strip('{}')}",
                                text)


# A small fraction such as 1/2 is drawn as a raised digit followed by a lowered one.
_INLINE_FRACTION = re.compile(r"(?<![\w)\]}])\^(\d|\{\d+\})_(\d|\{\d+\})")


def _merge_accents(chars: List[Char], main: float) -> List[Char]:
    """Attach a dot drawn above a letter (time derivative) to that letter."""
    dots = [c for c in chars if c.text in "·˙"]
    drop = set()
    for h in (c for c in chars if c.text == "ˆ"):
        mid = (h.x0 + h.x1) / 2
        under = [c for c in chars if c.text[0].isalpha() and c.x0 - 1 <= mid <= c.x1 + 1
                 and abs(c.baseline - h.baseline) < 0.8 * main]
        if under:
            if "\u0302" not in under[0].text:  # some PDFs draw accents twice
                under[0].text += "\u0302"
            drop.add(id(h))
    for bar in (c for c in chars if c.text == "−"):
        for v in chars:  # a V struck through stands for volume
            if v.text[0] == "V" and abs(v.baseline - bar.baseline) < 0.5 * main \
                    and v.x0 - 1 <= (bar.x0 + bar.x1) / 2 <= v.x1:
                v.text = "V\u0336"
                drop.add(id(bar))
                break
    for d in dots:
        mid = (d.x0 + d.x1) / 2
        for c in chars:
            if c is not d and c.text[0].isalpha() and c.x0 <= mid <= c.x1 \
                    and 0.15 * main < c.baseline - d.baseline < 1.2 * main:
                if "\u0307" not in c.text:  # some PDFs draw the dot twice
                    c.text += "\u0307"
                drop.add(id(d))
                break
    return [c for c in chars if id(c) not in drop]


def _is_letter_spaced(chars: List[Char]) -> float:
    """For display text like ``F I G U R E`` return the gap that separates words, else 0."""
    solid = [c for c in chars if not c.text.isspace()]
    if len(solid) < 5:
        return 0.0
    gaps = [b.x0 - a.x1 for a, b in zip(solid, solid[1:])]
    size = statistics.median(c.size for c in solid)
    typical = statistics.median(gaps)
    return typical * 1.9 if typical > 0.22 * size else 0.0


def build_lines(chars: Sequence[Char]) -> List[Line]:
    """Group characters into text lines, top to bottom."""
    chars = [c for c in chars if c.upright]
    main = _main_size(chars)
    if not main:
        return []
    chars = _merge_accents(chars, main)
    baselines: List[List[float]] = []  # [position, weight]
    for c in sorted((c for c in chars if c.size >= 0.85 * main and c.text.strip()),
                    key=lambda c: c.baseline):
        if baselines and c.baseline - baselines[-1][0] <= 0.35 * main:
            pos, n = baselines[-1]
            baselines[-1] = [(pos * n + c.baseline) / (n + 1), n + 1]
        else:
            baselines.append([c.baseline, 1])
    if not baselines:
        return []
    rows: List[List[Char]] = [[] for _ in baselines]
    stray: List[Char] = []
    for c in chars:
        i = min(range(len(baselines)), key=lambda j: abs(baselines[j][0] - c.baseline))
        (rows[i] if abs(baselines[i][0] - c.baseline) <= 0.75 * main else stray).append(c)

    lines: List[Tuple[float, Line]] = []
    for (pos, _), row in zip(baselines, rows):
        text = _render_line(row, pos, main)
        if text:
            lines.append((pos, _make_line(text, row)))
    if stray and len(stray) < len(chars):  # small print far from any main line
        for line in build_lines(stray):
            lines.append((line.bbox[3], line))
    return [ln for _, ln in sorted(lines, key=lambda t: t[0])]


def _make_line(text: str, row: Sequence[Char]) -> Line:
    solid = [c for c in row if c.text.strip()] or list(row)
    bbox = (min(c.x0 for c in solid), min(c.baseline - c.size * 0.8 for c in solid),
            max(c.x1 for c in solid), max(c.baseline + c.size * 0.2 for c in solid))
    return Line(text, bbox, sum(is_math_font(c.font) for c in solid) / len(solid))


# --------------------------------------------------------------------------
# Lines -> paragraph text
# --------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def vocabulary(texts: Iterable[str]) -> Counter:
    """Words seen inside lines; used to decide whether a line-end hyphen is real."""
    vocab: Counter = Counter()
    for t in texts:
        vocab.update(w.lower() for w in _WORD.findall(t))
    return vocab


def join_lines(lines: Sequence[str], vocab: Optional[Counter] = None) -> str:
    """Join wrapped lines into one paragraph, undoing end-of-line hyphenation."""
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m1 = re.search(r"([A-Za-z]+)[-­]$", out)
        m2 = re.match(r"([a-z]+)", line)
        if m1 and m2:
            joined = (m1.group(1) + m2.group(1)).lower()
            hyphened = f"{m1.group(1)}-{m2.group(1)}".lower()
            keep = vocab is not None and vocab[hyphened] > vocab[joined]
            out = (out if keep else out[:-1]) + line
        else:
            out = f"{out} {line}" if out else line
    return out


_SPACED = re.compile(r"\b(?:[A-Z] ){3,}[A-Z]\b")
_KNOWN = [
    (re.compile(r"\bT\s?A\s?B\s?L\s?E\s*(?=[A-Z]?\s?\.?\s?\d)"), "TABLE "),
    (re.compile(r"\bE\s?X\s?A\s?M\s?P\s?L\s?E\b"), "EXAMPLE"),
    (re.compile(r"\bF\s?l\s?u\s?i\s?d\s?s\s+i\s?n\s+t\s?h\s?e\s+N\s?e\s?w\s?s\b"),
     "Fluids in the News"),
]


# "TABLE 1 1 . 3" -> "TABLE 11.3"
_LABEL_NUMBER = re.compile(
    r"\b(TABLE|FIGURE|EXAMPLE)\s*((?:E?[A-Z])?\s?(?:\d\s?){0,2}\s*\.\s*\d(?:\s?\d){0,2})(?![\d.])")


def clean_text(text: str) -> str:
    """Collapse decorative letter spacing (``F I G U R E`` -> ``FIGURE``) and bullets."""
    text = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), text)
    for pattern, repl in _KNOWN:
        text = pattern.sub(repl, text)
    text = _LABEL_NUMBER.sub(lambda m: f"{m.group(1)} " + re.sub(r"\s", "", m.group(2)), text)
    text = text.replace("■", " ").replace("­", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def table_rows(chars: Sequence[Char], min_gap: float = 1.2) -> List[List[str]]:
    """Split each line of a table into cells at wide gaps (fallback table reader)."""
    chars = [c for c in chars if c.upright]
    main = _main_size(chars)
    rows: List[List[str]] = []
    if not main:
        return rows
    remaining = sorted(chars, key=lambda c: c.baseline)
    clusters: List[Tuple[float, List[Char]]] = []
    for c in remaining:
        if c.size >= 0.85 * main and c.text.strip():
            if clusters and c.baseline - clusters[-1][0] <= 0.35 * main:
                clusters[-1][1].append(c)
            else:
                clusters.append((c.baseline, [c]))
    for c in remaining:
        if clusters and not (c.size >= 0.85 * main and c.text.strip()):
            near = min(clusters, key=lambda t: abs(t[0] - c.baseline))
            if abs(near[0] - c.baseline) <= 0.75 * main:
                near[1].append(c)
    for base, row in clusters:
        row.sort(key=lambda c: c.x0)
        solid = [c for c in row if not c.text.isspace()]
        cells: List[List[Char]] = []
        for c in solid:
            if cells and c.x0 - cells[-1][-1].x1 < min_gap * main:
                cells[-1].append(c)
            else:
                cells.append([c])
        rows.append([_render_line(cell, base, main) for cell in cells])
    return rows
