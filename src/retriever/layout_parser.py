"""Turn PDF pages into ordered blocks: paragraphs, headings, equations, tables, figures.

For every page:
  1. A layout-detection model (YOLOX) looks at a picture of the page and returns boxes
     labelled Text, Section-header, Formula, Table, Picture, Caption, ...
  2. The PDF's own characters (``native_text``) are dropped into those boxes, so the
     words are exact. Pages without a text layer (scans) are OCR'd box by box instead.
  3. Characters outside every box are rescued: figure labels extend their figure,
     equation numbers join their equation, the rest becomes text.
  4. Boxes are put in reading order (columns, margin notes) and figures, tables and
     equations are cropped from a high-resolution rendering for the vision model.
"""

import base64
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.retriever.native_text import (
    BBox,
    Char,
    build_lines,
    clean_text,
    is_math_font,
    join_lines,
    read_chars,
    table_rows,
    vocabulary,
)

logger = logging.getLogger(__name__)

KIND = {
    "Text": "text", "List-item": "text", "Footnote": "text",
    "Title": "heading", "Section-header": "heading", "Caption": "caption",
    "Picture": "figure", "Table": "table", "Formula": "equation",
    "Page-header": "noise", "Page-footer": "noise",
}
MIN_PROB = 0.30
LAYOUT_DPI = 150
EQUATION_DPI = 200
HEADER_BAND = 0.075   # top share of the page that holds running headers
FOOTER_BAND = 0.955

EQ_NUMBER = re.compile(r"\((\d{1,2}(?:\.\d{1,3})?[a-z]?)\)\s*$")
LABEL = re.compile(
    r"^\W*(FIGURE|Figure|TABLE|Table)\s+((?:E?[A-Z]\.\d+|[A-Z]?\d+(?:\.\d+)?)[a-z]?)(?![\w])")


@dataclass
class Region:
    kind: str
    bbox: BBox
    prob: float = 1.0
    chars: List[Char] = field(default_factory=list)
    text: str = ""
    number: str = ""
    ocr: bool = False
    drawn: int = 0          # drawn maths glyphs inside a text box (see DRAWN_MIN)


# -- geometry ---------------------------------------------------------------

def area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap(a: BBox, b: BBox) -> float:
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def union(*boxes: BBox) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def gap(a: BBox, b: BBox) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return (dx * dx + dy * dy) ** 0.5


def char_box(chars: Sequence[Char]) -> BBox:
    return (min(c.x0 for c in chars), min(c.baseline - 0.8 * c.size for c in chars),
            max(c.x1 for c in chars), max(c.baseline + 0.25 * c.size for c in chars))


# -- step 1: layout model ----------------------------------------------------

_model = None


def detect_regions(image) -> List[Region]:
    """Run the layout model on a page picture rendered at ``LAYOUT_DPI``."""
    global _model
    if _model is None:
        from unstructured_inference.models.base import get_model

        _model = get_model(None)
    k = 72.0 / LAYOUT_DPI
    out = []
    for e in _model.predict(image).as_list():
        kind = KIND.get(str(e.type))
        prob = float(e.prob or 0)
        if kind and prob >= MIN_PROB:
            b = e.bbox
            out.append(Region(kind, (b.x1 * k, b.y1 * k, b.x2 * k, b.y2 * k), prob))
    return _drop_nested(out)


def _drop_nested(regions: List[Region]) -> List[Region]:
    keep = list(regions)
    for r in sorted(regions, key=lambda r: -area(r.bbox)):
        inside = [s for s in keep if s is not r and s.kind == r.kind
                  and overlap(r.bbox, s.bbox) > 0.85 * max(1.0, area(s.bbox))
                  and area(s.bbox) < area(r.bbox)]
        if not inside:
            continue
        if r.kind == "figure" or r.prob >= max(s.prob for s in inside):
            keep = [x for x in keep if not any(x is s for s in inside)]
        else:
            keep = [x for x in keep if x is not r]
    return keep


# -- steps 2 and 3: characters into regions ---------------------------------

def _region_for(c: Char, regions: Sequence[Region]) -> Optional[Region]:
    x, y = c.anchor
    hits = [r for r in regions if r.bbox[0] - 2 <= x <= r.bbox[2] + 2
            and r.bbox[1] - 2 <= y <= r.bbox[3] + 2]
    if not hits:
        return None
    captions = [r for r in hits if r.kind == "caption"]
    if captions:
        return captions[0]
    solid = [r for r in hits if r.kind in ("figure", "table")]
    return min(solid or hits, key=lambda r: area(r.bbox))


def _clusters(chars: Sequence[Char], dx: float = 11.0, dy: float = 4.0) -> List[List[Char]]:
    """Group leftover characters that sit close together."""
    groups: List[Tuple[BBox, List[Char]]] = []
    for c in sorted(chars, key=lambda c: (round(c.baseline), c.x0)):
        if not c.text.strip():
            continue
        box = char_box([c])
        near = (box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy)
        touching = [g for g in groups if overlap(near, g[0]) > 0]
        groups = [g for g in groups if not any(g is t for t in touching)]
        merged = [c] + [x for _, g in touching for x in g]
        groups.append((union(box, *[b for b, _ in touching]), merged))
    return [g for _, g in groups]


def _plain(chars: Sequence[Char]) -> str:
    return clean_text(" ".join(ln.text for ln in build_lines(chars)))


def _looks_like_sentence(text: str) -> bool:
    return len(re.findall(r"\b[a-z]{3,}\b", text)) >= 5


def _reclaim_caption_text(regions: List[Region]) -> None:
    """Caption lines cut by an overlapping figure box: take the missing letters back."""
    figures = [r for r in regions if r.kind == "figure"]
    for cap in (r for r in regions if r.kind == "caption" and r.chars):
        styles = {(c.font, round(c.size, 1)) for c in cap.chars}
        for fig in figures:
            if gap(cap.bbox, fig.bbox) > 6:
                continue
            pool = [c for c in fig.chars if (c.font, round(c.size, 1)) in styles]
            grew = True
            while grew:
                grew = False
                for c in list(pool):
                    if any(abs(c.baseline - k.baseline) < 2
                           and -1 < max(c.x0 - k.x1, k.x0 - c.x1) < 5 for k in cap.chars):
                        cap.chars.append(c)
                        pool.remove(c)
                        grew = True
            ids = {id(c) for c in cap.chars}
            fig.chars = [c for c in fig.chars if id(c) not in ids]


def _complete_captions(regions: List[Region]) -> None:
    """``FIGURE 2.27`` boxed alone: take the rest of its line back from the figure.

    Only letters no larger than the label's count: a label in the margin can sit on the
    same line as the body text ("FIGURE E5.21b   Thus, w = 797 kJ/kg"), and that text
    is part of the page, not of the caption.
    """
    for cap in (r for r in regions if r.kind == "caption" and r.chars):
        text = _plain(cap.chars)
        m = LABEL.match(text)
        if not m or len(text) > m.end() + 2:
            continue
        base = max(c.baseline for c in cap.chars)
        right = max(c.x1 for c in cap.chars)
        largest = max(c.size for c in cap.chars) + 0.3
        for fig in (r for r in regions if r.kind == "figure"):
            rest = [c for c in fig.chars if abs(c.baseline - base) < 3 and c.x0 >= right - 1
                    and c.size <= largest]
            if rest:
                cap.chars.extend(rest)
                ids = {id(c) for c in rest}
                fig.chars = [c for c in fig.chars if id(c) not in ids]


def assign_chars(regions: List[Region], chars: Sequence[Char], size: Tuple[float, float]
                 ) -> List[Region]:
    """Fill regions with characters and rescue the ones outside every region."""
    width, height = size
    left: List[Char] = []
    for c in chars:
        r = _region_for(c, regions)
        (r.chars if r is not None else left).append(c)

    _complete_captions(regions)
    extra: List[Region] = []
    for group in _clusters(left):
        box = char_box(group)
        text = _plain(group)
        maths = sum(is_math_font(c.font) for c in group) / len(group)
        if not text or box[3] < HEADER_BAND * height or box[1] > FOOTER_BAND * height:
            continue
        near = sorted(((gap(box, r.bbox), i, r) for i, r in enumerate(regions)),
                      key=lambda t: t[:2])
        eq = next((r for g, _, r in near if r.kind == "equation" and r.chars
                   and min(box[3], r.bbox[3]) - max(box[1], r.bbox[1]) > 0
                   and (EQ_NUMBER.search(text) or g < 12)
                   and not _looks_like_sentence(text)), None)
        fig = next((r for g, _, r in near if r.kind == "figure" and g < 16), None)
        # The end of a line that sticks out of its box ("a" + "s").
        host = next((r for g, _, r in near if g < 4 and len(group) <= 8 and r.chars
                     and r.kind in ("text", "heading", "caption", "table")
                     and min(box[3], r.bbox[3]) - max(box[1], r.bbox[1]) > 0.5 * (box[3] - box[1])
                     ), None)
        if host is not None and not LABEL.match(text):
            host.chars.extend(group)
        elif eq is not None:
            eq.chars.extend(group)
        elif LABEL.match(text):
            extra.append(Region("caption", box, 0.5, group))
        elif fig is not None and len(text) < 60 and not _looks_like_sentence(text):
            fig.chars.extend(group)
            fig.bbox = union(fig.bbox, box)
        elif maths > 0.25 and len(group) >= 3 and re.search(r"[=<>≤≥≈∝~]", text):
            extra.append(Region("equation", box, 0.5, group))
        elif len(re.findall(r"\w", text)) >= 3 or re.fullmatch(r"[a-z]{2,}", text):
            extra.append(Region("text", box, 0.5, group))
    regions = regions + extra
    _reclaim_caption_text(regions)
    return regions + _release_body_text(regions)


def _release_body_text(regions: List[Region]) -> List[Region]:
    """Lines of body text that a figure box happens to cover go back to the text.

    The layout model's figure boxes are generous. When one reaches over lines of the page's
    text ("Thus, w = 797 kJ/kg (Ans)" under a margin figure), those lines would be lost
    from the text and end up in the figure's caption. Starting at the top and at the bottom
    edge of the box, lines set in the page's body font are handed back until the first line
    that is not (the drawing's own labels use other fonts or sizes).
    """
    styles = Counter((c.font, round(c.size, 1)) for r in regions if r.kind == "text"
                     for c in r.chars if c.text.strip())
    total = sum(styles.values())
    main = {st for st, n in styles.items() if n >= 0.1 * total}
    if not main:
        return []
    families = {f.split("-")[0] for f, _ in main}
    sizes = {sz for _, sz in main}
    smallest = min(sizes)

    def is_body(c: Char) -> bool:
        if not any(abs(c.size - sz) < 0.3 for sz in sizes):
            return False
        return c.font.split("-")[0] in families or is_math_font(c.font)

    released: List[Region] = []
    for fig in [r for r in regions if r.kind == "figure" and r.chars]:
        lines: List[List[Char]] = []
        for c in sorted(fig.chars, key=lambda c: c.baseline):
            if lines and c.baseline - lines[-1][-1].baseline < 0.3 * smallest:
                lines[-1].append(c)
            else:
                lines.append([c])

        def body_part(line: List[Char]) -> List[Char]:
            """The line from its first body-font letter on (a margin label may precede)."""
            first = min((c.x0 for c in line if c.text.strip() and is_body(c)), default=None)
            if first is None:
                return []
            part = [c for c in line if c.x0 >= first - 2]
            big = [c for c in part if c.text.strip() and c.size >= 0.8 * smallest]
            share = sum(map(is_body, big)) / max(1, len(big))
            return part if big and (share >= 0.8 if len(big) >= 4 else share == 1) else []

        def is_small(line: List[Char]) -> bool:  # sub/superscripts of the line above
            return all(c.size < 0.8 * smallest for c in line if c.text.strip())

        taken: List[Char] = []
        for order in (lines, lines[::-1]):
            for line in order:
                part = body_part(line) or (line if taken and is_small(line) else [])
                if part:
                    taken += [c for c in part if c not in taken]
                elif line[0] not in taken:
                    break
        if sum(1 for c in taken if c.text.strip()) >= 15:
            ids = {id(c) for c in taken}
            fig.chars = [c for c in fig.chars if id(c) not in ids]
            released.append(Region("text", char_box(taken), 0.5, taken))
    return released


def _finish_region(r: Region, vocab: Optional[Counter]) -> None:
    """Compute the region's text (and equation number) from its characters."""
    if r.ocr or not r.chars:
        return
    lines = build_lines(r.chars)
    if r.kind == "equation":
        r.text = clean_text(" ".join(ln.text for ln in lines))
        for ln in lines:
            m = EQ_NUMBER.search(ln.text)
            if m:
                r.number = m.group(1)
        return
    r.text = clean_text(join_lines([ln.text for ln in lines], vocab))
    if r.kind == "text" and len(r.text) < 130:
        m = EQ_NUMBER.search(r.text)
        maths = sum(ln.math_ratio for ln in lines) / max(1, len(lines))
        words = len(re.findall(r"\b[A-Za-z]{4,}\b", r.text))
        if words <= 2 and ((m and "." in m.group(1) and re.search(r"[=<>≤≥≈∝]", r.text))
                           or (maths > 0.22 and "=" in r.text)):
            r.kind, r.number = "equation", (m.group(1) if m else "")


def _title_gap(label: BBox, title: BBox) -> float:
    """Distance from a label to its title; on the same line wider spacing is normal."""
    same_line = abs(label[3] - title[3]) < 4
    return gap(label, title) * (0.25 if same_line else 1.0)


def _fix_captions(regions: List[Region]) -> List[Region]:
    """Re-attach split captions and undo paragraphs mislabelled as captions."""
    drop = set()
    for r in regions:
        m = LABEL.match(r.text)
        if not m or r.kind not in ("heading", "caption", "text"):
            continue
        if len(r.text) <= m.end() + 2:  # only "TABLE 1.1": the title is a separate box
            near = [(_title_gap(r.bbox, s.bbox), i, s) for i, s in enumerate(regions)
                    if s is not r and id(s) not in drop and not LABEL.match(s.text)
                    and s.kind in ("caption", "heading", "text") and 0 < len(s.text) < 160
                    and s.bbox[1] >= r.bbox[1] - 4]
            if near and min(near)[0] < 9:
                s = min(near)[2]
                r.text, r.bbox = f"{r.text} {s.text}", union(r.bbox, s.bbox)
                drop.add(id(s))
            r.kind = "caption"
        elif r.kind == "heading" or len(r.text) < 400 and r.text[0] in "FT" \
                and r.text[:6].isupper():
            r.kind = "caption"
    for r in regions:
        if r.kind == "caption" and not LABEL.match(r.text) and (
                len(r.text) > 110 and not re.match(r"V\d+\.\d+", r.text)):
            r.kind = "text"
    return [r for r in regions if id(r) not in drop]


def _merge_equations(regions: List[Region]) -> List[Region]:
    """Join equation boxes that overlap (one formula detected in pieces)."""
    eqs = [r for r in regions if r.kind == "equation"]
    others = [r for r in regions if r.kind != "equation"]
    merged: List[Region] = []
    for r in sorted(eqs, key=lambda r: r.bbox[1]):
        for m in merged:
            smaller = min(area(r.bbox), area(m.bbox)) or 1.0
            if overlap(r.bbox, m.bbox) > 0.25 * smaller:
                m.bbox, m.prob = union(m.bbox, r.bbox), max(m.prob, r.prob)
                m.chars.extend(r.chars)
                break
        else:
            merged.append(r)
    return others + merged


def _is_name_equation_list(lhs: List[Region], rhs: List[Region]) -> bool:
    """A two-column list "name of the law | its equation" is read row by row."""
    return len(lhs) > 1 and all(r.kind == "equation" for r in rhs) \
        and all(r.kind == "text" and len(r.text) < 90 for r in lhs)


# -- step 4: reading order ---------------------------------------------------

def reading_order(regions: List[Region], page_width: float) -> List[Region]:
    """Order regions the way a person reads them: columns first, margin notes last."""

    def vertical_cut(rs: List[Region]) -> Optional[float]:
        """x position of a column gap, if these regions really sit side by side."""
        edges = sorted((r.bbox[0], r.bbox[2]) for r in rs)
        reach, best, best_gap = edges[0][1], None, 3.0
        for x0, x1 in edges[1:]:
            if x0 - reach > best_gap:
                best, best_gap = (reach + x0) / 2, x0 - reach
            reach = max(reach, x1)
        if best is None:
            return None
        lhs = [r for r in rs if (r.bbox[0] + r.bbox[2]) / 2 < best]
        rhs = [r for r in rs if (r.bbox[0] + r.bbox[2]) / 2 >= best]
        beside = any(min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) > 4
                     for a in lhs for b in rhs)
        return best if beside else None

    def bands(rs: List[Region]) -> List[List[Region]]:
        rs = sorted(rs, key=lambda r: r.bbox[1])
        out, reach = [[rs[0]]], rs[0].bbox[3]
        for r in rs[1:]:
            if r.bbox[1] >= reach - 2:
                out.append([r])
            else:
                out[-1].append(r)
            reach = max(reach, r.bbox[3])
        return out

    def order(rs: List[Region], depth: int = 0) -> List[Region]:
        if len(rs) <= 1 or depth > 12:
            return sorted(rs, key=lambda r: (r.bbox[1], r.bbox[0]))
        cut = vertical_cut(rs)
        if cut is not None:
            lhs = [r for r in rs if (r.bbox[0] + r.bbox[2]) / 2 < cut]
            rhs = [r for r in rs if (r.bbox[0] + r.bbox[2]) / 2 >= cut]
            if _is_name_equation_list(lhs, rhs):
                names = {id(r) for r in lhs}  # a name comes just before its equation
                return sorted(rs, key=lambda r: (r.bbox[1] + r.bbox[3]) / 2
                              - (14 if id(r) in names else 0))
            margin = max(r.bbox[2] for r in lhs) < 0.30 * page_width
            first, second = (rhs, lhs) if margin else (lhs, rhs)
            return order(first, depth + 1) + order(second, depth + 1)
        groups = bands(rs)
        if len(groups) == 1:
            return sorted(rs, key=lambda r: (r.bbox[1], r.bbox[0]))
        runs: List[List[Region]] = [groups[0]]
        for g in groups[1:]:
            both = runs[-1] + g
            if len(both) > 1 and vertical_cut(both) is not None \
                    and (len(runs[-1]) == 1 or vertical_cut(runs[-1]) is not None):
                runs[-1] = both
            else:
                runs.append(g)
        if len(runs) == 1:
            runs = groups
        return [r for run in runs for r in order(run, depth + 1)]

    # A numbered section heading or example title starts a new part of the page.
    parts: List[List[Region]] = [[]]
    for r in sorted(regions, key=lambda r: r.bbox[1]):
        beside = any(s is not r and min(r.bbox[3], s.bbox[3]) - max(r.bbox[1], s.bbox[1]) > 4
                     for s in regions)
        if r.kind == "heading" and not beside and _NEW_PART.match(r.text):
            parts.append([])
        parts[-1].append(r)
    return [r for part in parts if part for r in order(part)]


_NEW_PART = re.compile(r"(\d{1,2}(\.\d+)+\s+\S|EXAMPLE|SOLUTION|Fluids in the News)")


# -- cropping ----------------------------------------------------------------

def encode(image, max_side: int, fmt: str = "JPEG") -> str:
    image = image.convert("RGB")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    image.save(buf, format=fmt, **({"quality": 88} if fmt == "JPEG" else {}))
    return base64.b64encode(buf.getvalue()).decode()


class PageRenderer:
    """Renders pages on demand and crops boxes given in PDF points."""

    def __init__(self, pdf_path: str):
        import pypdfium2 as pdfium

        self.doc = pdfium.PdfDocument(pdf_path)
        self._cache: Dict[Tuple[int, int], object] = {}

    def page(self, index: int, dpi: int):
        key = (index, dpi)
        if key not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[0] == index}
            self._cache[key] = self.doc[index].render(scale=dpi / 72).to_pil().convert("RGB")
        return self._cache[key]

    def crop(self, index: int, bbox: BBox, dpi: int, pad: float):
        im = self.page(index, dpi)
        k = dpi / 72
        box = (max(0, int((bbox[0] - pad) * k)), max(0, int((bbox[1] - pad) * k)),
               min(im.width, int((bbox[2] + pad) * k) + 1),
               min(im.height, int((bbox[3] + pad) * k) + 1))
        return im.crop(box)

    def close(self):
        self.doc.close()


# -- OCR for scanned pages ---------------------------------------------------

def _ocr_regions(regions: List[Region], renderer: PageRenderer, index: int) -> None:
    from unstructured_pytesseract import image_to_string

    for r in regions:
        if r.kind in ("noise", "figure"):
            continue
        text = image_to_string(renderer.crop(index, r.bbox, 300, 4), config="--psm 6")
        r.text, r.ocr = clean_text(join_lines(text.splitlines())), True
        if r.kind == "equation":
            m = EQ_NUMBER.search(r.text)
            r.number = m.group(1) if m else ""


# -- whole file --------------------------------------------------------------

@dataclass
class PageLayout:
    page: int                # 1-based within this file
    size: Tuple[float, float]
    regions: List[Region]    # in reading order, noise removed


DRAWN_MIN = 3  # a text box with this many drawn glyphs has maths that its characters miss


def count_drawn(regions: List[Region], shapes: Sequence[BBox]) -> None:
    """Mark text boxes that contain mathematics drawn as shapes instead of characters."""
    for r in regions:
        if r.kind == "text":
            r.drawn = sum(1 for s in shapes if r.bbox[0] <= (s[0] + s[2]) / 2 <= r.bbox[2]
                          and r.bbox[1] <= (s[1] + s[3]) / 2 <= r.bbox[3])


def parse_layout(pdf_path: str, renderer: Optional[PageRenderer] = None,
                 detector=None, drawn_math: bool = False) -> List[PageLayout]:
    """Detect, fill and order the regions of every page."""
    detector = detector or detect_regions
    own = renderer is None
    renderer = renderer or PageRenderer(pdf_path)
    drawn: Optional[list] = [] if drawn_math else None
    pages = read_chars(pdf_path, drawn=drawn)
    vocab = vocabulary(ln.text for _, chars in pages for ln in build_lines(chars))
    out: List[PageLayout] = []
    try:
        for i, (size, chars) in enumerate(pages):
            regions = [r for r in detector(renderer.page(i, LAYOUT_DPI))]
            # Running headers are often labelled as section headings.
            for r in regions:
                if r.bbox[3] < HEADER_BAND * size[1] and r.kind in ("heading", "text"):
                    r.kind = "noise"
            if len([c for c in chars if c.text.strip()]) < 20 and regions:
                _ocr_regions(regions, renderer, i)
            else:
                regions = assign_chars(_merge_equations(regions), chars, size)
                for r in regions:
                    if r.chars and r.kind not in ("figure", "noise"):
                        box = char_box([c for c in r.chars if c.text.strip()] or r.chars)
                        r.bbox = union(r.bbox, box) if r.kind != "text" else box
                    _finish_region(r, vocab)
                if drawn is not None:
                    count_drawn(regions, drawn[i])
            regions = _fix_captions(regions)
            regions = [r for r in regions if r.kind in ("figure", "table", "equation")
                       or (r.kind != "noise" and len(r.text) >= 3)]
            regions = [r for r in regions if not (r.kind == "equation" and not r.text
                                                  and not r.ocr and r.prob < 0.5)]
            out.append(PageLayout(i + 1, size, reading_order(regions, size[0])))
    finally:
        if own:
            renderer.close()
    return out


def rows_to_markdown(rows: List[List[str]]) -> str:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    cells = [[c.replace("|", "\\|") for c in r] + [""] * (width - len(r)) for r in rows]
    head, body = cells[0], cells[1:]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * width]
                     + ["| " + " | ".join(r) + " |" for r in body])


def region_table_markdown(r: Region) -> str:
    """Table as Markdown from character positions alone (no model)."""
    return rows_to_markdown([[clean_text(c) for c in row] for row in table_rows(r.chars)])
