"""PDF -> structured document: text blocks, equations, tables and figures with context.

``layout_parser`` finds and reads the boxes on each page. This module turns them into a
``ParsedDocument`` (what the index is built from): it links captions to figures, finds
the text that discusses each figure, and assigns chapter/section names. ``chunking``
then cuts the text into searchable pieces.

Long PDFs are parsed a few pages at a time and every finished part is saved, so an
interrupted run resumes where it stopped.
"""

import json
import logging
import os
import re
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.retriever.book_profile import BookProfile

logger = logging.getLogger(__name__)

PARSE_VERSION = 8  # bump when parsing output changes; saved page chunks are then redone

# Figures whose longest side is below this many pixels (at 150 DPI) are icons, bullets and
# decorations. In sample.pdf the video icons are <= 100 px and real photos start at 150 px.
DEFAULT_MIN_IMAGE_SIDE = 120
MIN_IMAGE_SHORT_SIDE = 32   # thin strips (rules, borders) are decorative
FIGURE_DPI = 300
MAX_FIGURE_SIDE = 1024
MAX_TABLE_SIDE = 1500
CONTEXT_CHARS = 450

Outline = List[Tuple[int, str, int]]  # (level, title, 1-based page)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Block:
    """One item of the text flow, in reading order."""
    kind: str                     # text | heading | caption | equation | table
    text: str                     # exact characters from the PDF (or OCR for scans)
    page: Optional[int]
    number: str = ""              # equation number, e.g. "2.8"
    b64: str = ""                 # picture for the vision model (equation, or text whose
                                  # maths is drawn as shapes)
    latex: str = ""               # filled in during enrichment (for text: a transcription)
    section: str = ""             # "2 Fluid Statics > 2.3 Pressure Variation ..."
    role: str = ""                # "" | "problem" | "skip"
    bbox: Tuple[float, ...] = ()

    @property
    def content(self) -> str:
        """Text shown to the answering model."""
        if self.kind == "equation" and self.latex:
            tag = f" \\tag{{{self.number}}}" if self.number else ""
            return f"$${self.latex}{tag}$$"
        if self.kind == "text" and self.latex:
            return self.latex  # checked transcription of text with drawn maths
        return self.text


@dataclass
class ParsedTable:
    html: str                     # Markdown (or HTML) body
    text: str
    page: Optional[int]
    b64: str = ""
    caption: str = ""
    context: str = ""
    section: str = ""
    role: str = ""
    summary: str = ""             # filled in during enrichment


@dataclass
class ParsedImage:
    b64: str
    page: Optional[int]
    caption: str = ""
    ocr_text: str = ""            # labels printed inside the figure
    context: str = ""             # text of the book that discusses the figure
    section: str = ""
    role: str = ""
    summary: str = ""             # filled in during enrichment


@dataclass
class ParsedDocument:
    blocks: List[Block] = field(default_factory=list)
    tables: List[ParsedTable] = field(default_factory=list)
    images: List[ParsedImage] = field(default_factory=list)
    small_images_skipped: int = 0

    def extend(self, other: "ParsedDocument") -> None:
        self.blocks.extend(other.blocks)
        self.tables.extend(other.tables)
        self.images.extend(other.images)
        self.small_images_skipped += other.small_images_skipped

    def shift_pages(self, offset: int) -> None:
        """Add ``offset`` to every page number (used when parsing a page range)."""
        for item in (*self.blocks, *self.tables, *self.images):
            if item.page is not None:
                item.page += offset

    @property
    def equations(self) -> List[Block]:
        return [b for b in self.blocks if b.kind == "equation"]

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "ParsedDocument":
        return cls(
            blocks=[Block(**b) for b in d["blocks"]],
            tables=[ParsedTable(**t) for t in d.get("tables", [])],
            images=[ParsedImage(**i) for i in d.get("images", [])],
            small_images_skipped=int(d.get("small_images_skipped", 0)),
        )


# --------------------------------------------------------------------------
# References such as "Fig. 2.10", "Eq. 1.9", "Table 1.1"
# --------------------------------------------------------------------------

_REF = re.compile(
    r"\b(fig(?:ure|s|ures)?|eqs?|eqn|equations?|tables?|examples?|problems?|sections?|chapters?)"
    r"\.?\s*\(?\s*((?:E?[A-Z]\.\s?\d{1,2}|[A-Z]?\d{1,2}(?:\.\d{1,3})*)[a-z]?)\b\)?", re.IGNORECASE)
_REF_KIND = {"f": "fig", "t": "table", "p": "problem", "s": "section", "c": "chapter"}


def find_refs(text: str) -> List[str]:
    """``"see Fig. 2.10 and Eq. 1.9"`` -> ``["fig:2.10", "eq:1.9"]``."""
    out = []
    for word, number in _REF.findall(text):
        w = word.lower()
        kind = "example" if w.startswith("ex") else "eq" if w.startswith("e") \
            else _REF_KIND[w[0]]
        ref = f"{kind}:{number.lower().replace(' ', '')}"
        if ref not in out:
            out.append(ref)
    return out


def label_ref(caption: str) -> Optional[str]:
    """Reference defined by a caption: ``"FIGURE 2.10 Simple..."`` -> ``"fig:2.10"``."""
    m = re.match(r"^\W*(figure|table)\s+((?:E?[A-Z]\.\d+|[A-Z]?\d+(?:\.\d+)?)[a-z]?)(?!\w)",
                 caption, re.IGNORECASE)
    if not m:
        return None
    return f"{'fig' if m.group(1).lower() == 'figure' else 'table'}:{m.group(2).lower()}"


# --------------------------------------------------------------------------
# Regions -> document
# --------------------------------------------------------------------------

def is_small_figure(bbox: Sequence[float], min_side_px: int) -> bool:
    """True for icons, bullets and rules (sizes compared at 150 DPI)."""
    if min_side_px <= 0:
        return False
    k = 150 / 72
    w, h = (bbox[2] - bbox[0]) * k, (bbox[3] - bbox[1]) * k
    return max(w, h) < min_side_px or min(w, h) < MIN_IMAGE_SHORT_SIDE


def _pair_captions(regions) -> Dict[int, str]:
    """Caption text for each figure/table region (by ``id``): nearest fitting caption."""
    from src.retriever.layout_parser import LABEL, gap

    captions = [r for r in regions if r.kind == "caption"]
    out: Dict[int, str] = {}
    taken = set()
    pairs = []
    for i, r in enumerate(regions):
        if r.kind not in ("figure", "table"):
            continue
        inside = re.search(r"\bFIGURE\s+(?:E?[A-Z]|[A-Z]?\d+)\.\d+[a-z]?.*$", r.text or "")
        if inside and r.kind == "figure":
            out[id(r)] = inside.group(0)
            continue
        for j, c in enumerate(captions):
            m = LABEL.match(c.text)
            if m and (m.group(1).lower() == "table") != (r.kind == "table"):
                continue
            pairs.append((gap(r.bbox, c.bbox) + (0 if m else 8), i, j, r, c))
    for dist, _, _, r, c in sorted(pairs, key=lambda p: p[:3]):
        if dist > 45 or id(r) in out:
            continue
        if id(c) in taken and dist > 25:
            continue  # parts (a) and (b) may share a caption, but only when adjacent
        out[id(r)] = c.text
        taken.add(id(c))
    return out


def _beside(region, regions) -> str:
    """Main text printed next to a margin figure."""
    best, score = "", 0.0
    for r in regions:
        if r.kind != "text" or len(r.text) < 60:
            continue
        shared = min(r.bbox[3], region.bbox[3]) - max(r.bbox[1], region.bbox[1])
        if shared > score:
            best, score = r.text, shared
    return best[:CONTEXT_CHARS]


def _mentions(number: str, texts: Sequence[str]) -> str:
    """Sentences that mention ``Fig. <number>``."""
    base = re.escape(re.sub(r"(?<=\d)[a-z]$", "", number))
    pat = re.compile(rf"(?:Figs?|Figures?|Tables?)\.?\s*{base}(?![\d.]*\d)", re.IGNORECASE)
    out = ""
    for t in texts:
        if not pat.search(t) or re.match(r"^\W*(FIGURE|TABLE)\b", t):
            continue
        sentences = re.split(r"(?<=[a-z)\d][.?!])\s+(?=[A-Z(])", t)
        for k, s in enumerate(sentences):
            if pat.search(s):
                piece = " ".join(sentences[k:k + 2])
                if piece not in out:
                    out = f"{out} {piece}".strip()
        if len(out) >= CONTEXT_CHARS:
            break
    return out[:CONTEXT_CHARS]


def regions_to_document(pages, renderer, min_image_side: int = 0) -> ParsedDocument:
    """Convert ordered page regions into blocks, tables and figures."""
    from src.retriever.layout_parser import (
        DRAWN_MIN,
        EQUATION_DPI,
        encode,
        region_table_markdown,
    )

    doc = ParsedDocument()
    texts = [r.text for p in pages for r in p.regions if r.kind == "text"]
    for p in pages:
        captions = _pair_captions(p.regions)
        idx = p.page - 1
        for r in p.regions:
            box = tuple(round(v, 1) for v in r.bbox)
            if r.kind == "figure":
                if is_small_figure(r.bbox, min_image_side):
                    doc.small_images_skipped += 1
                    continue
                caption = captions.get(id(r), "")
                ref = label_ref(caption)
                context = (_mentions(ref.split(":")[1], texts) if ref else "") \
                    or _beside(r, p.regions)
                doc.images.append(ParsedImage(
                    b64=encode(renderer.crop(idx, r.bbox, FIGURE_DPI, 4), MAX_FIGURE_SIDE),
                    page=p.page, caption=caption, ocr_text=r.text[:500], context=context,
                ))
            elif r.kind == "table":
                caption = captions.get(id(r), "")
                ref = label_ref(caption)
                body = region_table_markdown(r) if r.chars else r.text
                doc.tables.append(ParsedTable(
                    html=body, text=r.text, page=p.page, caption=caption,
                    context=_mentions(ref.split(":")[1], texts) if ref else _beside(r, p.regions),
                    b64=encode(renderer.crop(idx, r.bbox, FIGURE_DPI, 4), MAX_TABLE_SIDE),
                ))
                doc.blocks.append(Block("table", body, p.page, bbox=box))
            elif r.kind == "equation":
                doc.blocks.append(Block(
                    "equation", r.text, p.page, number=r.number, bbox=box,
                    b64=encode(renderer.crop(idx, r.bbox, EQUATION_DPI, 5), 1600, "PNG"),
                ))
            elif r.kind == "text" and r.drawn >= DRAWN_MIN:
                doc.blocks.append(Block(
                    "text", r.text, p.page, bbox=box,
                    b64=encode(renderer.crop(idx, r.bbox, EQUATION_DPI, 3), 1800, "PNG"),
                ))
            else:
                doc.blocks.append(Block(r.kind, r.text, p.page, bbox=box))
    _join_split_paragraphs(doc.blocks)
    return doc


def _join_split_paragraphs(blocks: List[Block]) -> None:
    """Join a paragraph that continues in the next column or on the next page."""
    i = 0
    while i < len(blocks):
        a = blocks[i]
        if a.kind == "text" and len(a.text) > 80 and not re.search(r"[.?!:;”)]$", a.text) \
                and not a.b64:
            for j in range(i + 1, min(i + 4, len(blocks))):
                b = blocks[j]
                if b.kind in ("equation", "heading") or b.b64:
                    break  # a block with a picture is transcribed as a whole
                if b.kind == "text" and re.match(r"[a-z(]", b.text) and len(b.text) > 25:
                    if re.search(r"[A-Za-z]-$", a.text):
                        a.text = a.text[:-1] + b.text
                    else:
                        a.text = f"{a.text} {b.text}"
                    del blocks[j]
                    break
        i += 1


# --------------------------------------------------------------------------
# Chapters and sections
# --------------------------------------------------------------------------

_SKIP_TITLE = re.compile(
    r"^(cover|title page|copt?yright|about the authors?|preface|featured in|contents|"
    r"table of contents|index|video index|online appendix)", re.IGNORECASE)
_PROBLEM_TITLE = re.compile(r"^((review |lab )?problems|exercises|answers)\b", re.IGNORECASE)
_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\s+([A-Z][^.=]{3,90})$")


def read_outline(pdf_path: str) -> Outline:
    """PDF bookmarks as ``(level, title, page)``; empty when there are none."""
    from pypdf import PdfReader

    out: Outline = []

    def walk(items, level=0):
        for it in items:
            if isinstance(it, list):
                walk(it, level + 1)
            else:
                page = reader.get_destination_page_number(it)
                if page is not None and page >= 0:
                    out.append((level, re.sub(r"\s+", " ", it.title).strip(), page + 1))

    try:
        reader = PdfReader(pdf_path)
        walk(reader.outline)
    except Exception as e:  # damaged bookmarks are common; headings are used instead
        logger.warning("Could not read PDF bookmarks: %s", e)
        return []
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _same_title(a: str, b: str) -> bool:
    from rapidfuzz import fuzz

    a, b = _norm(a), _norm(b)
    return bool(a) and bool(b) and (a == b or fuzz.ratio(a, b) >= 88)


def _section_starts(blocks: List[Block], outline: Outline) -> List[Tuple[int, int, str]]:
    """``(block index, level, title)`` for every section found in the text."""
    if not outline:
        return [(i, m.group(1).count("."), b.text) for i, b in enumerate(blocks)
                if b.kind == "heading" and (m := _NUMBERED.match(b.text))]
    first_page = min((b.page for b in blocks if b.page is not None), default=1)
    last_page = max((b.page for b in blocks if b.page is not None), default=0)
    starts = []
    cursor = 0
    for level, title, page in outline:
        if page > last_page or re.match(r"learning objectives$", title, re.IGNORECASE):
            continue
        if page < first_page:
            starts.append((0, level, title))  # began before this part of the document
            continue
        here = [i for i in range(cursor, len(blocks)) if blocks[i].page == page]
        hit = next((i for i in here if len(blocks[i].text) < 160
                    and blocks[i].kind in ("heading", "text", "caption")
                    and _same_title(blocks[i].text, title)), None)
        if hit is None:  # title drawn as an image or split: use the top of its page
            hit = here[0] if here else next(
                (i for i in range(cursor, len(blocks)) if (blocks[i].page or 0) >= page), None)
        if hit is not None:
            starts.append((hit, level, title))
            cursor = hit
    return starts


def assign_sections(doc: ParsedDocument, outline: Outline,
                    profile: Optional[BookProfile] = None) -> None:
    """Label every block, table and figure with its section path and role."""
    profile = profile or BookProfile()
    problem_title = profile.compiled("problem_titles", re.IGNORECASE)
    problem_heading = profile.compiled("problem_headings", re.IGNORECASE)
    blocks = doc.blocks
    at: Dict[int, List[Tuple[int, str]]] = {}
    for pos, level, title in _section_starts(blocks, outline):
        at.setdefault(pos, []).append((level, title))
    path: List[Tuple[int, str]] = []
    for i, b in enumerate(blocks):
        for level, title in at.get(i, []):
            path = [p for p in path if p[0] < level] + [(level, title)]
        b.section = " > ".join(t for _, t in path)
        b.role = _role(path, problem_title)
        # "(0.881)" at the end of a calculation is a value, not equation number 0.881.
        chapter = re.match(r"(?:Chapter\s+)?([A-Z]|\d{1,2})(?=[.\s])", path[0][1]) if path else None
        if b.kind == "equation" and chapter:
            numbers = re.findall(rf"\(({chapter.group(1)}\.\d{{1,3}}[a-z]?)\)", b.text)
            # Books whose maths is drawn as shapes (OpenStax) print only the number, with
            # no brackets, beside the equation; then it is the block's whole text.
            bare = re.fullmatch(rf"\s*({chapter.group(1)}\.\d{{1,3}}[a-z]?)\s*", b.text)
            numbers = numbers or ([bare.group(1)] if bare else [])
            if numbers:
                b.number = numbers[-1]
            elif "." in b.number:
                b.number = ""
    if problem_heading is not None:
        _homework_after_headings(blocks, problem_heading)
    by_page: Dict[Optional[int], List[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    for item in (*doc.tables, *doc.images):
        near = by_page.get(item.page)
        if near:
            owner = _owner(item, near)
            item.section, item.role = owner.section, owner.role
        if item.role == "skip" and label_ref(item.caption):
            item.section, item.role = "", ""  # numbered tables printed on a cover page


def _owner(item, near: List[Block]) -> Block:
    """Block that decides a figure's section: its caption, else the text beside it."""
    for b in near:
        if item.caption and b.kind == "caption" and b.text == item.caption:
            return b
    for b in near:
        if item.context and b.text.startswith(item.context[:60]):
            return b
    return near[len(near) // 2]


def _role(path: List[Tuple[int, str]], problem_title=None) -> str:
    if any(_SKIP_TITLE.match(t) for _, t in path):
        return "skip"
    if any((problem_title or _PROBLEM_TITLE).match(t) for _, t in path):
        return "problem"
    return ""


def _homework_after_headings(blocks: List[Block], heading) -> None:
    """Homework that starts at a printed heading ("Conceptual Questions") inside a section
    that also holds other material ("Chapter Review"): from that heading to the section's
    end."""
    homework_in = None
    for b in blocks:
        if b.section != homework_in:
            homework_in = None
        if b.kind in ("heading", "text") and len(b.text) < 60 and heading.match(b.text.strip()):
            homework_in = b.section
        if homework_in is not None and b.role == "":
            b.role = "problem"


# --------------------------------------------------------------------------
# Parsing a PDF, in resumable parts
# --------------------------------------------------------------------------

def pdf_page_count(pdf_path: str) -> int:
    from pypdf import PdfReader

    return len(PdfReader(pdf_path).pages)


def write_page_range(pdf_path: str, first: int, last: int, out_path: str) -> None:
    """Copy pages ``first..last`` (1-based) with the hidden print margin trimmed.

    Print-ready PDFs keep a margin (MediaBox) around the visible page (CropBox).
    Renderers show the visible page while text coordinates count from the margin, so
    everything would be shifted. Making both boxes equal removes the mismatch.
    """
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import RectangleObject

    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for i in range(first - 1, last):
        page = writer.add_page(reader.pages[i])
        visible = [float(v) for v in page.cropbox]
        for name in ("mediabox", "cropbox", "trimbox", "bleedbox", "artbox"):
            setattr(page, name, RectangleObject(visible))
    with open(out_path, "wb") as f:
        writer.write(f)


def straighten_sideways_pages(pdf_path: str) -> List[int]:
    """Rotate pages whose text runs sideways (wide tables); returns their 1-based numbers."""
    from pypdf import PdfReader, PdfWriter

    from src.retriever.native_text import read_chars

    turn: Dict[int, int] = {}
    for i, (_, chars) in enumerate(read_chars(pdf_path, visible_only=False)):
        solid = [c for c in chars if c.text.strip()]
        sideways = [c for c in solid if not c.upright]
        if len(solid) >= 40 and len(sideways) > 0.7 * len(solid):
            climbing = sum(c.climbs for c in sideways)
            turn[i] = 90 if climbing > len(sideways) / 2 else 270
    if not turn:
        return []
    writer = PdfWriter(clone_from=PdfReader(pdf_path))
    for i, angle in turn.items():
        page = writer.pages[i]
        page.rotate(angle)
        page.transfer_rotation_to_content()
    with open(pdf_path, "wb") as f:
        writer.write(f)
    return [i + 1 for i in sorted(turn)]


def partition(
    pdf_path: str,
    min_image_side: int = 0,
    first_page: Optional[int] = None,
    last_page: Optional[int] = None,
    drawn_math: bool = False,
) -> ParsedDocument:
    """Parse a PDF (or a page range of it). Page numbers refer to the original file."""
    from src.retriever.layout_parser import PageRenderer, parse_layout

    total = pdf_page_count(pdf_path)
    first = max(1, first_page or 1)
    last = min(total, last_page or total)
    fd, tmp = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    renderer = None
    try:
        write_page_range(pdf_path, first, last, tmp)
        turned = straighten_sideways_pages(tmp)
        if turned:
            logger.info("Rotated sideways pages: %s", [first - 1 + p for p in turned])
        renderer = PageRenderer(tmp)
        doc = regions_to_document(parse_layout(tmp, renderer, drawn_math=drawn_math),
                                  renderer, min_image_side)
    finally:
        if renderer is not None:
            renderer.close()
        Path(tmp).unlink(missing_ok=True)
    doc.shift_pages(first - 1)
    logger.info("Parsed %s pages %d-%d: %s, %d tables, %d figures (%d small skipped)",
                pdf_path, first, last, dict(Counter(b.kind for b in doc.blocks)),
                len(doc.tables), len(doc.images), doc.small_images_skipped)
    return doc


@dataclass
class ChunkProgress:
    """Reported after each page chunk is parsed (or loaded from disk)."""
    chunk_index: int          # 0-based
    num_chunks: int
    first_page: int
    last_page: int
    total_pages: int          # pages in the PDF
    target_pages: int         # pages this run covers (< total_pages with a page limit)
    resumed: bool             # loaded from a previous run instead of parsed now
    parse_seconds: float      # 0 when resumed
    parsed: ParsedDocument    # this chunk only


def chunk_ranges(total_pages: int, pages_per_chunk: int) -> List[Tuple[int, int]]:
    size = max(1, pages_per_chunk)
    return [(s, min(total_pages, s + size - 1)) for s in range(1, total_pages + 1, size)]


def partition_in_chunks(
    pdf_path: str,
    work_dir: str,
    pages_per_chunk: int = 40,
    min_image_side: int = 0,
    page_limit: Optional[int] = None,
    on_chunk: Optional[Callable[[ChunkProgress], None]] = None,
    total_pages: Optional[int] = None,
    partition_fn: Optional[Callable[..., ParsedDocument]] = None,
    outline: Optional[Outline] = None,
    profile: Optional[BookProfile] = None,
) -> ParsedDocument:
    """Parse ``pages_per_chunk`` pages at a time, saving each part to ``work_dir``.

    Parts already on disk are loaded instead of re-parsed, so an interrupted run
    resumes at the first unfinished one. ``on_chunk`` runs after every part (the index
    builder uses it to call the vision model and report progress). With ``page_limit``
    only the parts covering the first ``page_limit`` pages are processed.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    partition_fn = partition_fn or partition
    total = total_pages if total_pages is not None else pdf_page_count(pdf_path)
    limit = min(total, page_limit) if page_limit else total
    ranges = [r for r in chunk_ranges(total, pages_per_chunk) if r[0] <= limit]
    target = ranges[-1][1] if ranges else 0

    merged = ParsedDocument()
    for idx, (first, last) in enumerate(ranges):
        chunk_file = work / f"pages_{first:04d}-{last:04d}.json"
        chunk: Optional[ParsedDocument] = None
        seconds = 0.0
        if chunk_file.exists():
            try:
                chunk = ParsedDocument.from_dict(
                    json.loads(chunk_file.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError, TypeError, KeyError) as e:
                logger.warning("Unreadable chunk file %s, re-parsing: %s", chunk_file, e)
        resumed = chunk is not None
        if chunk is None:
            t0 = time.perf_counter()
            chunk = partition_fn(pdf_path, min_image_side=min_image_side,
                                 first_page=first, last_page=last)
            seconds = time.perf_counter() - t0
            tmp = chunk_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(chunk.to_dict(), ensure_ascii=False), encoding="utf-8")
            tmp.replace(chunk_file)  # atomic: a crash never leaves a half-written chunk
        merged.extend(chunk)
        # A section can start in an earlier part, so label the whole document so far.
        assign_sections(merged, outline or [], profile)
        if on_chunk is not None:
            on_chunk(ChunkProgress(idx, len(ranges), first, last, total, target,
                                   resumed, seconds, chunk))
    return merged


# --------------------------------------------------------------------------
# Page metadata helpers (Chroma only accepts scalar metadata values)
# --------------------------------------------------------------------------

def page_span_metadata(pages: Sequence[Optional[int]]) -> Dict:
    """Build Chroma-safe page metadata from a list of (1-based) page numbers.

    Stored as ``page_number`` (first page), ``page_end`` (last page) and
    ``page_numbers`` (comma-separated string of every page the chunk touches).
    Returns an empty dict when no page is known.
    """
    valid = sorted({int(p) for p in pages if p is not None})
    if not valid:
        return {}
    return {
        "page_number": valid[0],
        "page_end": valid[-1],
        "page_numbers": ",".join(str(p) for p in valid),
    }


def pages_from_metadata(metadata: Optional[Dict]) -> List[int]:
    """Inverse of ``page_span_metadata``: return every page a chunk covers."""
    if not metadata:
        return []
    raw = metadata.get("page_numbers")
    if isinstance(raw, str) and raw.strip():
        out = [int(t) for t in (tok.strip() for tok in raw.split(",")) if t.isdigit()]
        if out:
            return out
    page = metadata.get("page_number")
    if page is None:
        return []
    end = metadata.get("page_end", page)
    try:
        return list(range(int(page), int(end) + 1))
    except (TypeError, ValueError):
        return []
