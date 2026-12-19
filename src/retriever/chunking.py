"""Cut the parsed text into parent chunks (read by the model) and children (searched).

Rules, in plain words:
  * a chunk never crosses a section boundary;
  * a worked example starts its own chunk, and its parts remember that they belong together
    (the retriever puts them back together, so the model sees question *and* answer);
  * an equation is never cut, and stays with the sentence that introduces it and with the
    "where p is the pressure ..." text that explains its symbols;
  * a leftover of a few words is added to the chunk before it;
  * small "children" are what search matches; the larger "parent" is what the answering
    model reads (retrieve small, read large).
"""

import re
from dataclasses import dataclass, replace
from typing import Callable, List, Sequence, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.retriever.book_profile import BookProfile
from src.retriever.parsing import Block

INLINE_TABLE_CHARS = 900  # larger tables are indexed on their own, not inside the text
# How a worked example starts and ends depends on the book (book_profile.py). The default
# fits "EXAMPLE 5.24" / "EXAMPLE A.1" ... "(Ans)" / "COMMENT".
EXAMPLE_TITLE = re.compile(BookProfile().example_title)
_EXPLAINS = re.compile(r"^(?:where|in which|with)\b")  # "where V is the velocity ..."
MIN_PARENT_CHARS = 250
_PROBLEM = re.compile(r"^\W*(\d{1,2}\.\d{1,3})\W*\s")


@dataclass
class TextChunk:
    content: str                           # parent text, equations as LaTeX
    section: str
    role: str
    pages: List[int]
    refs: List[str]                        # equations/examples/problems defined here
    children: List[Tuple[str, List[int]]]  # (text to index, pages)
    title: str = ""                        # "EXAMPLE 5.24 Energy ..." on every part of it
    example: str = ""                      # "5.24" on every part of a worked example


def _search_text(b: Block) -> str:
    """What search sees: the checked transcription of a paragraph with drawn maths."""
    return b.latex if b.kind == "text" and b.latex else b.text


def _example_title(unit: List[Block]) -> str:
    """ "EXAMPLE 9.6" with its name, also when the name is printed on the next line."""
    first = unit[0].text.split("\n")[0][:120]
    if len(first) < 16 and len(unit) > 1 and unit[1].kind == "heading" \
            and len(unit[1].text) < 80:
        first = f"{first} {unit[1].text}"
    return first


def _is_name_line(prev: Block, label: Block) -> bool:
    """A short line just before an example's number, on the same page, that is not the
    end of a sentence."""
    text = prev.text.strip()
    return (prev.kind in ("text", "heading") and prev.page == label.page
            and (prev.section, prev.role) == (label.section, label.role)
            and 0 < len(text) < 80 and "\n" not in text and not text.endswith((".", ":", ";")))


def _block_refs(b: Block, example=EXAMPLE_TITLE) -> List[str]:
    if b.kind == "equation":
        return [f"eq:{b.number.lower()}"] if "." in b.number else []
    if m := example.match(b.text):
        return [f"example:{m.group(1).lower()}"]
    if b.role == "problem" and (m := _PROBLEM.match(b.text)):
        return [f"problem:{m.group(1)}"]
    return []


def _pack(items: List[Block], size: int, text_of: Callable[[Block], str]) -> List[List[Block]]:
    """Greedily group consecutive blocks up to ``size`` characters."""
    groups: List[List[Block]] = []
    length = 0
    for b in items:
        n = len(text_of(b)) + 1
        if groups and length + n > size and _EXPLAINS.match(b.text) \
                and groups[-1][-1].kind == "equation":
            # Start the new chunk at the equations, not at their explanation.
            cut = len(groups[-1])
            while cut and (groups[-1][cut - 1].kind == "equation"
                           or len(groups[-1][cut - 1].text) < 40):
                cut -= 1
            if cut and groups[-1][cut - 1].text.rstrip().endswith((":", "as", "by", "is")):
                cut -= 1
            moved = groups[-1][cut:]
            if sum(len(text_of(x)) + 1 for x in moved) + n <= size * 1.35:
                groups[-1] = groups[-1][:cut]
                groups = [g for g in groups if g] + [moved + [b]]
                length = sum(len(text_of(x)) + 1 for x in groups[-1])
                continue
        glue = groups and b.kind == "equation" and length + n <= size * 1.35
        if groups and (length + n <= size or glue):
            groups[-1].append(b)
            length += n
            continue
        carried: List[Block] = []
        if groups and b.kind == "equation" and len(groups[-1]) > 1 \
                and groups[-1][-1].kind == "text" and len(groups[-1][-1].text) < size / 2:
            carried = [groups[-1].pop()]  # bring the introducing sentence along
        groups.append(carried + [b])
        length = sum(len(text_of(x)) + 1 for x in groups[-1])
    return groups


def _splitter(size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, keep_separator="end",
        separators=["\n", ". ", "; ", ", ", " ", ""],
    )


def build_chunks(blocks: Sequence[Block], parent_size: int = 2000, child_size: int = 400,
                 child_overlap: int = 50, profile: BookProfile = BookProfile()
                 ) -> List[TextChunk]:
    parent_split, child_split = _splitter(parent_size, 0), _splitter(child_size, child_overlap)
    example_re = re.compile(profile.example_title)
    answer_re = re.compile(profile.example_end)

    flow: List[Block] = []
    for b in blocks:
        if b.role == "skip" or not b.text.strip():
            continue
        if b.kind == "text" and "=" not in b.text and not re.search(r"[A-Za-z]{2,}", b.text):
            continue  # stray page numbers and loose symbols
        if b.kind == "table" and (len(b.text) > INLINE_TABLE_CHARS or is_letter_banner(b.text)):
            continue
        if len(b.text) > parent_size and b.kind != "equation":
            flow.extend(Block(b.kind, piece, b.page, section=b.section, role=b.role)
                        for piece in parent_split.split_text(b.text))
        else:
            flow.append(b)

    units: List[List[Block]] = []
    for b in flow:
        prev = units[-1][-1] if units else None
        starts_example = b.kind != "equation" and bool(example_re.match(b.text))
        if starts_example and profile.example_title_before and prev is not None \
                and _is_name_line(prev, b):
            # "The speed of sound" / "example 3": the name joins its example, after the
            # number, as in books that print "EXAMPLE 9.6" / name.
            units[-1].pop()
            if not units[-1]:
                units.pop()
            units.append([b, replace(prev, kind="heading")])
            continue
        if prev is None or (b.section, b.role) != (prev.section, prev.role) or starts_example:
            units.append([])
        units[-1].append(b)

    out: List[TextChunk] = []
    for unit in units:
        # Size is measured on the printed characters: LaTeX is 2-3 times longer, and
        # counting it would cut pages with many equations into fragments.
        groups = _pack(unit, parent_size, lambda b: b.text)
        for i in range(len(groups) - 1, 0, -1):
            if sum(len(b.text) for b in groups[i]) < MIN_PARENT_CHARS:
                groups[i - 1].extend(groups.pop(i))
        example = example_re.match(unit[0].text)
        # An example ends at its last "(Ans)" or COMMENT (book profile: example_end); what
        # follows is ordinary text.
        last_part = max([i for i, g in enumerate(groups)
                         if any(answer_re.search(b.text) for b in g)] or [1]) if example else -1
        for i, group in enumerate(groups):
            if all(b.kind == "heading" for b in group):
                continue  # a title alone says nothing; it is kept in ``section``
            in_example = example is not None and i <= last_part
            children: List[Tuple[str, List[int]]] = []
            for sub in _pack(group, child_size, _search_text):
                text = "\n".join(_search_text(b) for b in sub)
                pages = _pages(sub)
                if len(text) > child_size * 1.35:
                    children.extend((t, pages) for t in child_split.split_text(text))
                else:
                    children.append((text, pages))
            out.append(TextChunk(
                content="\n\n".join(b.content for b in group),
                section=group[0].section, role=group[0].role, pages=_pages(group),
                refs=list(dict.fromkeys(
                    ([f"example:{example.group(1).lower()}"] if in_example else [])
                    + [r for b in group for r in _block_refs(b, example_re)])),
                children=children,
                title=_example_title(unit) if in_example else "",
                example=example.group(1).lower() if in_example else "",
            ))
    return out


def is_letter_banner(table: str) -> bool:
    """A decorative heading ("F l u i d s  i n  t h e  N e w s") mistaken for a table."""
    cells = [c.strip() for c in table.replace("---", "").replace("\n", "|").split("|")]
    cells = [c for c in cells if c]
    return len(cells) > 5 and sum(len(c) == 1 and c.isalpha() for c in cells) > 0.8 * len(cells)


def _pages(blocks: Sequence[Block]) -> List[int]:
    return sorted({b.page for b in blocks if b.page is not None})
