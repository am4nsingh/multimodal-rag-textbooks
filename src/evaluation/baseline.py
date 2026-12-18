"""The "naive RAG" baselines this pipeline is compared against.

Both use what a first RAG tutorial uses: the text of each page, cut into 1,000-character
pieces with 200 characters of overlap (``RecursiveCharacterTextSplitter``), the same
embedding model (bge-m3), and the 5 pieces closest in meaning. No word search, no
reranker, no section titles, no figures. The answer is written by the same model with the
same prompt as the full pipeline, so the only difference is what the model is given.

  naive          page text from ``pypdf`` (what LangChain's PyPDFLoader returns)
  naive_parsed   page text from this project's exact reader (PDF characters, decoded
                 symbol fonts, checked LaTeX for equations, tables as Markdown), cut the
                 same naive way. The gap between the two is what the reader alone adds.

The pieces and their vectors are saved in ``<index_dir>/naive/`` so repeated runs do not
embed the book again.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.retriever.book_profile import load_profile

logger = logging.getLogger(__name__)

CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 1000, 200, 5


def pypdf_pages(pdf_path: str) -> Dict[int, str]:
    from pypdf import PdfReader

    return {i: (p.extract_text() or "") for i, p in enumerate(PdfReader(pdf_path).pages, 1)}


def parsed_pages(doc) -> Dict[int, str]:
    """Page text from a parsed document: blocks in reading order, then the page's tables."""
    pages: Dict[int, List[str]] = {}
    for b in doc.blocks:
        if b.page is not None and b.role != "skip" and b.content.strip():
            pages.setdefault(b.page, []).append(b.content)
    for t in doc.tables:
        if t.page is not None and t.role != "skip" and (t.html or t.text):
            pages.setdefault(t.page, []).append(t.html or t.text)
    return {p: "\n".join(parts) for p, parts in sorted(pages.items())}


def split_pages(pages: Dict[int, str], source: str) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return [Document(page_content=piece,
                     metadata={"data_type": "text", "source": source, "page_number": page})
            for page, text in pages.items() for piece in splitter.split_text(text)]


class NaiveRetriever:
    """Top-5 meaning search over naive chunks; same interface as the full pipeline."""

    def __init__(self, pipeline, pdf_path: str, source_id: str, mode: str = "naive",
                 text_llm=None, vision_llm=None):
        self.pipeline = pipeline  # only its embedding model is used
        folder = Path(pipeline.index_dir) / "naive"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{source_id}_{mode}"
        if mode != "naive":  # the parsed text depends on the book's profile
            key = load_profile(pdf_path, pipeline.config).key()
            name += f"_b{key}" if key else ""
        stem = folder / name
        if stem.with_suffix(".npy").exists():
            self.docs = [Document(page_content=d["text"], metadata=d["metadata"]) for d in
                         json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))]
            self.vectors = np.load(stem.with_suffix(".npy"))
            return
        name = Path(pdf_path).name
        if mode == "naive":
            pages = pypdf_pages(pdf_path)
        else:
            doc, _ = pipeline.parse_and_enrich(pdf_path, text_llm, vision_llm,
                                               source_id=source_id)
            pages = parsed_pages(doc)
        self.docs = split_pages(pages, name)
        logger.info("Embedding %d naive chunks (%s)", len(self.docs), mode)
        self.vectors = pipeline._embed([d.page_content for d in self.docs])
        stem.with_suffix(".json").write_text(json.dumps(
            [{"text": d.page_content, "metadata": d.metadata} for d in self.docs],
            ensure_ascii=False), encoding="utf-8")
        np.save(stem.with_suffix(".npy"), self.vectors)

    def ranked(self, question: str, k: int) -> List[Document]:
        q = self.pipeline._embed([question], is_query=True)[0]
        order = np.argsort(-(self.vectors @ q))[:k]
        return [Document(page_content=self.docs[i].page_content,
                         metadata=dict(self.docs[i].metadata)) for i in order]

    def retrieve(self, question: str, source_ids: Optional[Sequence[str]] = None
                 ) -> List[Document]:
        return self.ranked(question, TOP_K)
