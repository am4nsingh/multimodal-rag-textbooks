"""
Hybrid retriever: BM25 sparse + dense vector search over a persistent,
per-document index with parent-child chunking and cross-encoder reranking.

Index layout (under ``paths.index_dir``):
  docstore/<key>.json        parent text chunks, original tables (HTML) and images (base64)
  bm25/<source_id>.json      BM25 corpus (child chunks + table/figure descriptions)
  refs/<source_id>.json      "eq:2.8" / "fig:1.7" / "table:1.1" -> document, for look-ups
  quality/<source_id>.json   how many equations/tables passed the automatic check
  manifests/<source_id>.json written last; its presence + matching fingerprint
                             means the document's index is complete and reusable
  parse/<source_id>_<settings>/pages_XXXX-YYYY.json
                             parse results per group of pages; an interrupted build
                             resumes at the first group without a file
The dense vectors live in a Chroma collection (``paths.chroma_dir``) tagged
with ``source_id``, so documents can be added/rebuilt independently.
"""

import hashlib
import json
import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from src.retriever.chunking import EXAMPLE_TITLE, build_chunks, is_letter_banner
from src.retriever.enrichment import Enricher, EnrichmentStats, model_name
from src.retriever.book_profile import BookProfile, load_profile
from src.retriever.parsing import (
    DEFAULT_MIN_IMAGE_SIDE,
    PARSE_VERSION,
    ChunkProgress,
    ParsedDocument,
    find_refs,
    label_ref,
    page_span_metadata,
    pages_from_metadata,
    partition,
    partition_in_chunks,
    pdf_page_count,
    read_outline,
)

logger = logging.getLogger(__name__)

INDEX_VERSION = 7  # bump when parsing/indexing changes so stale indexes are rebuilt
DENSE_OVERFETCH = 4  # children fetched per wanted parent in the meaning search
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_\-]+$")


# --------------------------------------------------------------------------
# Small persistence helpers
# --------------------------------------------------------------------------

class CacheManager:
    """Disk-backed key-value cache for LLM summaries, with batched writes via flush()."""

    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "summary_cache.json"
        self._dirty = False
        self._lock = threading.Lock()
        self.cache = self._load_cache()

    def _load_cache(self) -> dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("Summary cache unreadable, starting empty: %s", e)
        return {}

    @staticmethod
    def content_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def get(self, content: str, prefix: str = "") -> Optional[str]:
        return self.cache.get(f"{prefix}_{self.content_hash(content)}")

    AUTOSAVE_EVERY = 5  # write to disk every N new summaries so interrupted builds resume

    def set(self, content: str, summary: str, prefix: str = ""):
        with self._lock:
            self.cache[f"{prefix}_{self.content_hash(content)}"] = summary
            self._dirty = True
            self._pending = getattr(self, "_pending", 0) + 1
            autosave = self._pending >= self.AUTOSAVE_EVERY
        if autosave:
            self.flush()

    def flush(self):
        """Write accumulated changes to disk (atomic replace)."""
        with self._lock:
            if not self._dirty:
                return
            tmp = self.cache_file.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
            tmp.replace(self.cache_file)
            self._dirty = False
            self._pending = 0


class JSONDocStore:
    """Persistent document store: one JSON file per key (no pickle, safe to load)."""

    def __init__(self, path: str):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if not _SAFE_KEY.match(key):
            key = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{key}.json"

    def mset(self, pairs: Iterable[Tuple[str, Document]]):
        for key, doc in pairs:
            with open(self._path(key), "w", encoding="utf-8") as f:
                json.dump(
                    {"page_content": doc.page_content, "metadata": doc.metadata},
                    f, ensure_ascii=False,
                )

    def mget(self, keys: Sequence[str]) -> List[Optional[Document]]:
        out: List[Optional[Document]] = []
        for key in keys:
            p = self._path(key)
            if not p.exists():
                out.append(None)
                continue
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            out.append(Document(page_content=data["page_content"], metadata=data["metadata"]))
        return out

    def mdelete(self, keys: Iterable[str]):
        for key in keys:
            self._path(key).unlink(missing_ok=True)

    def yield_keys(self, prefix: Optional[str] = None):
        for p in self.root.glob("*.json"):
            if prefix is None or p.stem.startswith(prefix):
                yield p.stem


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


# --------------------------------------------------------------------------
# Ranking components
# --------------------------------------------------------------------------

_ABBREVIATIONS = {"fig": "figure", "figs": "figure", "figures": "figure", "eq": "equation",
                  "eqs": "equation", "eqn": "equation", "equations": "equation",
                  "tables": "table"}


def tokenize(text: str) -> List[str]:
    """Lower-case words for BM25. Numbers such as 2.8 or 1.7b stay in one piece."""
    tokens = re.findall(r"\d+(?:\.\d+)+[a-z]?|\w+", text.lower())
    return [_ABBREVIATIONS.get(t, t) for t in tokens]


def weighted_rrf(rankings: Sequence[Tuple[Sequence[str], float]], k: int = 60) -> List[str]:
    """Weighted Reciprocal Rank Fusion over several ranked id lists."""
    scores: Dict[str, float] = {}
    for ranking, weight in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank + 1)
    return sorted(scores, key=lambda key: scores[key], reverse=True)


def rerank_text(doc: Document, question: str = "", max_chars: int = 2000) -> str:
    """Text the cross-encoder scores: summaries for tables/images, content otherwise.

    A table also shows the rows that match the question, written out with their column
    names. Without them the reranker cannot see that a table holds the asked value.
    """
    md = doc.metadata or {}
    dt = md.get("data_type", "text")
    if dt == "table" and (rows := matching_rows(question, doc.page_content)):
        return "\n".join(p for p in (md.get("caption") or (md.get("context") or "")[:200],
                                     *rows, md.get("summary") or "") if p)[:max_chars]
    if dt in ("image", "table"):
        parts = [md.get("summary") or "", md.get("caption") or ""]
        if dt == "image" and not any(parts):
            parts.append(md.get("ocr_text") or "")
        if dt == "table" and not any(parts):
            parts.append(md.get("table_text") or doc.page_content)
        elif dt == "table":
            parts.append((md.get("table_text") or "")[:700])
        return " ".join(p for p in parts if p)[:max_chars]
    section = (md.get("section") or "").split(" > ")[-1]
    head = md.get("title") or section
    body = doc.page_content
    return (body if not head or body.startswith(head[:40]) else f"{head}\n{body}")[:max_chars]


_STOP = set("a an and are as at be by does do for from give given how in is it of on or the to "
            "what which with value table listed".split())


def matching_rows(question: str, table: str, limit: int = 3) -> List[str]:
    """Rows of a Markdown table that match the question, as "column: value; ..." lines.

    Rare matches count more: in "viscosity of water at 20 °C" the word "water" may occur in
    one row and "20" in five. A number must equal a whole cell ("20" is not "120").
    """
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")]
            for ln in table.splitlines() if ln.strip().startswith("|")]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?|", c) for c in r)]
    if len(rows) < 3:
        return []
    header, body = rows[0], rows[1:]
    # Single letters are dropped: "°C" would match every "^c" footnote mark.
    asked = {t for t in tokenize(question) if t not in _STOP and (len(t) > 1 or t.isdigit())}

    def squeeze(s: str) -> str:
        return re.sub(r"[{}\s]", "", s).replace("−", "-")

    powers = {squeeze(c) for r in body for c in r if re.search(r"\d\^", squeeze(c))}
    powers = {p for p in powers if re.search(re.escape(p) + r"(?!\d)", squeeze(question))}
    asked |= powers

    def words(row: List[str]) -> set:
        found = {squeeze(c) for c in row} & powers
        for c in row:
            number = c.replace(",", "")
            found.update({number, number.rstrip("0").rstrip(".") if "." in number else number}
                         if re.fullmatch(r"[-−]?\d+(\.\d+)?", number) else
                         {t for t in tokenize(c) if not t[0].isdigit()})
        return found & asked

    hits = [words(r) for r in body]
    count = {t: sum(t in h for h in hits) for h in hits for t in h}
    scored = [(sum(1 / count[t] for t in h), -i) for i, h in enumerate(hits)]
    best = max(scored)[0]
    if not best:
        return []
    chosen = sorted(-i for s, i in sorted(scored, reverse=True)[:limit] if s > 0.5 * best)
    if len(chosen) == limit and best < 1 / limit:
        return []  # the match says nothing (a word that is in nearly every row)
    return ["; ".join(f"{h}: {c}" if h else c for h, c in zip(header, body[i]) if c)
            for i in chosen]


class CrossEncoderReranker:
    """Cross-encoder reranking. Images compete on their summaries like any other doc."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 5,
        max_images: int = 2,
        min_score: float = 0.0,
        max_length: int = 512,
        device: Optional[str] = None,
    ):
        import torch
        from sentence_transformers import CrossEncoder

        # Force 0-1 scores: some rerankers (ms-marco MiniLM) emit raw logits, others
        # (bge-reranker) apply a sigmoid. A uniform scale keeps min_score meaningful.
        self.model = CrossEncoder(model_name, max_length=max_length, device=device,
                                  activation_fn=torch.nn.Sigmoid())
        if self.model.device.type == "cuda":
            self.model.model.half()
        self.top_k = top_k
        self.table_rows = True
        self.max_images = max_images
        self.min_score = min_score

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        """Relevance (0 to 1) of each text to the query."""
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]

    def rerank(self, query: str, docs: List[Document]) -> List[Document]:
        if not docs:
            return []
        texts = [rerank_text(d, query if self.table_rows else "") for d in docs]
        scorable = [i for i, t in enumerate(texts) if t.strip()]
        if not scorable:
            logger.warning("No rerankable text in %d candidates", len(docs))
            return []
        scores = self.model.predict([(query, texts[i]) for i in scorable])
        ranked = sorted(zip(scorable, scores), key=lambda x: float(x[1]), reverse=True)

        out: List[Document] = []
        n_images = 0
        for i, score in ranked:
            # The best candidate is always kept, so an oddly worded question still
            # reaches the generator (which can decline) instead of being emptied here.
            if out and self.min_score > 0 and float(score) < self.min_score:
                break
            doc = docs[i]
            if doc.metadata.get("data_type") == "image":
                if n_images >= self.max_images:
                    continue
                n_images += 1
            doc.metadata["rerank_score"] = float(score)
            out.append(doc)
            if len(out) >= self.top_k:
                break
        return out


class MultiQueryGenerator:
    """LLM query expansion. ``num_queries=0`` disables it (original query only)."""

    def __init__(self, llm, num_queries: int = 2):
        self.llm = llm
        self.num_queries = num_queries

    def generate_queries(self, question: str) -> List[str]:
        queries = [question]
        if self.num_queries <= 0 or self.llm is None:
            return queries
        prompt = (
            f"Write {self.num_queries} alternative phrasings of the question below for "
            "searching a technical document. Use different terminology where possible. "
            "One per line, no numbering, no commentary.\n\n"
            f"Question: {question}"
        )
        try:
            response = str(self.llm.invoke(prompt))
            for line in response.splitlines():
                q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
                if q and q.lower() != question.lower() and q not in queries:
                    queries.append(q)
                if len(queries) > self.num_queries:
                    break
        except Exception as e:
            logger.warning("Multi-query generation failed, using original query only: %s", e)
        return queries


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

class HybridRetrieverPipeline:
    """Builds, persists, reloads and queries the hybrid retrieval index."""

    def __init__(self, config: dict):
        import chromadb

        self.config = config
        paths = config["paths"]
        self.index_dir = Path(paths.get("index_dir", "./data/index"))
        self.cache = CacheManager(paths["cache_dir"])
        self.docstore = JSONDocStore(str(self.index_dir / "docstore"))
        self.manifest_dir = self.index_dir / "manifests"
        self.bm25_dir = self.index_dir / "bm25"
        self.refs_dir = self.index_dir / "refs"
        self.quality_dir = self.index_dir / "quality"
        self.parse_dir = self.index_dir / "parse"
        for d in (self.manifest_dir, self.bm25_dir, self.refs_dir, self.quality_dir):
            d.mkdir(parents=True, exist_ok=True)

        emb_name = config["models"]["embedding"]
        self.query_prefix = config["models"].get("embedding_query_prefix", "") or ""
        # Loaded on first use: while a long PDF is enriched they would only hold ~2 GB of
        # GPU memory that the Ollama vision model needs.
        self._embedder = None
        self._reranker: Optional[CrossEncoderReranker] = None

        self.client = chromadb.PersistentClient(path=paths["chroma_dir"])
        self.collection = self.client.get_or_create_collection(
            name=f"rag_v{INDEX_VERSION}_{_slug(emb_name)}"[:60],
            metadata={"hnsw:space": "cosine"},
        )

        self.active_sources: List[str] = []
        self.source_names: Dict[str, str] = {}
        self._bm25_cache: Dict[Tuple, Tuple[object, List[str]]] = {}
        self._refs_cache: Dict[str, Dict[str, List[str]]] = {}
        self.multi_query_gen: Optional[MultiQueryGenerator] = None
        self.stats: Dict = {}

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.config["models"]["embedding"])
            if self._embedder.device.type == "cuda":
                self._embedder.half()
        return self._embedder

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            rcfg = self.config["retrieval"]
            self._reranker = CrossEncoderReranker(
                model_name=self.config["models"]["reranker"],
                top_k=rcfg["rerank_top_k"],
                max_images=rcfg.get("max_images", 2),
                min_score=rcfg.get("min_rerank_score", 0.0),
                max_length=rcfg.get("rerank_max_length", 512),
            )
            self._reranker.table_rows = bool(rcfg.get("table_rows", True))
        return self._reranker

    # ---------------- index lifecycle ----------------

    def _fingerprint(self, text_llm, vision_llm, profile: BookProfile = BookProfile()) -> Dict:
        return {
            "book": asdict(profile),
            "version": INDEX_VERSION,
            "parser": PARSE_VERSION,
            "embedding": self.config["models"]["embedding"],
            "chunking": self.config["chunking"],
            "min_image_side": self._parse_settings()["min_image_side"],
            "text_llm": model_name(text_llm) if text_llm is not None else None,
            "vision_llm": model_name(vision_llm) if vision_llm is not None else None,
        }

    def _parse_settings(self) -> Dict:
        pcfg = self.config.get("pdf_parsing", {}) or {}
        return {
            "min_image_side": int(pcfg.get("min_image_side", DEFAULT_MIN_IMAGE_SIDE)),
            "pages_per_chunk": int(pcfg.get("pages_per_chunk", 40)),
        }

    def _parse_work_dir(self, source_id: str, profile: BookProfile = BookProfile()) -> Path:
        """Per-PDF, per-settings folder for parse results (other settings never mix in)."""
        s = self._parse_settings()
        book = f"_b{profile.key()}" if profile.key() else ""  # defaults keep the old name
        return self.parse_dir / (
            f"{source_id}_v{PARSE_VERSION}_min{s['min_image_side']}_p{s['pages_per_chunk']}"
            f"{book}"
        )

    def _manifest_path(self, source_id: str) -> Path:
        return self.manifest_dir / f"{source_id}.json"

    def _read_manifest(self, source_id: str) -> Optional[Dict]:
        p = self._manifest_path(source_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Corrupt manifest for %s, rebuilding: %s", source_id, e)
            return None

    def _clear_caches(self):
        self._bm25_cache.clear()
        self._refs_cache.clear()

    def _activate(self, source_id: str, name: str):
        if source_id not in self.active_sources:
            self.active_sources.append(source_id)
        self.source_names[source_id] = name
        self._clear_caches()

    def set_llm(self, text_llm):
        """Attach the LLM used for multi-query expansion."""
        self.multi_query_gen = MultiQueryGenerator(
            text_llm, self.config["retrieval"].get("num_multi_queries", 0)
        )

    def delete_source(self, source_id: str, purge_parse_cache: bool = False):
        """Remove one document's entries (vectors, docstore, BM25, references, manifest).

        Saved parse results are kept unless ``purge_parse_cache`` is set, so a rebuild
        (e.g. to retry failed model calls) does not re-parse the PDF.
        """
        if purge_parse_cache:
            for d in self.parse_dir.glob(f"{source_id}_*"):
                shutil.rmtree(d, ignore_errors=True)
        self._manifest_path(source_id).unlink(missing_ok=True)
        self.collection.delete(where={"source_id": source_id})
        self.docstore.mdelete(list(self.docstore.yield_keys(prefix=f"{source_id}-")))
        for folder in (self.bm25_dir, self.refs_dir, self.quality_dir):
            (folder / f"{source_id}.json").unlink(missing_ok=True)
        if source_id in self.active_sources:
            self.active_sources.remove(source_id)
        self._clear_caches()

    def build_index(self, pdf_path: str, text_llm, vision_llm, force: bool = False,
                    progress: Optional[Callable[[Dict], None]] = None) -> Dict:
        """Index a PDF, or reload its existing index if nothing relevant changed.

        The PDF is parsed and enriched ``pdf_parsing.pages_per_chunk`` pages at a time;
        each part's parse is saved to disk and each model answer is cached, so an
        interrupted build resumes where it stopped. ``progress`` receives a dict per part
        (see ``parse_and_enrich``).
        """
        source_id = file_sha256(pdf_path)[:16]
        name = Path(pdf_path).name
        if text_llm is not None:
            self.set_llm(text_llm)
        profile = load_profile(pdf_path, self.config)
        fingerprint = self._fingerprint(text_llm, vision_llm, profile)

        manifest = self._read_manifest(source_id)
        complete = bool(manifest) and not manifest["stats"].get("failures")
        if manifest and manifest.get("fingerprint") == fingerprint and not force:
            if complete or text_llm is None or vision_llm is None:
                logger.info("Reusing existing index for %s (%s)", name, source_id)
                self._activate(source_id, name)
                self.stats = {**manifest["stats"], "source_id": source_id, "cached": True}
                return self.stats
            # Some model calls failed last time (e.g. the server was down): rebuild.
            # Answers that succeeded come from the cache, so only failures are redone.
            logger.info("Index for %s has failed model calls; rebuilding to retry", name)

        if text_llm is None or vision_llm is None:
            raise ValueError("text_llm and vision_llm are required to build a new index")
        self._check_llms(text_llm, vision_llm)

        doc, enrichment = self.parse_and_enrich(pdf_path, text_llm, vision_llm,
                                                progress=progress, source_id=source_id,
                                                profile=profile)
        # Clear any stale/partial entries for THIS document only.
        self.delete_source(source_id)
        stats = self._write_index(source_id, name, doc, enrichment, profile)

        (self.quality_dir / f"{source_id}.json").write_text(
            json.dumps({k: v for k, v in vars(enrichment).items()}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        self._manifest_path(source_id).write_text(
            json.dumps({"source": name, "fingerprint": fingerprint, "stats": stats}, indent=2),
            encoding="utf-8",
        )
        self._activate(source_id, name)
        self.stats = {**stats, "source_id": source_id, "cached": False}
        return self.stats

    index_pdf = build_index

    def parse_and_enrich(
        self,
        pdf_path: str,
        text_llm,
        vision_llm,
        page_limit: Optional[int] = None,
        progress: Optional[Callable[[Dict], None]] = None,
        source_id: Optional[str] = None,
        profile: Optional[BookProfile] = None,
    ) -> Tuple[ParsedDocument, EnrichmentStats]:
        """Parse the PDF part by part and run the vision model over each part.

        Resumable: parts are saved under ``index_dir/parse`` and model answers go to the
        cache as they are made. With ``page_limit`` only the first parts are processed
        (used to estimate timings). After each part ``progress`` gets a dict with
        ``chunk``, ``num_chunks``, ``first_page``, ``last_page``, ``total_pages``,
        ``target_pages``, ``resumed``, ``parse_seconds``, ``summarize_seconds``,
        ``images``, ``tables``, ``equations``, ``equations_verified``,
        ``small_images_skipped`` and ``failures``.
        """
        source_id = source_id or file_sha256(pdf_path)[:16]
        profile = profile or load_profile(pdf_path, self.config)
        settings = self._parse_settings()
        enricher = Enricher(self.cache, text_llm, vision_llm,
                            workers=self.config["retrieval"].get("max_summarization_workers", 2),
                            profile=profile)
        total = EnrichmentStats()

        def on_chunk(cp: ChunkProgress):
            t0 = time.perf_counter()
            stats = enricher.run(cp.parsed)
            total.add(stats)
            info = {
                "chunk": cp.chunk_index + 1, "num_chunks": cp.num_chunks,
                "first_page": cp.first_page, "last_page": cp.last_page,
                "total_pages": cp.total_pages, "target_pages": cp.target_pages,
                "resumed": cp.resumed, "parse_seconds": cp.parse_seconds,
                "summarize_seconds": time.perf_counter() - t0,
                "images": stats.images, "tables": stats.tables, "equations": stats.equations,
                "equations_verified": stats.equations_verified,
                "small_images_skipped": cp.parsed.small_images_skipped,
                "failures": stats.failures,
            }
            logger.info(
                "Part %d/%d (pages %d-%d): %d equations (%d verified), %d tables, %d figures, "
                "parse %.0fs%s, vision %.0fs, %d failed", info["chunk"], info["num_chunks"],
                cp.first_page, cp.last_page, stats.equations, stats.equations_verified,
                stats.tables, stats.images, cp.parse_seconds,
                " (resumed)" if cp.resumed else "", info["summarize_seconds"], stats.failures,
            )
            if progress is not None:
                progress(info)

        doc = partition_in_chunks(
            pdf_path,
            str(self._parse_work_dir(source_id, profile)),
            pages_per_chunk=settings["pages_per_chunk"],
            min_image_side=settings["min_image_side"],
            page_limit=page_limit,
            on_chunk=on_chunk,
            total_pages=pdf_page_count(pdf_path),
            partition_fn=partial(partition, drawn_math=profile.drawn_math),
            outline=read_outline(pdf_path),
            profile=profile,
        )
        return doc, total

    # ---------------- writing ----------------

    def _embed(self, texts: List[str], is_query: bool = False):
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        return self.embedder.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False,
            convert_to_numpy=True,
        )

    def _write_index(self, source_id, name, doc: ParsedDocument,
                     enrichment: EnrichmentStats, profile: BookProfile = BookProfile()) -> Dict:
        cfg = self.config["chunking"]
        chunks = build_chunks(doc.blocks, cfg["parent_chunk_size"], cfg["child_chunk_size"],
                              cfg["child_chunk_overlap"], profile)

        def new_key() -> str:
            return f"{source_id}-{uuid.uuid4().hex}"

        base = {"source_id": source_id, "source": name}
        store_items: List[Tuple[str, Document]] = []
        # (text that gets embedded/BM25-indexed, metadata incl. doc_id -> docstore key)
        index_items: List[Tuple[str, Dict]] = []
        refs: Dict[str, List[str]] = {}

        def add_ref(ref: Optional[str], key: str):
            if ref:
                refs.setdefault(ref, []).append(key)

        for c in chunks:
            key = new_key()
            pmeta = page_span_metadata(c.pages)
            store_items.append((key, Document(
                page_content=c.content,
                metadata={**base, "data_type": "text", "chunk_type": "parent",
                          "section": c.section, "role": c.role, "title": c.title,
                          "example": c.example, **pmeta},
            )))
            for ref in (*c.refs, _section_ref(c.section)):
                add_ref(ref, key)
            for text, pages in c.children:
                # Every piece carries its place in the book, so it makes sense on its own.
                title = "" if text.startswith(c.title) else c.title
                index_items.append((
                    _join(c.section, title, text),
                    {**base, "doc_id": key, "data_type": "text", "role": c.role,
                     **page_span_metadata(pages)},
                ))

        n_tables = 0
        for tbl in doc.tables:
            if tbl.role == "skip" or not (tbl.html or tbl.text) or is_letter_banner(tbl.html):
                continue
            n_tables += 1
            key = new_key()
            pmeta = page_span_metadata([tbl.page])
            store_items.append((key, Document(
                page_content=tbl.html or tbl.text,
                metadata={**base, "data_type": "table", "summary": tbl.summary,
                          "caption": tbl.caption, "table_text": tbl.text[:3000],
                          "context": "" if tbl.caption else tbl.context[:300],
                          "section": tbl.section, "role": tbl.role, **pmeta},
            )))
            add_ref(label_ref(tbl.caption), key)
            index_items.append((
                _join(tbl.section, tbl.caption or tbl.context[:300], tbl.summary, tbl.text[:700]),
                {**base, "doc_id": key, "data_type": "table_sum", "role": tbl.role, **pmeta}))

        n_images, images_unindexed = 0, 0
        for img in doc.images:
            if img.role == "skip":
                continue
            # Homework figures are not described by the model: caption + nearby text.
            described = img.summary or (img.context if img.role else "")
            text = _join(img.caption, described, img.ocr_text[:300])
            if not text:
                images_unindexed += 1
                continue
            n_images += 1
            key = new_key()
            pmeta = page_span_metadata([img.page])
            store_items.append((key, Document(
                page_content=img.b64,
                metadata={**base, "data_type": "image", "summary": described,
                          "caption": img.caption, "ocr_text": img.ocr_text,
                          "section": img.section, "role": img.role, **pmeta},
            )))
            add_ref(label_ref(img.caption), key)
            index_items.append((
                _join(img.section, text),
                {**base, "doc_id": key, "data_type": "image_sum", "role": img.role, **pmeta}))

        self.docstore.mset(store_items)

        # Dense vectors
        max_batch = max(1, min(4000, self.client.get_max_batch_size()))
        for i in range(0, len(index_items), max_batch):
            batch = index_items[i:i + max_batch]
            texts = [t for t, _ in batch]
            self.collection.add(
                ids=[uuid.uuid4().hex for _ in batch],
                embeddings=self._embed(texts).tolist(),
                documents=texts,
                metadatas=[m for _, m in batch],
            )

        # BM25 corpus and the exact-reference table
        (self.bm25_dir / f"{source_id}.json").write_text(
            json.dumps([{"text": t, "doc_id": m["doc_id"], "role": m.get("role", "")}
                        for t, m in index_items]), encoding="utf-8")
        (self.refs_dir / f"{source_id}.json").write_text(json.dumps(refs), encoding="utf-8")

        if images_unindexed:
            # Almost always homework figures: they are not described (see Enricher.run), so
            # one with no caption and no text beside it has nothing to index.
            logger.warning("%d figure(s) had no description, caption or nearby text and were "
                           "not indexed (usually homework figures)", images_unindexed)
        return {
            "text_chunks": len(chunks),
            "child_chunks": sum(len(c.children) for c in chunks),
            "equations": enrichment.equations,
            "equations_verified": enrichment.equations_verified,
            "equations_unchecked": enrichment.equations_unchecked,
            "texts_transcribed": enrichment.texts_transcribed,
            "texts_rejected": enrichment.texts_rejected,
            "tables": n_tables,
            "tables_verified": enrichment.tables_verified,
            "images": n_images,
            "references": len(refs),
            "failures": enrichment.failures,
            "images_unindexed": images_unindexed,
            "small_images_skipped": doc.small_images_skipped,
        }

    @staticmethod
    def _check_llms(*llms):
        """Fail fast (before minutes of parsing) if the LLM server is unreachable."""
        seen = set()
        for llm in llms:
            name = model_name(llm)
            if name in seen:
                continue
            seen.add(name)
            try:
                llm.invoke("Reply with the single word OK.")
            except Exception as e:
                url = getattr(llm, "base_url", "") or ""
                raise RuntimeError(
                    f"Model '{name}' is not reachable{f' at {url}' if url else ''}: {e}. "
                    "Is Ollama running and the model pulled?"
                ) from e

    # ---------------- retrieval ----------------

    def _resolve_sources(self, source_ids: Optional[Sequence[str]]) -> List[str]:
        sources = list(source_ids or self.active_sources)
        if not sources:
            raise RuntimeError("No document indexed. Call build_index() first.")
        return sources

    def _where(self, sources: List[str], with_problems: bool) -> Dict:
        source = {"source_id": sources[0]} if len(sources) == 1 \
            else {"source_id": {"$in": sources}}
        return source if with_problems else {"$and": [source, {"role": {"$ne": "problem"}}]}

    def _dense_rankings(self, queries: List[str], sources: List[str], k: int,
                        with_problems: bool) -> List[List[str]]:
        # Several children often belong to one parent, so ``k`` children would give only about
        # half as many passages. Fetch more and keep the first ``k`` different parents, so this
        # list is as long as the word search's.
        res = self.collection.query(
            query_embeddings=self._embed(queries, is_query=True).tolist(),
            n_results=k * DENSE_OVERFETCH,
            where=self._where(sources, with_problems),
            include=["metadatas"],
        )
        return [list(dict.fromkeys(m["doc_id"] for m in metas))[:k]
                for metas in res["metadatas"]]

    def _bm25(self, sources: List[str], with_problems: bool):
        key = (*sorted(sources), with_problems)
        if key not in self._bm25_cache:
            from rank_bm25 import BM25Okapi

            corpus: List[Dict] = []
            for s in sorted(sources):
                p = self.bm25_dir / f"{s}.json"
                if p.exists():
                    corpus.extend(json.loads(p.read_text(encoding="utf-8")))
            if not with_problems:
                corpus = [c for c in corpus if c.get("role") != "problem"]
            if not corpus:
                self._bm25_cache[key] = (None, [])
            else:
                bm25 = BM25Okapi([tokenize(c["text"]) for c in corpus])
                self._bm25_cache[key] = (bm25, [c["doc_id"] for c in corpus])
        return self._bm25_cache[key]

    def _sparse_rankings(self, queries: List[str], sources: List[str], k: int,
                         with_problems: bool) -> List[List[str]]:
        bm25, doc_ids = self._bm25(sources, with_problems)
        if bm25 is None:
            return []
        rankings = []
        for q in queries:
            scores = bm25.get_scores(tokenize(q))
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            ranking: List[str] = []
            for i in order:
                if scores[i] <= 0 or len(ranking) >= k:
                    break
                if doc_ids[i] not in ranking:
                    ranking.append(doc_ids[i])
            rankings.append(ranking)
        return rankings

    def _lookup(self, question: str, sources: List[str]) -> List[str]:
        """Documents named in the question: "Eq. 2.8", "Fig. 1.7", "Example 3.2" ..."""
        keys: List[str] = []
        for ref in find_refs(question)[:3]:
            for s in sources:
                # The first place a number appears is where it is introduced.
                keys.extend(k for k in self._refs(s).get(ref, [])[:1] if k not in keys)
        return keys

    def retrieve(self, question: str, source_ids: Optional[Sequence[str]] = None) -> List[Document]:
        """Exact look-ups, then hybrid search -> RRF fusion -> parents -> rerank -> trim."""
        sources = self._resolve_sources(source_ids)
        rcfg = self.config["retrieval"]
        k = rcfg["top_k"]
        with_problems = bool(re.search(r"\b(problems?|exercises?|homework)\b", question,
                                       re.IGNORECASE))
        queries = self.multi_query_gen.generate_queries(question) if self.multi_query_gen \
            else [question]

        # use_bm25 / use_reranker exist to measure what each step adds (the evaluation
        # ladder); normal use keeps both on.
        rankings: List[Tuple[List[str], float]] = []
        for r in self._dense_rankings(queries, sources, k, with_problems):
            rankings.append((r, rcfg.get("vector_weight", 0.7)))
        if rcfg.get("use_bm25", True):
            for r in self._sparse_rankings(queries, sources, k, with_problems):
                rankings.append((r, rcfg.get("bm25_weight", 0.3)))
        fused = weighted_rrf(rankings)[: rcfg.get("candidate_k", 20)]

        exact = self._lookup(question, sources) if rcfg.get("exact_references", True) else []
        pinned = [d for d in self.docstore.mget(exact) if d is not None]
        for d in pinned:
            d.metadata.update(rerank_score=1.0, exact_match=True)
        docs = [d for d in self.docstore.mget([f for f in fused if f not in exact])
                if d is not None]
        if not rcfg.get("use_reranker", True):
            out = (pinned + docs)[: max(rcfg["rerank_top_k"], len(pinned))]
            return _within_budget(out, int(rcfg.get("max_context_chars", 12000)))
        ranked = self.reranker.rerank(question, docs)
        if pinned and ranked and ranked[0].metadata["rerank_score"] \
                < max(0.05, rcfg.get("min_rerank_score", 0.0)):
            ranked = []  # the look-up already answered it; do not add the "best of the rest"
        out = (pinned + ranked)[: max(rcfg["rerank_top_k"], len(pinned))]
        if rcfg.get("whole_examples", True):
            out = self._whole_examples(out, sources)
        if rcfg.get("trim_passages", False):
            out = [trim_passage(question, d, self.reranker) for d in out]
        for d in out:
            if d.metadata.get("data_type") == "table" and rcfg.get("table_rows", True):
                d.metadata["matching_rows"] = matching_rows(question, d.page_content)
        return _within_budget(out, int(rcfg.get("max_context_chars", 12000)))

    def _whole_examples(self, docs: List[Document], sources: List[str], top: int = 2,
                        max_chars: int = 8000) -> List[Document]:
        """Put the parts of a worked example back together when it is one of the best hits.

        An example is often longer than one chunk: the question is in the first part and the
        result in the last. With only one of them a small model tries to do the arithmetic
        itself, and gets it wrong.

        An example's figure ("FIGURE E5.24", "FIGURE EA.1") among the best hits brings the
        example's text along: the picture shows the setup, the numbers are in the text.
        """
        out: List[Document] = []
        done: set = set()
        for i, d in enumerate(docs):
            number = _example_of(d)
            is_figure = d.metadata.get("data_type") == "image"
            if number in done and not is_figure:
                continue  # already inside the joined example
            if not number or i >= top or number in done:
                out.append(d)
                continue
            keys = [k for s in sources for k in self._refs(s).get(f"example:{number}", [])]
            parts = [p for p in self.docstore.mget(keys)
                     if p is not None and _example_of(p) == number
                     and p.metadata.get("data_type") == "text"]
            too_long = sum(len(p.page_content) for p in parts) > max_chars
            if is_figure:
                out.append(d)
                if not parts or too_long or any(_example_of(x) == number for x in docs[:i]):
                    continue
            elif len(parts) < 2 or too_long:
                out.append(d)
                continue
            done.add(number)
            pages = [n for p in parts for n in pages_from_metadata(p.metadata)]
            # A figure lends its score to the text it brought in; text keeps its own data.
            meta = {**parts[0].metadata, "rerank_score": d.metadata.get("rerank_score", 0.0)} \
                if is_figure else d.metadata
            out.append(Document(page_content="\n\n".join(p.page_content for p in parts),
                                metadata={**meta, **page_span_metadata(pages)}))
        return out

    def _refs(self, source: str) -> Dict[str, List[str]]:
        if source not in self._refs_cache:
            p = self.refs_dir / f"{source}.json"
            self._refs_cache[source] = json.loads(p.read_text(encoding="utf-8")) \
                if p.exists() else {}
        return self._refs_cache[source]


_EXAMPLE_FIGURE = re.compile(r"^\W*FIGURE\s+E((?:[A-Z]|\d{1,2})\.\d{1,3})", re.IGNORECASE)


def _example_of(doc: Document) -> Optional[str]:
    """Number of the worked example a source belongs to (``"5.24"``, ``"a.1"``), or None."""
    if doc.metadata.get("example"):
        return doc.metadata["example"]
    if m := EXAMPLE_TITLE.match(doc.metadata.get("title") or ""):
        return m.group(1).lower()
    if doc.metadata.get("data_type") == "image":
        if m := _EXAMPLE_FIGURE.match(doc.metadata.get("caption") or ""):
            return m.group(1).lower()
    return None


def _within_budget(docs: List[Document], max_chars: int) -> List[Document]:
    """Keep the best sources that fit: Ollama silently cuts a prompt that is too long."""
    out: List[Document] = []
    used = 0
    for d in docs:
        size = len(d.metadata.get("summary") or "") if d.metadata.get("data_type") == "image" \
            else len(d.page_content)
        if out and used + size > max_chars:
            continue
        out.append(d)
        used += size
    return out


def _join(*parts: str) -> str:
    return "\n".join(p.strip() for p in parts if p and p.strip())


def _section_ref(section: str) -> Optional[str]:
    """``"2 Fluid Statics > 2.3 Pressure ..."`` -> ``"section:2.3"``."""
    last = section.split(" > ")[-1] if section else ""
    m = re.match(r"(\d{1,2}(?:\.\d{1,2})+)\s", last)
    return f"section:{m.group(1)}" if m else None


def trim_passage(question: str, doc: Document, reranker: CrossEncoderReranker,
                 min_chars: int = 700, keep_ratio: float = 0.15) -> Document:
    """Drop paragraphs of a text passage that have nothing to do with the question.

    Each paragraph (with the equations that follow it) is scored by the reranker; those
    far below the best one are removed. Reading order is kept.
    """
    if doc.metadata.get("data_type") != "text" or len(doc.page_content) < min_chars:
        return doc
    groups: List[str] = []
    for part in doc.page_content.split("\n\n"):
        is_short_lead = groups and len(groups[-1]) < 60
        if groups and (part.startswith("$$") or is_short_lead):
            groups[-1] += "\n\n" + part
        else:
            groups.append(part)
    if len(groups) < 2:
        return doc
    scores = reranker.score(question, groups)
    floor = max(scores) * keep_ratio
    kept = [g for g, s in zip(groups, scores) if s >= floor]
    if len(kept) == len(groups):
        return doc
    return Document(page_content="\n\n".join(kept), metadata={**doc.metadata, "trimmed": True})
