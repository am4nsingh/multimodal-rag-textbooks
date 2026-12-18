"""Tests for storage, ranking and the hybrid index lifecycle (parsing: test_parsing.py)."""

import json
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.retriever.parsing import Block, ParsedDocument, ParsedImage, ParsedTable

SMALL_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
SMALL_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------------------------------
# Storage helpers
# --------------------------------------------------------------------------

class TestCacheManager:
    def test_set_get_flush_roundtrip(self, tmp_path):
        from src.retriever.hybrid_retriever import CacheManager

        cm = CacheManager(str(tmp_path))
        cm.set("same content", "summary A", prefix="img")
        cm.set("same content", "summary B", prefix="tbl")
        assert cm.get("same content", prefix="img") == "summary A"
        assert cm.get("missing", prefix="img") is None
        assert cm._dirty
        cm.flush()
        assert not cm._dirty
        assert CacheManager(str(tmp_path)).get("same content", prefix="tbl") == "summary B"

    def test_autosaves_every_n_summaries(self, tmp_path):
        from src.retriever.hybrid_retriever import CacheManager

        cm = CacheManager(str(tmp_path))
        for i in range(CacheManager.AUTOSAVE_EVERY):
            cm.set(f"content {i}", f"summary {i}", prefix="img")
        # No explicit flush(): a crash now would still keep these summaries.
        assert CacheManager(str(tmp_path)).get("content 0", prefix="img") == "summary 0"

    def test_full_content_hash(self, tmp_path):
        from src.retriever.hybrid_retriever import CacheManager

        cm = CacheManager(str(tmp_path))
        cm.set("A" * 500, "a", prefix="img")
        cm.set("A" * 200 + "B" * 300, "b", prefix="img")
        assert cm.get("A" * 500, prefix="img") == "a"


class TestJSONDocStore:
    def test_roundtrip_is_json_not_pickle(self, tmp_path):
        from src.retriever.hybrid_retriever import JSONDocStore

        store = JSONDocStore(str(tmp_path))
        store.mset([("abc-1", Document(page_content="hello", metadata={"page_number": 3}))])
        got = store.mget(["abc-1", "missing"])
        assert got[0].page_content == "hello" and got[0].metadata["page_number"] == 3
        assert got[1] is None
        raw = json.loads((tmp_path / "abc-1.json").read_text(encoding="utf-8"))
        assert raw["page_content"] == "hello"
        assert list(store.yield_keys(prefix="abc-")) == ["abc-1"]
        store.mdelete(["abc-1"])
        assert store.mget(["abc-1"]) == [None]

    def test_unsafe_keys_are_hashed(self, tmp_path):
        from src.retriever.hybrid_retriever import JSONDocStore

        store = JSONDocStore(str(tmp_path))
        store.mset([("../evil", Document(page_content="x"))])
        assert store.mget(["../evil"])[0].page_content == "x"
        assert all(p.parent == tmp_path for p in tmp_path.iterdir())


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

class TestWeightedRRF:
    def test_fuses_and_weights(self):
        from src.retriever.hybrid_retriever import weighted_rrf

        fused = weighted_rrf([(["a", "b", "c"], 0.7), (["c", "b"], 0.3)])
        assert fused[0] == "b" or fused[0] == "a"
        assert set(fused) == {"a", "b", "c"}
        assert weighted_rrf([(["x"], 1.0), (["y"], 0.1)])[0] == "x"


class TestCrossEncoderReranker:
    @pytest.fixture(scope="class")
    def reranker(self):
        from src.retriever.hybrid_retriever import CrossEncoderReranker

        return CrossEncoderReranker(SMALL_RERANKER, top_k=3, max_images=1)

    def test_rerank_orders_by_relevance(self, reranker):
        docs = [
            Document(page_content="The weather is nice", metadata={"data_type": "text"}),
            Document(page_content="Structural analysis of trusses", metadata={"data_type": "text"}),
        ]
        out = reranker.rerank("How do you analyze a truss?", docs)
        assert "truss" in out[0].page_content.lower()
        assert "rerank_score" in out[0].metadata

    def test_images_ranked_by_summary_not_forced_in(self, reranker):
        docs = [
            Document(page_content="Truss analysis uses the method of joints.",
                     metadata={"data_type": "text"}),
            Document(page_content="BASE64A", metadata={"data_type": "image",
                     "summary": "Photo of a pizza on a table"}),
            Document(page_content="BASE64B", metadata={"data_type": "image",
                     "summary": "Diagram of a truss with joint forces"}),
            Document(page_content="BASE64C", metadata={"data_type": "image", "summary": ""}),
        ]
        out = reranker.rerank("How do you analyze a truss?", docs)
        images = [d for d in out if d.metadata["data_type"] == "image"]
        assert len(images) == 1 and images[0].page_content == "BASE64B"  # capped, best one
        assert all(d.page_content != "BASE64C" for d in out)  # nothing to score -> dropped

    def test_min_score_filters_but_keeps_best(self):
        from src.retriever.hybrid_retriever import CrossEncoderReranker

        rr = CrossEncoderReranker(SMALL_RERANKER, top_k=5, min_score=0.99)
        docs = [Document(page_content="pizza recipes", metadata={"data_type": "text"}),
                Document(page_content="Truss analysis uses the method of joints.",
                         metadata={"data_type": "text"})]
        out = rr.rerank("truss analysis", docs)
        # Everything is below 0.99, so only the single best candidate survives.
        assert [d.page_content for d in out] == ["Truss analysis uses the method of joints."]

    def test_empty(self, reranker):
        assert reranker.rerank("q", []) == []


class TestMultiQueryGenerator:
    def test_disabled_and_parsing(self):
        from src.retriever.hybrid_retriever import MultiQueryGenerator

        assert MultiQueryGenerator(MagicMock(), 0).generate_queries("q") == ["q"]
        llm = MagicMock()
        llm.invoke.return_value = "1. first variant\n- second variant\nthird variant"
        assert MultiQueryGenerator(llm, 2).generate_queries("q") == ["q", "first variant",
                                                                     "second variant"]
        llm.invoke.side_effect = RuntimeError("down")
        assert MultiQueryGenerator(llm, 2).generate_queries("q") == ["q"]


# --------------------------------------------------------------------------
# Pipeline: build, persist, reload, retrieve, delete
# --------------------------------------------------------------------------

OUTLINE = [(0, "1 Introduction", 1), (1, "1.6 Viscosity", 2), (1, "Problems", 4)]


def _config(root, **retrieval):
    return {
        "models": {"embedding": SMALL_EMBEDDER, "reranker": SMALL_RERANKER},
        "paths": {"cache_dir": f"{root}/cache", "chroma_dir": f"{root}/chroma",
                  "index_dir": f"{root}/index"},
        "retrieval": {"rerank_top_k": 4, "top_k": 5, "candidate_k": 10, "num_multi_queries": 0,
                      "bm25_weight": 0.3, "vector_weight": 0.7, "max_images": 2,
                      "max_summarization_workers": 2, **retrieval},
        "chunking": {"parent_chunk_size": 300, "child_chunk_size": 100,
                     "child_chunk_overlap": 10},
    }


def _parsed():
    return ParsedDocument(
        blocks=[
            Block("text", "A fluid deforms continuously under shear stress of any magnitude.", 1),
            Block("text", "Steel is a solid; it deforms slightly but does not flow.", 1),
            Block("heading", "1.6 Viscosity", 2),
            Block("text", "Bingham plastics such as toothpaste have a yield stress.", 2),
            Block("text", "Shear stress is related to the velocity gradient by", 2),
            Block("equation", "τ = μ du/dy (1.9)", 2, number="1.9", b64="EQ"),
            Block("heading", "Problems", 4),
            Block("text", "1.12 A Bingham plastic such as toothpaste flows in a tube. "
                          "Find the yield stress.", 4),
        ],
        tables=[ParsedTable(html="| Mercury | 13.55 |\n|---|---|", text="Mercury 13.55", page=3,
                            caption="TABLE 1.5 Specific gravity"),
                ParsedTable(html="| x table |\n|---|", text="x table", page=3)],
        images=[ParsedImage(b64="IMG_OK", page=2, caption="FIGURE 1.7 Shear stress"),
                ParsedImage(b64="IMG_FAIL", page=2, caption="")],
    )


def _llms(healthy=False):
    """Fake models. The unhealthy ones fail on one table and one figure."""
    def make(name):
        llm = MagicMock()
        llm.model, llm.num_ctx = name, 8192
        llm.invoke.return_value = "OK"

        def bind(images=None, options=None):
            bound = MagicMock()

            def answer(prompt):
                if images == ["EQ"]:
                    return r"$$\tau=\mu\frac{du}{dy}\tag{1.9}$$"
                if images:
                    if images == ["IMG_FAIL"] and not healthy:
                        raise RuntimeError("vision down")
                    return "Plot of shear stress versus strain rate for fluids"
                if "x table" in prompt and not healthy:
                    raise RuntimeError("summary failed")
                return "Specific gravity of mercury is listed."
            bound.invoke.side_effect = answer
            return bound
        llm.bind.side_effect = bind
        return llm
    return make("text-model"), make("vision-model")


def _build(pipe, pdf, parsed, healthy=False):
    text_llm, vision_llm = _llms(healthy)
    with patch("src.retriever.hybrid_retriever.pdf_page_count", return_value=4), \
            patch("src.retriever.hybrid_retriever.read_outline", return_value=OUTLINE), \
            patch("src.retriever.enrichment.time.sleep"), \
            patch("src.retriever.hybrid_retriever.partition", return_value=parsed) as part:
        stats = pipe.build_index(pdf, text_llm, vision_llm)
    return stats, part, vision_llm


class TestHybridPipeline:
    @pytest.fixture(scope="class")
    def built(self):
        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        root = tempfile.mkdtemp()
        pdf = f"{root}/doc.pdf"
        with open(pdf, "wb") as f:
            f.write(b"%PDF-fake-content")
        pipe = HybridRetrieverPipeline(_config(root))
        stats, _, _ = _build(pipe, pdf, _parsed())
        return root, pdf, pipe, stats

    def test_stats_report_failures_and_checks(self, built):
        _, _, _, stats = built
        assert stats["cached"] is False
        assert stats["tables"] == 2 and stats["failures"] == 2
        assert stats["images"] == 1 and stats["images_unindexed"] == 1
        assert stats["equations"] == 1 and stats["equations_verified"] == 1

    def test_failure_messages_are_never_indexed(self, built):
        _, _, pipe, _ = built
        docs = pipe.collection.get(include=["documents"])["documents"]
        assert not any("unavailable" in d or "failed" in d for d in docs)
        assert any("x table" in d for d in docs)  # indexed by its own text instead

    def test_retrieve_returns_parent_with_page_and_section(self, built):
        _, _, pipe, _ = built
        top = pipe.retrieve("What is a Bingham plastic like toothpaste?")[0]
        assert "Bingham" in top.page_content and top.metadata["chunk_type"] == "parent"
        assert top.metadata["page_number"] == 2
        assert top.metadata["section"] == "1 Introduction > 1.6 Viscosity"
        assert r"\tau=\mu\frac{du}{dy} \tag{1.9}" in top.page_content  # LaTeX, not OCR text

    def test_homework_only_when_asked_for(self, built):
        _, _, pipe, _ = built
        normal = pipe.retrieve("Bingham plastic toothpaste yield stress")
        assert all(d.metadata.get("role") != "problem" for d in normal)
        asked = pipe.retrieve("homework problem about toothpaste flowing in a tube")
        assert any(d.metadata.get("role") == "problem" for d in asked)

    def test_numbered_items_are_looked_up_exactly(self, built):
        _, _, pipe, _ = built
        first = {q: pipe.retrieve(q)[0] for q in (
            "What does Eq. 1.9 say?", "Explain Fig. 1.7", "What is in Table 1.5?",
            "Solve problem 1.12")}
        assert "du/dy" in first["What does Eq. 1.9 say?"].page_content \
            or "dy" in first["What does Eq. 1.9 say?"].page_content
        assert first["Explain Fig. 1.7"].page_content == "IMG_OK"
        assert first["What is in Table 1.5?"].metadata["data_type"] == "table"
        assert first["Solve problem 1.12"].metadata["role"] == "problem"
        assert all(d.metadata["exact_match"] for d in first.values())

    def test_ladder_switches_skip_word_search_and_reranker(self, built):
        import copy

        _, _, pipe, _ = built
        saved = pipe.config
        pipe.config = copy.deepcopy(saved)
        pipe.config["retrieval"].update(use_bm25=False, use_reranker=False)
        try:
            with patch.object(pipe, "_sparse_rankings") as sparse, \
                    patch.object(type(pipe), "reranker", new_callable=MagicMock) as rr:
                docs = pipe.retrieve("What is a Bingham plastic like toothpaste?")
            sparse.assert_not_called()
            rr.rerank.assert_not_called()
            assert docs and len(docs) <= pipe.config["retrieval"]["rerank_top_k"]
        finally:
            pipe.config = saved

    def test_image_retrieved_by_description(self, built):
        _, _, pipe, _ = built
        docs = pipe.retrieve("plot of shear stress versus strain rate")
        imgs = [d for d in docs if d.metadata["data_type"] == "image"]
        assert imgs and imgs[0].page_content == "IMG_OK"
        assert imgs[0].metadata["summary"].startswith("Plot of shear stress")
        assert all(d.page_content != "IMG_FAIL" for d in docs)

    def test_failed_calls_retried_then_index_reused(self, built):
        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        root, pdf, _, _ = built
        s2, part, vision = _build(HybridRetrieverPipeline(_config(root)), pdf, _parsed(),
                                  healthy=True)
        part.assert_not_called()  # the saved parse is reused
        assert s2["cached"] is False and s2["failures"] == 0
        # Earlier answers came from the cache: only the failed figure was asked again.
        assert [c.kwargs["images"] for c in vision.bind.call_args_list] == [["IMG_FAIL"]]

        pipe3 = HybridRetrieverPipeline(_config(root))
        s3, part, vision = _build(pipe3, pdf, _parsed(), healthy=True)
        part.assert_not_called()
        vision.bind.assert_not_called()
        assert s3["cached"] is True
        assert any(d.metadata["data_type"] == "table"
                   for d in pipe3.retrieve("specific gravity of mercury"))

    def test_unreachable_llm_fails_before_parsing(self, tmp_path):
        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        pdf = tmp_path / "x.pdf"
        pdf.write_bytes(b"%PDF-unreachable")
        down = MagicMock()
        down.model = "m"
        down.invoke.side_effect = ConnectionError("refused")
        with patch("src.retriever.hybrid_retriever.pdf_page_count", return_value=3), \
                patch("src.retriever.hybrid_retriever.partition") as part:
            with pytest.raises(RuntimeError, match="not reachable"):
                HybridRetrieverPipeline(_config(str(tmp_path))).build_index(str(pdf), down, down)
            part.assert_not_called()

    def test_second_document_and_delete(self, built):
        root, _, pipe, stats = built
        pdf2 = f"{root}/other.pdf"
        with open(pdf2, "wb") as f:
            f.write(b"%PDF-other")
        other = ParsedDocument(blocks=[
            Block("text", "Pipe flow transitions to turbulence near Re 2300.", 9)])
        s2, _, _ = _build(pipe, pdf2, other)
        # Scoped retrieval only sees the requested document
        only_first = pipe.retrieve("turbulence transition", source_ids=[stats["source_id"]])
        assert all(d.metadata["source_id"] == stats["source_id"] for d in only_first)
        pipe.delete_source(s2["source_id"])
        assert pipe.collection.get(where={"source_id": s2["source_id"]})["ids"] == []
        assert pipe.retrieve("Bingham plastic")  # first document untouched

    def test_retrieve_without_index_raises(self, tmp_path):
        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        with pytest.raises(RuntimeError):
            HybridRetrieverPipeline(_config(str(tmp_path))).retrieve("q")


class TestSearchLists:
    def test_meaning_search_returns_k_different_passages(self):
        """Children of one parent must not crowd other passages out of the list."""
        from types import SimpleNamespace

        import numpy as np

        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        children = ["p1", "p1", "p1", "p2", "p2", "p3", "p4", "p4", "p5", "p6", "p7"]
        asked = {}

        def query(n_results, **_):
            asked["n"] = n_results
            return {"metadatas": [[{"doc_id": c} for c in children[:n_results]]]}

        fake = SimpleNamespace(collection=SimpleNamespace(query=query),
                               _embed=lambda q, is_query: np.zeros((len(q), 2)),
                               _where=lambda s, w: None)
        out = HybridRetrieverPipeline._dense_rankings(fake, ["q"], ["src"], 4, False)
        assert out == [["p1", "p2", "p3", "p4"]] and asked["n"] > 4


class TestMatchingRows:
    TABLE = ("| Liquid | Temperature (°C) | Viscosity, μ |\n|---|---|---|\n"
             "| Glycerin | 20 | 1.50 E + 0 |\n| Mercury | 20 | 1.57 E - 3 |\n"
             "| Gasoline^c | 15.6 | 3.1 E - 4 |\n| Water | 15.6 | 1.12 E - 3 |")

    def rows(self, question, table=None):
        from src.retriever.hybrid_retriever import matching_rows

        return matching_rows(question, table or self.TABLE)

    def test_rare_word_beats_common_number(self):
        assert self.rows("What is the viscosity of water at 20 °C?") == [
            "Liquid: Water; Temperature (°C): 15.6; Viscosity, μ: 1.12 E - 3"]

    def test_numbers_match_whole_cells_only(self):
        table = "| T | p |\n|---|---|\n| 10 | 1.2 |\n| 100 | 101.3 |\n| 110 | 143 |"
        assert self.rows("Vapor pressure at 100 degrees", table) == ["T: 100; p: 101.3"]

    def test_no_match_gives_nothing(self):
        assert self.rows("Who invented the pump?") == []


class TestContextAssembly:
    def test_budget_keeps_best_sources_that_fit(self):
        from src.retriever.hybrid_retriever import _within_budget

        docs = [Document(page_content="a" * n, metadata={"data_type": "text"})
                for n in (900, 500, 80)]
        assert [len(d.page_content) for d in _within_budget(docs, 1000)] == [900, 80]
        assert len(_within_budget(docs[:1], 10)) == 1  # never empty

    @staticmethod
    def _join(docs, parts):
        """Run ``_whole_examples`` against a tiny in-memory store holding ``parts``."""
        from types import SimpleNamespace

        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        store = {f"k{i}": p for i, p in enumerate(parts)}
        fake = SimpleNamespace(
            _refs=lambda s: {"example:a.1": list(store)},
            docstore=SimpleNamespace(mget=lambda keys: [store.get(k) for k in keys]))
        return HybridRetrieverPipeline._whole_examples(fake, docs, ["src"])

    PARTS = [Document(page_content=t, metadata={"data_type": "text", "page_number": p,
                                                "title": "EXAMPLE A.1 Flow from a Tank"})
             for t, p in (("A viscous oil flows from a tank.", 729),
                          ("| 0.1 | 11 | 0.3855H |", 731))]

    def test_example_parts_are_joined(self):
        out = self._join([self.PARTS[0], Document(page_content="other", metadata={})],
                         self.PARTS)
        assert len(out) == 2 and "0.3855H" in out[0].page_content

    def test_example_figure_brings_the_example_text(self):
        figure = Document(page_content="<b64>", metadata={
            "data_type": "image", "caption": "FIGURE EA.1", "rerank_score": 0.6})
        out = self._join([figure, Document(page_content="other", metadata={}), self.PARTS[1]],
                         self.PARTS)
        assert out[0] is figure
        assert "viscous oil" in out[1].page_content and "0.3855H" in out[1].page_content
        assert out[1].metadata["rerank_score"] == 0.6
        assert [d.page_content for d in out[2:]] == ["other"]  # no part repeated


class TestTokenizeAndTrim:
    def test_numbers_and_abbreviations(self):
        from src.retriever.hybrid_retriever import tokenize

        assert tokenize("See Fig. 2.10 and Eqs. 1.7b") == [
            "see", "figure", "2.10", "and", "equation", "1.7b"]

    def test_trim_drops_unrelated_paragraphs_and_keeps_equations(self):
        from src.retriever.hybrid_retriever import trim_passage

        reranker = MagicMock()
        reranker.score.side_effect = lambda q, texts: [
            0.9 if "viscosity" in t else 0.01 for t in texts]
        text = "\n\n".join(["The viscosity relates stress to strain rate " + "x" * 300,
                            r"$$\tau=\mu du/dy$$", "The history of Rome " + "y" * 400])
        doc = Document(page_content=text, metadata={"data_type": "text"})
        out = trim_passage("what is viscosity", doc, reranker)
        assert r"\tau" in out.page_content and "Rome" not in out.page_content
        short = Document(page_content="short", metadata={"data_type": "text"})
        assert trim_passage("q", short, reranker) is short
