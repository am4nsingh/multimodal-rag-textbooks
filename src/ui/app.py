"""
Streamlit UI for the Multimodal RAG Chatbot.
Supports hybrid (layout parsing + BM25/vector) and ColPali (vision-native) retrieval.
Run with: streamlit run src/ui/app.py
"""

import base64
import json
import logging
import os
import sys
from io import BytesIO
from pathlib import Path

import streamlit as st

# Allow `streamlit run src/ui/app.py` from the project root without installation.
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from src.config import load_config  # noqa: E402
from src.llm import make_llm  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

HYBRID = "Hybrid (layout parsing + BM25 + vector)"
COLPALI = "ColPali (vision-native)"


def _file_key(path: str) -> str:
    st_ = os.stat(path)
    return f"{os.path.abspath(path)}:{st_.st_size}:{int(st_.st_mtime)}"


@st.cache_resource(show_spinner="Loading embedding and reranker models...")
def get_hybrid_pipeline(config_json: str):
    from src.retriever.hybrid_retriever import HybridRetrieverPipeline

    return HybridRetrieverPipeline(json.loads(config_json))


@st.cache_resource(show_spinner="Parsing and indexing the PDF (first time only)...")
def index_hybrid(config_json: str, pdf_path: str, file_key: str):
    config = json.loads(config_json)
    pipeline = get_hybrid_pipeline(config_json)
    return pipeline.build_index(pdf_path, make_llm(config, "text"), make_llm(config, "vision"))


@st.cache_resource(show_spinner="Loading ColPali model...")
def get_colpali(config_json: str):
    from src.retriever.colpali_retriever import ColPaliRetriever

    config = json.loads(config_json)
    return ColPaliRetriever(model_name=config["models"]["colpali"],
                            store_dir=config["paths"].get("colpali_dir", "./data/colpali"))


@st.cache_resource(show_spinner="Embedding PDF pages with ColPali (first time only)...")
def index_colpali(config_json: str, pdf_path: str, file_key: str) -> int:
    cfg = json.loads(config_json).get("colpali", {})
    return get_colpali(config_json).index_pdf(
        pdf_path, dpi=cfg.get("dpi", 100), batch_size=cfg.get("batch_size", 1)
    )


def _build_session(config: dict, config_json: str, pdf_path: str, mode: str, use_crag: bool):
    key = _file_key(pdf_path)
    text_llm = make_llm(config, "text")
    session = {"mode": mode, "use_crag": use_crag, "pdf_path": pdf_path}

    if mode == COLPALI:
        from src.generation.vlm import VLMGenerator

        n = index_colpali(config_json, pdf_path, key)
        vlm = VLMGenerator(
            backend="ollama", model_name=config["models"]["vision_llm"],
            base_url=config.get("ollama_base_url"),
            timeout=config["generation"]["timeout"],
            max_tokens=config["generation"]["max_tokens"],
            num_ctx=config["generation"].get("num_ctx", 8192),
            max_image_side=config.get("colpali", {}).get("max_image_side", 1400),
        )
        session.update(colpali=get_colpali(config_json), vlm=vlm, text_llm=text_llm,
                       status=f"ColPali: {n} pages indexed")
        if use_crag:
            from src.agent.graph import build_colpali_graph
            session["graph"] = build_colpali_graph(session["colpali"], vlm, text_llm, config)
        return session

    from src.generation.qa import MultimodalQAChain

    stats = index_hybrid(config_json, pdf_path, key)
    pipeline = get_hybrid_pipeline(config_json)
    pipeline.set_llm(text_llm)
    chain = MultimodalQAChain(
        pipeline, make_llm(config, "answer"), make_llm(config, "answer_vision"),
        source_ids=[stats["source_id"]],
        answer_style=config.get("generation", {}).get("answer_style") or (),
    )
    session.update(chain=chain, status=(
        f"{'Loaded saved index' if stats.get('cached') else 'Indexed'}: "
        f"{stats['text_chunks']} text chunks, {stats['equations_verified']} equations, "
        f"{stats['tables']} tables, {stats['images']} figures"
    ))
    if use_crag:
        from src.agent.graph import build_hybrid_graph
        session["graph"] = build_hybrid_graph(chain, make_llm(config, "grader"), config)
    return session


def _render_sources(sources, page_images=None):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for src in sources:
            pages = src.get("pages") or []
            page_txt = f"p. {pages[0]}" if len(pages) == 1 else (
                f"pp. {pages[0]}-{pages[-1]}" if pages else "page unknown")
            score = src.get("score")
            score_txt = f" · score {score:.2f}" if isinstance(score, (int, float)) else ""
            section = (src.get("section") or "").split(" > ")[-1]
            section_txt = f" · {section}" if section else ""
            st.markdown(f"**[{src['id']}]** {src.get('type', '')} · {page_txt}"
                        f"{section_txt}{score_txt}")
            if src.get("image_b64"):
                try:
                    st.image(BytesIO(base64.b64decode(src["image_b64"])), width=320)
                except Exception:
                    pass
            elif page_images and pages and pages[0] in page_images:
                st.image(page_images[pages[0]], width=320)
            if src.get("snippet"):
                st.caption(src["snippet"])


def _answer(session: dict, prompt: str, history: list):
    """Render the answer for one turn; returns (answer_text, sources)."""
    placeholder = st.empty()
    if session.get("graph") is not None:
        from src.agent.graph import run_crag

        with st.spinner("Retrieving, grading and answering..."):
            out = run_crag(session["graph"], prompt, session["mode"] == COLPALI, history)
        placeholder.markdown(out["answer"])
        pages = {p["page"]: p["image"] for p in out.get("relevant_pages", [])}
        return out["answer"], out["sources"], pages

    if session["mode"] == COLPALI:
        from src.generation.qa import condense_question

        k = st.session_state["config"].get("colpali", {}).get("top_k", 3)
        with st.spinner("Retrieving pages and answering..."):
            standalone = condense_question(session["text_llm"], prompt, history)
            results = session["colpali"].retrieve(standalone, k=k)
            answer = session["vlm"].generate(
                prompt, [img for _, _, img in results], chat_history=history,
                page_numbers=[p for p, _, _ in results],
            )
        placeholder.markdown(answer)
        sources = [{"id": f"p{p}", "type": "page", "pages": [p], "score": s}
                   for p, s, _ in results]
        return answer, sources, {p: img for p, _, img in results}

    chain = session["chain"]
    with st.spinner("Retrieving..."):
        prep = chain.prepare(prompt, history)
    text = ""
    for chunk in chain.stream_answer(prep):
        text += chunk
        placeholder.markdown(text + "▌")
    placeholder.markdown(text)
    return text, prep.sources, None


def main():
    st.set_page_config(page_title="Multimodal RAG Chatbot", page_icon="📚", layout="wide")
    config = load_config()
    st.session_state["config"] = config
    config_json = json.dumps(config, sort_keys=True)

    st.title("📚 Multimodal RAG Chatbot")
    st.caption("Hybrid or vision-native retrieval · cited answers · optional CRAG self-correction")

    with st.sidebar:
        st.header("Document")
        upload = st.file_uploader("Upload a PDF", type=["pdf"])
        pdf_path = st.text_input("…or a local PDF path", value="sample.pdf")
        mode = st.radio("Retrieval mode", [HYBRID, COLPALI], index=0)
        use_crag = st.checkbox("CRAG self-correction (slower, grades each result)", value=False)

        if st.button("Load document", type="primary"):
            if upload is not None:
                up_dir = Path(config["paths"].get("uploads_dir", "./data/uploads"))
                up_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = str(up_dir / Path(upload.name).name)
                Path(pdf_path).write_bytes(upload.getbuffer())
            if not os.path.isfile(pdf_path):
                st.error(f"PDF not found: {pdf_path}")
            else:
                try:
                    st.session_state["rag"] = _build_session(
                        config, config_json, pdf_path, mode, use_crag
                    )
                    st.session_state.messages = []
                    st.session_state.chat_history = []
                except Exception as e:
                    logging.exception("Loading failed")
                    st.error(f"Loading failed: {e}")

        if "rag" in st.session_state:
            rag = st.session_state["rag"]
            st.success(rag["status"])
            st.caption(f"{Path(rag['pdf_path']).name} · {rag['mode']}"
                       f"{' · CRAG' if rag['use_crag'] else ''}")
            if st.button("Clear chat"):
                st.session_state.messages = []
                st.session_state.chat_history = []

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("chat_history", [])

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            _render_sources(message.get("sources"))

    if prompt := st.chat_input("Ask a question about your document..."):
        if "rag" not in st.session_state:
            st.warning("Load a PDF first using the sidebar.")
            return
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                answer, sources, page_images = _answer(
                    st.session_state["rag"], prompt, st.session_state.chat_history
                )
                _render_sources(sources, page_images)
            except Exception as e:
                logging.exception("Answering failed")
                answer, sources = f"Error: {e}", []
                st.error(answer)
        # Rendered ColPali page images are not kept in history (memory); source rows are.
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        st.session_state.chat_history += [HumanMessage(content=prompt), AIMessage(content=answer)]


if __name__ == "__main__":
    main()
