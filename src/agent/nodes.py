"""Individual agent nodes for the CRAG (Corrective RAG) pipeline."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from src.generation.qa import NOT_FOUND, condense_question
from src.llm import parse_bool_verdict
from src.retriever.hybrid_retriever import rerank_text

logger = logging.getLogger(__name__)


def is_relevant(score: Optional[float], threshold: float) -> bool:
    """A failed grade (None) is kept: grading errors must not silently drop evidence."""
    return score is None or score > threshold


def condense(state: dict, llm) -> dict:
    standalone = condense_question(llm, state["question"], state.get("chat_history"))
    return {"question": standalone, "original_question": standalone}


def retrieve_hybrid(state: dict, retriever) -> dict:
    return {"retrieved_docs": retriever.retrieve(state["question"])}


def retrieve_colpali(state: dict, colpali_retriever, k: int = 5) -> dict:
    results = colpali_retriever.retrieve(state["question"], k=k)
    return {"retrieved_pages": [{"page": p, "score": s, "image": img} for p, s, img in results]}


def _grade_parallel(items: list, fn) -> List[Optional[float]]:
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(len(items), 4)) as ex:
        return list(ex.map(fn, items))


def grade_relevance_docs(state: dict, grader_llm) -> dict:
    """Binary JSON relevance grade per document: 1.0 / 0.0, or None if grading failed."""
    question = state["original_question"]

    def score_one(doc) -> Optional[float]:
        prompt = (
            "You grade search results. Does the document contain information that helps "
            "answer the question? Reply with JSON only: "
            '{"relevant": true} or {"relevant": false}.\n\n'
            f"Question: {question}\n\nDocument:\n{rerank_text(doc, max_chars=1500)}"
        )
        try:
            verdict = parse_bool_verdict(grader_llm.invoke(prompt))
        except Exception as e:
            logger.warning("Relevance grading failed: %s", e)
            return None
        if verdict is None:
            logger.warning("Unparseable relevance grade; keeping document")
            return None
        return float(verdict)

    return {"relevance_scores": _grade_parallel(state.get("retrieved_docs", []), score_one)}


def grade_relevance_pages(state: dict, vlm) -> dict:
    question = state["original_question"]
    return {"relevance_scores": _grade_parallel(
        state.get("retrieved_pages", []),
        lambda page: vlm.score_relevance(question, page["image"]),
    )}


def _doc_key(doc) -> str:
    md = doc.metadata or {}
    return md.get("doc_id") or str(hash(doc.page_content))


def filter_relevant(state: dict, threshold: float = 0.5,
                    trust_rerank_score: float = 1.01) -> dict:
    """Keep relevant items, accumulating them across retries (deduplicated).

    Documents the cross-encoder scored at or above ``trust_rerank_score`` are kept
    even if the LLM grader rejects them: small graders produce false negatives on
    clearly relevant passages (seen in the subset evaluation).
    """
    scores = state.get("relevance_scores", [])
    if state.get("use_colpali"):
        kept = list(state.get("relevant_pages") or [])
        seen = {p["page"] for p in kept}
        for page, s in zip(state.get("retrieved_pages", []), scores):
            if is_relevant(s, threshold) and page["page"] not in seen:
                kept.append(page)
                seen.add(page["page"])
        return {"relevant_pages": kept}

    kept = list(state.get("relevant_docs") or [])
    seen = {_doc_key(d) for d in kept}
    for doc, s in zip(state.get("retrieved_docs", []), scores):
        key = _doc_key(doc)
        trusted = (doc.metadata or {}).get("rerank_score", 0.0) >= trust_rerank_score
        if (trusted or is_relevant(s, threshold)) and key not in seen:
            kept.append(doc)
            seen.add(key)
    return {"relevant_docs": kept}


def reformulate_query(state: dict, llm) -> dict:
    prompt = (
        "A search over a technical document did not find enough relevant passages. "
        "Rewrite the search query using different wording or more specific technical "
        "terms. Return only the new query.\n\n"
        f"User question: {state['original_question']}\n"
        f"Previous query: {state['question']}"
    )
    try:
        new_q = str(llm.invoke(prompt)).strip().splitlines()[0].strip().strip('"')
    except Exception as e:
        logger.warning("Query reformulation failed: %s", e)
        new_q = ""
    return {"question": new_q or state["question"], "retry_count": state.get("retry_count", 0) + 1}


def generate_from_docs(state: dict, qa_chain) -> dict:
    """Answer the user's (standalone) question from the graded-relevant documents."""
    docs = state.get("relevant_docs") or []
    if not docs:
        return {"answer": NOT_FOUND, "sources": []}
    prep = qa_chain.prepare_from_docs(
        state["original_question"], docs, chat_history=state.get("chat_history"),
    )
    return {"answer": qa_chain.generate(prep), "sources": prep.sources}


def generate_from_pages(state: dict, vlm) -> dict:
    pages = state.get("relevant_pages") or []
    if not pages:
        return {"answer": NOT_FOUND, "sources": []}
    answer = vlm.generate(
        state["original_question"], [p["image"] for p in pages],
        chat_history=state.get("chat_history", []),
        page_numbers=[p["page"] for p in pages],
    )
    sources = [{"id": f"p{p['page']}", "type": "page", "pages": [p["page"]],
                "score": p.get("score")} for p in pages]
    return {"answer": answer, "sources": sources}
