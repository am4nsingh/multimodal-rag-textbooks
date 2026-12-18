"""State type definitions for the CRAG (Corrective RAG) agent."""

from typing import Any, Dict, List, Optional

from typing_extensions import TypedDict


class RAGState(TypedDict, total=False):
    question: str               # current retrieval query (may be reformulated)
    original_question: str      # standalone form of the user's question (answered)
    chat_history: list
    retrieved_docs: list
    retrieved_pages: List[Dict[str, Any]]   # [{"page": int, "score": float, "image": PIL}]
    relevance_scores: List[Optional[float]]  # 1.0 / 0.0, None = grading failed
    relevant_docs: list
    relevant_pages: List[Dict[str, Any]]
    answer: str
    sources: List[Dict[str, Any]]
    retry_count: int
    use_colpali: bool
