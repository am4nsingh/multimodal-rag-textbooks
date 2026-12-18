"""
LangGraph CRAG (Corrective RAG) orchestration.

condense -> retrieve -> grade -> filter -> (enough relevant?) -> generate
                 ^                                   | no, retries left
                 +----------- reformulate <----------+

Relevant evidence accumulates across retries. If nothing relevant is found
after the retry budget, the agent answers that the document does not contain
the answer instead of generating from an empty context.
"""

from typing import Any, Dict, List, Optional

from langgraph.graph import END, StateGraph

from src.agent import nodes
from src.agent.state import RAGState


def should_retry(state: RAGState, min_relevant: int = 2, max_retries: int = 2) -> str:
    key = "relevant_pages" if state.get("use_colpali") else "relevant_docs"
    found = len(state.get(key) or [])
    if found < min_relevant and state.get("retry_count", 0) < max_retries:
        return "reformulate"
    return "generate"


def _build(retrieve, grade, generate, condense, reformulate, config: dict):
    agent_cfg = config.get("agent", {})
    min_relevant = agent_cfg.get("min_relevant_docs", 2)
    max_retries = agent_cfg.get("max_retries", 2)
    threshold = agent_cfg.get("relevance_threshold", 0.5)
    trust = agent_cfg.get("trust_rerank_score", 1.01)  # > 1 disables

    graph = StateGraph(RAGState)
    graph.add_node("condense", condense)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("filter", lambda s: nodes.filter_relevant(
        s, threshold=threshold, trust_rerank_score=trust))
    graph.add_node("reformulate", reformulate)
    graph.add_node("generate", generate)

    graph.set_entry_point("condense")
    graph.add_edge("condense", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "filter")
    graph.add_conditional_edges(
        "filter",
        lambda s: should_retry(s, min_relevant, max_retries),
        {"reformulate": "reformulate", "generate": "generate"},
    )
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("generate", END)
    return graph.compile()


def build_hybrid_graph(qa_chain, grader_llm, config: dict):
    """CRAG graph over the hybrid retriever. ``qa_chain`` is a MultimodalQAChain."""
    text_llm = qa_chain.text_llm
    return _build(
        retrieve=lambda s: {"retrieved_docs": qa_chain.retrieve(s["question"])},
        grade=lambda s: nodes.grade_relevance_docs(s, grader_llm),
        generate=lambda s: nodes.generate_from_docs(s, qa_chain),
        condense=lambda s: nodes.condense(s, text_llm),
        reformulate=lambda s: nodes.reformulate_query(s, text_llm),
        config=config,
    )


def build_colpali_graph(colpali_retriever, vlm, text_llm, config: dict):
    """CRAG graph using ColPali page retrieval + VLM grading and generation."""
    k = config.get("colpali", {}).get("top_k", 3)
    return _build(
        retrieve=lambda s: nodes.retrieve_colpali(s, colpali_retriever, k=k),
        grade=lambda s: nodes.grade_relevance_pages(s, vlm),
        generate=lambda s: nodes.generate_from_pages(s, vlm),
        condense=lambda s: nodes.condense(s, text_llm),
        reformulate=lambda s: nodes.reformulate_query(s, text_llm),
        config=config,
    )


def run_crag(graph, question: str, use_colpali: bool = False,
             chat_history: Optional[List] = None) -> Dict[str, Any]:
    """Run the agent. Returns ``{"answer", "sources", "question", "retry_count"}``."""
    initial_state: RAGState = {
        "question": question,
        "original_question": question,
        "chat_history": chat_history or [],
        "retrieved_docs": [],
        "retrieved_pages": [],
        "relevance_scores": [],
        "relevant_docs": [],
        "relevant_pages": [],
        "answer": "",
        "sources": [],
        "retry_count": 0,
        "use_colpali": use_colpali,
    }
    result = graph.invoke(initial_state)
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "question": result.get("original_question", question),
        "retry_count": result.get("retry_count", 0),
        "relevant_docs": result.get("relevant_docs", []),
        "relevant_pages": result.get("relevant_pages", []),
    }
