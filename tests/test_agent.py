"""Tests for the CRAG agent nodes and graph."""

from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from src.generation.qa import NOT_FOUND, MultimodalQAChain

CONFIG = {"agent": {"max_retries": 2, "relevance_threshold": 0.5, "min_relevant_docs": 2}}


def _doc(text, doc_id, page=1):
    return Document(page_content=text, metadata={"data_type": "text", "doc_id": doc_id,
                                                 "page_number": page, "source": "doc.pdf"})


class TestShouldRetry:
    def test_counts_accumulated_relevant_docs(self):
        from src.agent.graph import should_retry

        assert should_retry({"relevant_docs": [1, 2], "retry_count": 0}) == "generate"
        assert should_retry({"relevant_docs": [1], "retry_count": 0}) == "reformulate"
        assert should_retry({"relevant_docs": [], "retry_count": 2}) == "generate"
        assert should_retry({"use_colpali": True, "relevant_pages": [{"page": 1}],
                             "retry_count": 0}, min_relevant=1) == "generate"


class TestGrading:
    def test_json_verdicts_and_failures(self):
        from src.agent.nodes import grade_relevance_docs

        grader = MagicMock()
        replies = {"good": '{"relevant": true}', "bad": '{"relevant": false}',
                   "junk": "no idea"}

        def invoke(prompt):
            if "boom" in prompt:
                raise ConnectionError("down")
            for k, v in replies.items():
                if f"Document:\n{k}" in prompt:
                    return v
            return "{}"
        grader.invoke.side_effect = invoke
        docs = [_doc("good", "a"), _doc("bad", "b"), _doc("boom", "c"), _doc("junk", "d")]
        out = grade_relevance_docs({"original_question": "q", "retrieved_docs": docs}, grader)
        # junk -> "no" first word parses as False; failures -> None
        assert out["relevance_scores"] == [1.0, 0.0, None, 0.0]


class TestFilterRelevant:
    def test_failed_grades_kept_and_accumulates(self):
        from src.agent.nodes import filter_relevant

        prev = [_doc("earlier", "x")]
        state = {"retrieved_docs": [_doc("rel", "a"), _doc("irrel", "b"), _doc("ungraded", "c"),
                                    _doc("earlier", "x")],
                 "relevance_scores": [1.0, 0.0, None, 1.0], "relevant_docs": prev}
        kept = filter_relevant(state, threshold=0.5)["relevant_docs"]
        assert [d.page_content for d in kept] == ["earlier", "rel", "ungraded"]


    def test_high_rerank_score_overrides_grader_rejection(self):
        from src.agent.nodes import filter_relevant

        strong = _doc("clear definition", "a")
        strong.metadata["rerank_score"] = 0.95
        weak = _doc("noise", "b")
        weak.metadata["rerank_score"] = 0.3
        state = {"retrieved_docs": [strong, weak], "relevance_scores": [0.0, 0.0]}
        kept = filter_relevant(state, threshold=0.5, trust_rerank_score=0.8)["relevant_docs"]
        assert [d.page_content for d in kept] == ["clear definition"]
        assert filter_relevant(state, 0.5)["relevant_docs"] == []  # disabled by default


class TestGenerateFromDocs:
    def test_empty_context_returns_not_found_without_llm(self):
        from src.agent.nodes import generate_from_docs

        chain = MagicMock()
        out = generate_from_docs({"original_question": "q", "relevant_docs": []}, chain)
        assert out["answer"] == NOT_FOUND
        chain.generate.assert_not_called()

    def test_answers_original_question_with_history(self):
        from src.agent.nodes import generate_from_docs

        llm = MagicMock()
        llm.stream.return_value = iter(["Steel melts at 1370C [S1]"])
        chain = MultimodalQAChain(MagicMock(), llm)
        history = [HumanMessage(content="What is steel?"), AIMessage(content="A metal alloy.")]
        state = {"question": "reformulated search query", "original_question": "melting point?",
                 "chat_history": history,
                 "relevant_docs": [_doc("Steel melts at 1370C", "a", page=7)]}
        out = generate_from_docs(state, chain)
        assert out["answer"] == "Steel melts at 1370C [S1]"
        assert out["sources"][0]["pages"] == [7]
        msgs = llm.stream.call_args[0][0]
        contents = [m.content for m in msgs]
        assert "What is steel?" in contents and contents[-1] == "melting point?"
        assert "[S1]" in contents[0] and "p. 7" in contents[0]


class TestHybridGraph:
    def test_retries_then_not_found(self):
        from src.agent.graph import build_hybrid_graph, run_crag

        retriever = MagicMock()
        retriever.retrieve.return_value = [_doc("unrelated", "a")]
        text_llm = MagicMock()
        text_llm.invoke.return_value = "better query"
        chain = MultimodalQAChain(retriever, text_llm)
        grader = MagicMock()
        grader.invoke.return_value = '{"relevant": false}'

        out = run_crag(build_hybrid_graph(chain, grader, CONFIG), "q")
        assert out["answer"] == NOT_FOUND
        assert out["retry_count"] == 2
        assert retriever.retrieve.call_count == 3
        assert retriever.retrieve.call_args_list[-1][0][0] == "better query"

    def test_success_path_with_condensed_follow_up(self):
        from src.agent.graph import build_hybrid_graph, run_crag

        retriever = MagicMock()
        retriever.retrieve.return_value = [_doc("Bingham plastic info", "a", 14),
                                           _doc("toothpaste example", "b", 15)]
        text_llm = MagicMock()
        text_llm.invoke.return_value = "What are examples of Bingham plastics?"
        text_llm.stream.return_value = iter(["Toothpaste [S2]."])
        grader = MagicMock()
        grader.invoke.return_value = '{"relevant": true}'
        chain = MultimodalQAChain(retriever, text_llm)

        history = [HumanMessage(content="What is a Bingham plastic?"), AIMessage(content="...")]
        out = run_crag(build_hybrid_graph(chain, grader, CONFIG), "examples?", chat_history=history)
        assert out["answer"] == "Toothpaste [S2]."
        assert out["question"] == "What are examples of Bingham plastics?"
        retriever.retrieve.assert_called_once_with("What are examples of Bingham plastics?")
        assert [s["pages"] for s in out["sources"]] == [[14], [15]]


class TestColPaliGraph:
    def test_pages_graded_and_answered_with_page_numbers(self):
        from src.agent.graph import build_colpali_graph, run_crag

        colpali = MagicMock()
        colpali.retrieve.return_value = [(4, 9.1, "IMG4"), (9, 5.0, "IMG9")]
        vlm = MagicMock()
        vlm.score_relevance.side_effect = lambda q, img: 1.0 if img == "IMG4" else None
        vlm.generate.return_value = "answer [p. 4]"
        cfg = {**CONFIG, "agent": {**CONFIG["agent"], "min_relevant_docs": 1}}
        out = run_crag(build_colpali_graph(colpali, vlm, MagicMock(), cfg), "q", use_colpali=True)
        assert out["answer"] == "answer [p. 4]"
        args, kwargs = vlm.generate.call_args
        assert args[1] == ["IMG4", "IMG9"]  # ungraded (None) page kept
        assert kwargs["page_numbers"] == [4, 9]
