"""Tests for evaluation metrics and page-aware chunking."""

import json
from unittest.mock import MagicMock

import pytest

from src.evaluation.eval_runner import (
    AblationStudy,
    EvalQuestion,
    RAGEvaluator,
    average_precision,
    token_f1,
)


def _evaluator_with_judge(reply="0.8"):
    """Evaluator whose judge returns `reply` (str or callable(prompt) -> str)."""
    ev = RAGEvaluator(judge_backend="ollama")
    judge = MagicMock()
    judge.invoke.side_effect = reply if callable(reply) else (lambda p: reply)
    ev._judge = judge
    return ev, judge


class TestMetricHelpers:
    def test_token_f1_exact_and_disjoint(self):
        assert token_f1("The Reynolds number", "reynolds number") == pytest.approx(1.0)
        assert token_f1("apples", "oranges") == 0.0

    def test_token_f1_partial(self):
        assert 0.0 < token_f1("transition at 2300", "transition occurs at Re 2300") < 1.0

    def test_average_precision(self):
        assert average_precision([]) is None
        assert average_precision([False, False]) == 0.0
        assert average_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
        # Ranking matters: relevant item first scores higher than last
        assert average_precision([True, False]) > average_precision([False, True])

    def test_question_normalization(self):
        q = EvalQuestion.from_any("plain")
        assert q.ground_truth is None and q.relevant_pages == []
        q = EvalQuestion.from_any({"question": "q", "reference": "ref", "pages": 4})
        assert q.ground_truth == "ref" and q.relevant_pages == [4]
        with pytest.raises(ValueError):
            EvalQuestion.from_any({"ground_truth": "x"})


class TestRunEvaluation:
    def test_plain_questions_backward_compatible(self):
        ev, _ = _evaluator_with_judge("0.6")
        results = ev.run_evaluation(lambda q: "ans", ["q1"], context_fn=lambda q: "ctx")
        r = results[0]
        assert r.faithfulness == 0.6 and r.answer_relevancy == 0.6
        assert r.answer_correctness is None and r.context_precision is None
        assert r.retrieval_time_ms == 0.0
        assert r.overall_score == pytest.approx(0.6)

    def test_ground_truth_triggers_accuracy_check(self):
        ev, judge = _evaluator_with_judge("0.9")
        items = [{"question": "What is Re at transition?", "ground_truth": "about 2300"}]
        r = ev.run_evaluation(lambda q: "about 2300", items)[0]
        assert r.ground_truth == "about 2300"
        assert r.answer_correctness == 0.9
        assert r.answer_f1 == pytest.approx(1.0)
        assert any("Reference answer: about 2300" in c.args[0] for c in judge.invoke.call_args_list)

    def test_page_based_precision_and_retrieval_time(self):
        ev, _ = _evaluator_with_judge("0.5")
        items = [{"question": "q", "relevant_pages": [3]}]
        retrieve = lambda q: [
            {"text": "a", "pages": [7]},
            {"text": "b", "pages": [2, 3]},
            {"text": "c", "pages": []},
        ]
        r = ev.run_evaluation(lambda q: "ans", items, retrieve_fn=retrieve)[0]
        assert r.context_precision == pytest.approx(0.5)  # relevant at rank 2
        assert r.page_hit == 1.0
        assert r.retrieved_pages == [[7], [2, 3], []]
        assert r.retrieval_time_ms > 0.0
        # Faithfulness context is derived from retrieved text when no context_fn
        assert r.faithfulness == 0.5

    def test_page_miss(self):
        ev, _ = _evaluator_with_judge("0.5")
        items = [{"question": "q", "relevant_pages": [10]}]
        r = ev.run_evaluation(
            lambda q: "a", items, retrieve_fn=lambda q: [{"text": "x", "pages": [1]}]
        )[0]
        assert r.context_precision == 0.0 and r.page_hit == 0.0

    def test_judge_based_precision_without_page_labels(self):
        def reply(prompt):
            if "Retrieved context: good" in prompt:
                return "1"
            if "Retrieved context:" in prompt:
                return "0"
            return "0.7"
        ev, _ = _evaluator_with_judge(reply)
        items = [{"question": "q", "ground_truth": "gt"}]
        retrieve = lambda q: [{"text": "bad", "pages": []}, {"text": "good", "pages": []}]
        r = ev.run_evaluation(lambda q: "a", items, retrieve_fn=retrieve)[0]
        assert r.context_precision == pytest.approx(0.5)
        assert r.page_hit is None

    def test_judge_failure_gives_none_not_crash(self):
        ev, _ = _evaluator_with_judge(lambda p: (_ for _ in ()).throw(RuntimeError("down")))
        items = [{"question": "q", "ground_truth": "gt"}]
        r = ev.run_evaluation(
            lambda q: "a", items, retrieve_fn=lambda q: [{"text": "t", "pages": []}]
        )[0]
        assert r.answer_correctness is None and r.context_precision is None
        assert r.answer_f1 == 0.0


class TestRetrievalRankMetrics:
    def test_recall_and_mrr(self):
        from src.evaluation.eval_runner import page_retrieval_metrics

        hit, recall, rr = page_retrieval_metrics([3, 4], [[7], [2, 3], [9]])
        assert hit == 1.0 and recall == 0.5 and rr == pytest.approx(0.5)
        assert page_retrieval_metrics([5], [[1], [2]]) == (0.0, 0.0, 0.0)

    def test_dict_answer_uses_generator_contexts_for_faithfulness(self):
        ev, judge = _evaluator_with_judge("0.9")
        items = [{"question": "q", "relevant_pages": [3]}]
        r = ev.run_evaluation(
            lambda q: {"answer": "ans", "contexts": [{"text": "USED CONTEXT", "pages": [3]}]},
            items,
            retrieve_fn=lambda q: [{"text": "retrieved only", "pages": [3]}],
        )[0]
        assert r.answer == "ans" and r.mrr == 1.0 and r.page_recall == 1.0
        faith_prompt = next(c.args[0] for c in judge.invoke.call_args_list
                            if "faithfully" in c.args[0])
        assert "USED CONTEXT" in faith_prompt and "retrieved only" not in faith_prompt


class TestAblationStudy:
    def test_aggregates_and_saves(self, tmp_path):
        ev, _ = _evaluator_with_judge("1.0")
        study = AblationStudy(ev, [
            {"question": "q1", "ground_truth": "a", "relevant_pages": [1]},
            "q2",
        ])
        run = study.add_run(
            "cfg", "desc", qa_fn=lambda q: "a",
            retrieve_fn=lambda q: [{"text": "t", "pages": [1]}],
        )
        assert run.avg_correctness == 1.0
        assert run.avg_page_hit == 1.0
        assert run.avg_context_precision == 1.0 and run.avg_precision == 1.0
        assert run.avg_retrieval_ms is not None

        study.add_run("no-retrieval", "desc", qa_fn=lambda q: "a")
        table = study.summary_table()
        assert "cfg" in table and "N/A" in table

        out = tmp_path / "res.json"
        study.save_results(str(out))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data[0]["avg_context_precision"] == 1.0
        assert data[0]["results"][0]["ground_truth"] == "a"


class TestPageAwareChunking:
    """Evaluation scores pages, so every chunk must know exactly which pages it came from."""

    def test_pages_follow_the_text(self):
        from src.retriever.chunking import build_chunks
        from src.retriever.parsing import Block

        blocks = [Block("text", f"Page one sentence number {i} about fluids.", 1)
                  for i in range(12)]
        blocks += [Block("text", f"Page two sentence number {i} about pipes.", 2)
                   for i in range(12)]
        chunks = build_chunks(blocks, parent_size=400, child_size=45, child_overlap=0)

        assert len(chunks) > 1
        for text, pages in [(c.content, c.pages) for c in chunks] + [
            kid for c in chunks for kid in c.children
        ]:
            assert pages == [n for n, word in ((1, "fluids"), (2, "pipes")) if word in text]

    def test_missing_pages_produce_no_metadata(self):
        from src.retriever.chunking import build_chunks
        from src.retriever.parsing import Block, page_span_metadata

        (chunk,) = build_chunks([Block("text", "some text without page info here", None)])
        assert chunk.pages == []
        assert page_span_metadata([None]) == {}

    def test_page_metadata_roundtrip(self):
        from src.retriever.parsing import page_span_metadata, pages_from_metadata

        meta = page_span_metadata([4, 3, None, 4])
        assert meta == {"page_number": 3, "page_end": 4, "page_numbers": "3,4"}
        assert all(isinstance(v, (int, str)) for v in meta.values())  # Chroma-safe
        assert pages_from_metadata(meta) == [3, 4]
        assert pages_from_metadata({"page_number": 5}) == [5]
        assert pages_from_metadata({"data_type": "text"}) == []


class TestNaiveBaseline:
    def test_pages_are_cut_naively_and_keep_their_page(self):
        from src.evaluation.baseline import split_pages

        docs = split_pages({3: "word " * 500, 4: "short page"}, "book.pdf")
        assert all(len(d.page_content) <= 1000 for d in docs)
        assert {d.metadata["page_number"] for d in docs} == {3, 4}
        assert docs[0].metadata == {"data_type": "text", "source": "book.pdf", "page_number": 3}

    def test_parsed_pages_use_checked_latex_and_tables(self):
        from src.evaluation.baseline import parsed_pages
        from src.retriever.parsing import Block, ParsedDocument, ParsedTable

        doc = ParsedDocument(
            blocks=[Block("text", "Pressure grows with depth.", 2),
                    Block("equation", "p = γh (2.7)", 2, number="2.7", latex="p=\\gamma h"),
                    Block("text", "front matter", 1, role="skip")],
            tables=[ParsedTable(html="| a | b |", text="a b", page=2)])
        assert parsed_pages(doc) == {2: "Pressure grows with depth.\n"
                                        "$$p=\\gamma h \\tag{2.7}$$\n| a | b |"}
