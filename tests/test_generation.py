"""Tests for the QA chain (citations, vision routing, rewriting) and the VLM generator."""

import base64
from io import BytesIO
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image
import pytest

from src.generation.qa import (NOT_FOUND, QA_PROMPT, MultimodalQAChain, answer_part,
                               build_context, condense_question, make_qa_prompt)


def _docs():
    return [
        Document(page_content="Fluids deform continuously.",
                 metadata={"data_type": "text", "page_number": 3, "source": "book.pdf"}),
        Document(page_content="<table>Hg 13.55</table>",
                 metadata={"data_type": "table", "summary": "SG of mercury", "page_number": 10}),
        Document(page_content="IMGB64", metadata={"data_type": "image", "summary": "Shear plot",
                                                  "caption": "FIGURE 1.7", "page_numbers": "14,15"}),
    ]


class TestBuildContext:
    def test_numbered_sources_with_pages_and_images(self):
        context, images, sources = build_context(_docs())
        assert "[S1] (text, book.pdf, p. 3)" in context
        assert "[S2] (table" in context and "SG of mercury" in context and "13.55" in context
        assert "[S3] (image" in context and "pp. 14-15" in context and "FIGURE 1.7" in context
        assert images == ["IMGB64"]
        assert [s["id"] for s in sources] == ["S1", "S2", "S3"]
        assert sources[2]["image_b64"] == "IMGB64" and sources[1]["pages"] == [10]


class TestQAChain:
    def _chain(self, docs, vision=True):
        retriever = MagicMock()
        retriever.retrieve.return_value = docs
        text_llm = MagicMock()
        text_llm.stream.return_value = iter(["text ", "answer"])
        text_llm.invoke.return_value = "standalone question"
        vision_llm = MagicMock() if vision else None
        if vision:
            vision_llm.bind.return_value.stream.return_value = iter(["vision ", "answer"])
        return MultimodalQAChain(retriever, text_llm, vision_llm), retriever, text_llm, vision_llm

    def test_images_go_to_vision_model(self):
        chain, _, text_llm, vision_llm = self._chain(_docs())
        out = chain.invoke({"question": "q"})
        assert out["answer"] == "vision answer"
        vision_llm.bind.assert_called_once_with(images=["IMGB64"])
        text_llm.stream.assert_not_called()
        assert len(out["sources"]) == 3

    def test_text_only_uses_text_model(self):
        chain, _, text_llm, vision_llm = self._chain(_docs()[:2])
        assert chain.invoke({"question": "q"})["answer"] == "text answer"
        vision_llm.bind.assert_not_called()

    def test_vision_failure_falls_back_and_logs(self, caplog):
        chain, _, _, vision_llm = self._chain(_docs())
        vision_llm.bind.return_value.stream.side_effect = RuntimeError("no vision")
        with caplog.at_level("WARNING"):
            assert chain.invoke({"question": "q"})["answer"] == "text answer"
        assert "Vision model failed" in caplog.text

    def test_no_docs_returns_not_found(self):
        chain, _, text_llm, _ = self._chain([])
        assert chain.invoke({"question": "q"})["answer"] == NOT_FOUND
        text_llm.stream.assert_not_called()

    def test_follow_up_is_condensed_before_retrieval(self):
        chain, retriever, _, _ = self._chain(_docs()[:1])
        history = [HumanMessage(content="What is a fluid?"), AIMessage(content="...")]
        out = chain.invoke({"question": "and a solid?", "chat_history": history})
        retriever.retrieve.assert_called_once_with("standalone question")
        assert out["standalone_question"] == "standalone question"

    def test_source_scoping(self):
        chain, retriever, _, _ = self._chain(_docs()[:1])
        chain.source_ids = ["abc"]
        chain.retrieve("q")
        retriever.retrieve.assert_called_once_with("q", source_ids=["abc"])


class TestAnswerStyle:
    def _system(self, prompt):
        return prompt.format_messages(question="q", context="C", chat_history=[])[0].content

    def test_rules_are_added_only_when_asked(self):
        assert self._system(make_qa_prompt()) == self._system(QA_PROMPT)
        assert "printed in that source" not in self._system(QA_PROMPT)
        assert "printed in that source" in self._system(make_qa_prompt(["printed_result"]))
        with pytest.raises(ValueError):
            make_qa_prompt(["no_such_rule"])

    def test_quote_first_scores_only_the_answer(self):
        assert answer_part("Evidence: [S1] v = 3 m/s\n**Answer:** 4 m/s [S1]") == "4 m/s [S1]"
        assert answer_part("no parts at all") == "no parts at all"
        retriever = MagicMock()
        retriever.retrieve.return_value = [Document(page_content="v = 3 m/s")]
        text_llm = MagicMock()
        text_llm.stream.return_value = iter(["Evidence: v = 3 m/s [S1]\n", "Answer: 3 m/s"])
        chain = MultimodalQAChain(retriever, text_llm, None, answer_style=["quote_first"])
        prep = chain.prepare("speed?")
        assert chain.generate(prep) == "3 m/s"
        assert prep.evidence.startswith("Evidence:")


class TestCondense:
    def test_no_history_is_noop_and_failure_falls_back(self):
        llm = MagicMock()
        assert condense_question(llm, "q", []) == "q"
        llm.invoke.side_effect = RuntimeError("down")
        assert condense_question(llm, "q", [HumanMessage(content="x")]) == "q"


class TestVLMGenerator:
    def _vlm(self, grader_reply='{"relevant": true}'):
        from src.generation.vlm import VLMGenerator

        with patch("src.generation.vlm.VLMGenerator._init_ollama"):
            vlm = VLMGenerator(backend="ollama", model_name="test", max_image_side=200)
        vlm._model = MagicMock()
        vlm._model.bind.return_value.invoke.return_value = "answer [p. 7]"
        vlm._grader = MagicMock()
        if isinstance(grader_reply, Exception):
            vlm._grader.bind.return_value.invoke.side_effect = grader_reply
        else:
            vlm._grader.bind.return_value.invoke.return_value = grader_reply
        return vlm

    def test_image_to_base64_downscales(self):
        vlm = self._vlm()
        b64 = vlm._image_to_base64(Image.new("RGB", (1000, 500), "red"))
        img = Image.open(BytesIO(base64.b64decode(b64)))
        assert max(img.size) == 200

    def test_generate_maps_image_citations_to_pages(self):
        vlm = self._vlm()
        vlm._model.bind.return_value.invoke.return_value = "Yield stress [2], shown in (image 1) [9]."
        imgs = [Image.new("RGB", (50, 50)), Image.new("RGB", (50, 50))]
        out = vlm.generate("q", imgs, page_numbers=[14, 15])
        # Positions become real pages; out-of-range numbers are left untouched.
        assert out == "Yield stress [p. 15], shown in [p. 14] [9]."
        prompt = vlm._model.bind.return_value.invoke.call_args[0][0]
        assert "[1]" in prompt and NOT_FOUND in prompt

    def test_generate_without_pages(self):
        assert self._vlm().generate("q", []) == NOT_FOUND

    def test_grading(self):
        img = Image.new("RGB", (50, 50))
        assert self._vlm('{"relevant": true}').score_relevance("q", img) == 1.0
        assert self._vlm('{"relevant": false}').score_relevance("q", img) == 0.0
        assert self._vlm("gibberish").score_relevance("q", img) is None
        assert self._vlm(ConnectionError("down")).score_relevance("q", img) is None


class TestParseVerdict:
    def test_variants(self):
        from src.llm import parse_bool_verdict

        assert parse_bool_verdict('{"relevant": true}') is True
        assert parse_bool_verdict('noise {"relevant": "no"} noise') is False
        assert parse_bool_verdict("Yes, it is.") is True
        assert parse_bool_verdict('{"relevant": 0.9}') is True
        assert parse_bool_verdict("maybe") is None


class TestRetry:
    def test_dropped_connection_is_retried_once(self, monkeypatch):
        from langchain_core.documents import Document

        import src.generation.qa as qa

        monkeypatch.setattr(qa, "RETRY_WAIT", 0)
        calls = []

        class Flaky:
            def stream(self, messages):
                calls.append(1)
                yield "half"
                if len(calls) == 1:
                    raise ConnectionError("runner went away")
                yield " answer"

        chain = qa.MultimodalQAChain(retriever=None, text_llm=Flaky())
        prep = chain.prepare_from_docs("q?", [Document(page_content="x", metadata={})])
        assert chain.generate(prep) == "half answer" and len(calls) == 2
