"""Smoke tests for the Streamlit app (rendered headlessly with AppTest)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "src" / "ui" / "app.py")


def test_app_renders_without_document():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("📚 Multimodal RAG Chatbot")
    assert [r.label for r in at.sidebar.radio] == ["Retrieval mode"]


def test_missing_pdf_shows_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.text_input[0].set_value("does_not_exist.pdf")
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("PDF not found" in e.value for e in at.sidebar.error)


def test_question_before_loading_warns():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hello").run()
    assert any("Load a PDF first" in w.value for w in at.warning)
