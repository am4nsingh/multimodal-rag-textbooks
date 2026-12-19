"""Book profiles: conventions that differ between textbooks (book_profile.py)."""

import re

import pytest

from src.retriever.book_profile import BookProfile, load_profile
from src.retriever.chunking import build_chunks
from src.retriever.enrichment import (
    EnrichmentStats,
    Enricher,
    check_transcription,
    nothing_printed,
)
from src.retriever.layout_parser import Region, count_drawn
from src.retriever.parsing import (
    Block,
    ParsedDocument,
    _homework_after_headings,
    assign_sections,
)

OPENSTAX = BookProfile(
    example_end=r"^Significance\b",
    problem_headings=r"^(conceptual questions|problems|additional problems)$",
    unchecked_equations=True, drawn_math=True)


class TestLoading:
    def test_defaults_have_no_key_so_old_caches_stay_valid(self):
        assert BookProfile().key() == "" and OPENSTAX.key() != ""

    def test_file_named_after_the_pdf_is_merged(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.retriever.book_profile.PROFILE_DIR", tmp_path)
        (tmp_path / "mybook.yaml").write_text("drawn_math: true\n", encoding="utf-8")
        profile = load_profile("some/dir/mybook.pdf", {"book": {"example_end": "^Done"}})
        assert profile.drawn_math and profile.example_end == "^Done"
        assert load_profile("other.pdf") == BookProfile()

    def test_unknown_setting_is_an_error(self):
        with pytest.raises(ValueError, match="Unknown"):
            load_profile(None, {"book": {"exampel_end": "x"}})


class TestHomeworkHeadings:
    def test_homework_starts_at_printed_heading_and_ends_with_the_section(self):
        review = "12 Static Equilibrium > Chapter Review"
        blocks = [
            Block("heading", "Summary", 599, section=review),
            Block("text", "Elasticity is the tendency of solids to return.", 599,
                  section=review),
            Block("heading", "Conceptual Questions", 600, section=review),
            Block("text", "1. What can you say about a body in equilibrium?", 600,
                  section=review),
            Block("text", "Next chapter text.", 611, section="13 Gravitation"),
        ]
        _homework_after_headings(blocks, re.compile(OPENSTAX.problem_headings, re.I))
        assert [b.role for b in blocks] == ["", "", "problem", "problem", ""]

    def test_answer_key_bookmark_is_homework(self):
        doc = ParsedDocument(blocks=[Block("text", "1. 0.997 m/s to the right", 900)])
        assign_sections(doc, [(0, "Answer Key", 900)],
                        BookProfile(problem_titles=r"^(problems|answer key)\b"))
        assert doc.blocks[0].role == "problem"


class TestDrawnMaths:
    def test_text_boxes_with_drawn_glyphs_are_marked(self):
        text = Region("text", (100, 100, 400, 140))
        figure = Region("figure", (100, 200, 400, 400))
        glyphs = [(150 + 6 * i, 110, 155 + 6 * i, 118) for i in range(4)] + [(200, 300, 205, 305)]
        count_drawn([text, figure], glyphs)
        assert text.drawn == 4 and figure.drawn == 0

    def test_transcription_must_keep_the_printed_words_in_order(self):
        printed = "The density of iron is under standard conditions. Convert this to"
        good = ("The density of iron is $7.86\\,\\mathrm{g/cm^3}$ under standard conditions. "
                "Convert this to $\\mathrm{kg/m^3}$.")
        assert check_transcription(good, printed) == 1.0
        made_up = good + " Iron is a metal that rusts easily in moist air and water."
        assert check_transcription(made_up, printed) < 0.9
        assert check_transcription("The density is $7.86$.", printed) < 0.9

    def test_equation_without_printed_characters(self):
        assert nothing_printed(Block("equation", "6.4", 1, number="6.4"))
        assert not nothing_printed(Block("equation", "p = γh (2.7)", 1, number="2.7"))

    def _enricher(self, profile, answer):
        e = Enricher(cache=None, text_llm=None, vision_llm=None, profile=profile)
        e._ask = lambda kind, prompt, b64, n: answer
        return e

    def test_unchecked_equation_kept_only_when_the_profile_allows_it(self):
        for profile, kept in ((OPENSTAX, True), (BookProfile(), False)):
            b, stats = Block("equation", "", 1, b64="x"), EnrichmentStats()
            self._enricher(profile, "\\theta=\\tan^{-1}\\left(\\frac{v^2}{rg}\\right)") \
                .equation(b, stats)
            assert bool(b.latex) == kept
            assert stats.equations_unchecked == int(kept)

    def test_text_transcription_replaces_content_when_words_match(self):
        b = Block("text", "The density of iron is under standard conditions.", 31, b64="x")
        stats = EnrichmentStats()
        answer = "The density of iron is $7.86\\,\\mathrm{g/cm^3}$ under standard conditions."
        self._enricher(OPENSTAX, answer).transcribe(b, stats)
        assert b.content == answer and stats.texts_transcribed == 1


class TestExamples:
    def test_openstax_style_example(self):
        filler = "We have a collision and are given masses and initial velocities. " * 5
        blocks = [Block("heading", "EXAMPLE 9.6", 411, section="9.3"),
                  Block("heading", "Colliding Carts", 411, section="9.3"),
                  Block("text", "Two carts roll on a level track. " + filler, 411, section="9.3"),
                  Block("text", "Strategy " + filler, 411, section="9.3"),
                  Block("text", "Solution " + filler, 411, section="9.3"),
                  Block("heading", "Significance", 412, section="9.3"),
                  Block("text", "The principles apply to all objects. v = 0.997 m/s", 412,
                        section="9.3")]
        parts = [c for c in build_chunks(blocks, 400, 150, 0, OPENSTAX) if c.title]
        assert parts and all(c.title == "EXAMPLE 9.6 Colliding Carts" for c in parts)
        assert all(c.example == "9.6" for c in parts)
        assert "0.997" in parts[-1].content

    def test_name_printed_before_the_number(self):
        crowell = BookProfile(example_title=r"^example\s+(\d{1,3})$", example_title_before=True)
        before = "the same laws of physics apply in all inertial frames of reference. " * 3
        blocks = [Block("text", before, 64, section="1.2"),
                  Block("text", "The speed of sound", 64, section="1.2"),
                  Block("text", "example 3", 64, section="1.2"),
                  Block("text", "▷ The speed of sound in air is only 340 m/s, so why no "
                        "sonic booms? ▷ The air moves with the Earth.", 64, section="1.2")]
        parts = [c for c in build_chunks(blocks, 400, 150, 0, crowell) if c.title]
        assert parts and parts[0].title == "example 3 The speed of sound"
        assert parts[0].example == "3" and "340 m/s" in parts[0].content
        rest = [c for c in build_chunks(blocks, 400, 150, 0, crowell) if not c.title]
        assert all("The speed of sound" not in c.content for c in rest)

    def test_new_setting_keeps_earlier_profile_ids(self):
        # The id of configs/books/university-physics-volume-1.yaml before
        # example_title_before existed: its parse folder and index must stay valid.
        from src.retriever.book_profile import PROFILE_DIR
        assert load_profile(str(PROFILE_DIR / "university-physics-volume-1.pdf")).key() \
            == "5b036f4b"
