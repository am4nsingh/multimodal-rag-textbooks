"""Tests for the document reader: exact text, layout, sections, chunks and checking."""

import base64
import io
import json

import pytest

from src.retriever.chunking import build_chunks, is_letter_banner
from src.retriever.enrichment import (
    check_equation,
    check_table,
    clean_latex,
    clean_table,
    looks_runaway,
    restore_accents,
)
from src.retriever.glyph_maps import decode_glyph
from src.retriever.layout_parser import (
    Region,
    _fix_captions,
    assign_chars,
    reading_order,
)
from src.retriever.native_text import Char, build_lines, clean_text, join_lines, vocabulary
from src.retriever.parsing import (
    Block,
    ParsedDocument,
    ParsedImage,
    assign_sections,
    find_refs,
    is_small_figure,
    label_ref,
    partition_in_chunks,
    pdf_page_count,
    write_page_range,
)


def chars(text, x=0.0, baseline=10.0, size=10.0, font="Times-Roman", width=5.0):
    out = []
    for ch in text:
        out.append(Char(ch, x, x + width, baseline, size, font))
        x += width
    return out


def region(kind, x0, y0, x1, y1, text="", number=""):
    return Region(kind, (x0, y0, x1, y1), text=text, number=number)


class TestSymbolFonts:
    def test_private_codes_become_real_symbols(self):
        assert decode_glyph("PBB", "one", "1") == "("
        assert decode_glyph("Grk", "code103", "g") == "γ"
        assert decode_glyph("MathematicalPi-One", "H11005", "(cid:2)") == "="
        # The same code can mean another symbol elsewhere: the glyph name decides.
        assert decode_glyph("MathematicalPi-One", "H11002", "(cid:2)") == "−"

    def test_tex_fonts_any_point_size(self):
        assert decode_glyph("CMMI10", "code46", "(cid:46)") == "▷"
        assert decode_glyph("CMMI8", "code96", "(cid:96)") == "ℓ"
        assert decode_glyph("CMEX10", "code90", "(cid:90)") == "∫"
        assert decode_glyph("MSBM10", "code126", "(cid:126)") == "ℏ"
        assert decode_glyph("CMSY10", "code1", "·") == "·"  # characters with Unicode kept

    def test_ordinary_fonts_untouched_and_unknown_codes_dropped(self):
        assert decode_glyph("Times-Roman", "one", "1") == "1"
        assert decode_glyph("Mystery", None, "(cid:77)") == ""


class TestLines:
    def test_superscripts_subscripts_and_spaces(self):
        line = chars("62.4") + chars("lb/ft", x=24) + chars("3", x=49, baseline=6, size=6)
        assert build_lines(line)[0].text == "62.4 lb/ft^3"
        line = chars("p") + chars("1", x=5, baseline=12, size=6) + chars("=h", x=14)
        assert build_lines(line)[0].text == "p_1 =h"

    def test_dot_above_a_letter_is_an_accent(self):
        line = chars("γ=1") + [Char("·", 1, 3, 4, 10, "MathematicalPi-Four")]
        assert build_lines(line)[0].text == "γ̇=1"

    def test_wrapped_words_are_rejoined(self):
        vocab = vocabulary(["the pressure is high", "a steady-state flow"])
        assert join_lines(["the pres-", "sure is"], vocab) == "the pressure is"
        assert join_lines(["a steady-", "state flow"], vocab) == "a steady-state flow"

    def test_decorative_spacing_removed(self):
        assert clean_text("F I G U R E  E1.6b") == "FIGURE E1.6b"
        assert clean_text("TA BLEB . 3 Properties") == "TABLE B.3 Properties"
        assert clean_text("TABLE 1 1 . 3 Summary") == "TABLE 11.3 Summary"


class TestLayout:
    def test_two_columns_read_one_after_the_other(self):
        rs = [region("text", 320, 100, 560, 200, "right top"),
              region("text", 40, 100, 280, 150, "left top"),
              region("text", 40, 160, 280, 300, "left bottom"),
              region("text", 320, 210, 560, 300, "right bottom")]
        assert [r.text for r in reading_order(rs, 600)] == [
            "left top", "left bottom", "right top", "right bottom"]

    def test_margin_note_comes_after_the_main_text(self):
        rs = [region("text", 30, 100, 130, 150, "note"),
              region("text", 160, 90, 560, 200, "main")]
        assert [r.text for r in reading_order(rs, 600)] == ["main", "note"]

    def test_centred_equation_is_not_a_second_column(self):
        rs = [region("text", 160, 100, 250, 112, "it follows that"),
              region("equation", 300, 120, 400, 150, "p = γh"),
              region("text", 160, 160, 560, 200, "where")]
        assert [r.text for r in reading_order(rs, 600)] == ["it follows that", "p = γh", "where"]

    def test_name_stays_with_its_equation(self):
        rs = [region("text", 100, 100, 200, 112, "Mass flowrate"),
              region("text", 100, 140, 200, 152, "Average velocity"),
              region("equation", 300, 98, 400, 114, "eq a"),
              region("equation", 300, 138, 400, 154, "eq b")]
        assert [r.text for r in reading_order(rs, 600)] == [
            "Mass flowrate", "eq a", "Average velocity", "eq b"]

    def test_stray_characters_are_rescued(self):
        rs = [region("equation", 100, 100, 200, 120), region("figure", 100, 300, 300, 400)]
        rs[0].chars = chars("p=h", x=110, baseline=115)
        number = chars("(2.8)", x=400, baseline=115)
        label = chars("Fixed", x=305, baseline=350)
        inside, rs[0].chars = rs[0].chars, []
        out = assign_chars(rs, inside + number + label, (600, 800))
        assert len(out) == 2
        assert sorted(c.text for c in out[0].chars) == sorted("p=h(2.8)")
        assert out[1].bbox[2] > 320  # the figure grew to include its label

    def test_split_caption_is_joined_and_paragraph_is_not_a_caption(self):
        rs = [region("heading", 50, 50, 100, 60, "TABLE 1.1"),
              region("caption", 50, 62, 300, 72, "Dimensions of common quantities"),
              region("caption", 50, 200, 300, 260, "This is ordinary text that the layout "
                     "model took for a caption by mistake, because it is printed below a "
                     "figure in the right column.")]
        out = _fix_captions(rs)
        assert [r.kind for r in out] == ["caption", "text"]
        assert out[0].text == "TABLE 1.1 Dimensions of common quantities"


class TestReferences:
    def test_find_refs(self):
        assert find_refs("see Fig. 2.10, Eq. 1.9, Table B.3 and equation (2.8)") == [
            "fig:2.10", "eq:1.9", "table:b.3", "eq:2.8"]
        assert find_refs("explain Example 1.7 and problem 2.106") == [
            "example:1.7", "problem:2.106"]
        assert find_refs("What is a Bingham plastic?") == []
        # Appendix figures of examples, also when printed with a space ("EA. 2c").
        assert find_refs("see Fig. EA.1a and Fig. EA. 2c") == ["fig:ea.1a", "fig:ea.2c"]

    def test_label_ref(self):
        assert label_ref("FIGURE E1.6b") == "fig:e1.6b"
        assert label_ref("FIGURE EA.1") == "fig:ea.1"
        assert label_ref("TABLE B.3 Physical Properties") == "table:b.3"
        assert label_ref("V1.5 Capillary tube viscometer") is None


class TestSections:
    OUTLINE = [(0, "Preface", 1), (0, "1 Introduction", 2), (1, "1.1 Fluids", 2),
               (1, "1.2 Units", 3), (1, "Problems", 4)]

    def _doc(self):
        return ParsedDocument(blocks=[
            Block("text", "Thanks to everyone", 1),
            Block("heading", "1.1 Fluids", 2), Block("text", "A fluid flows.", 2),
            Block("text", "Still fluids on the next page.", 3),
            Block("heading", "1.2 Units", 3), Block("equation", "x = 2 (0.881)", 3, number="0.881"),
            Block("equation", "F = ma (1.4) (1)", 3, number="1"),
            Block("heading", "Problems", 4), Block("text", "1.12 Find the force.", 4),
            Block("equation", " 1.15 ", 4), Block("equation", "v = 1.15", 4),
        ], images=[ParsedImage("x", 3, caption="", context="Still fluids on")])

    def test_paths_roles_and_equation_numbers(self):
        doc = self._doc()
        assign_sections(doc, self.OUTLINE)
        b = doc.blocks
        assert b[0].role == "skip"
        assert b[3].section == "1 Introduction > 1.1 Fluids"  # carries over the page break
        assert b[5].section.endswith("1.2 Units")
        assert b[5].number == ""       # a value in brackets is not an equation number
        assert b[6].number == "1.4"    # the book's number wins over a local "(1)"
        assert b[8].role == "problem"
        assert b[9].number == "1.15"   # drawn maths: only the bare number is printed
        assert b[10].number == ""      # a bare value after other characters is not
        assert doc.images[0].section.endswith("1.1 Fluids")

    def test_chapter_word_before_the_number(self):
        doc = ParsedDocument(blocks=[
            Block("heading", "2.2 Components", 5), Block("equation", "2.12", 5),
            Block("equation", "A = B (2.13)", 5)])
        assign_sections(doc, [(0, "Chapter 2 Vectors", 5), (1, "2.2 Components", 5)])
        assert [b.number for b in doc.blocks[1:]] == ["2.12", "2.13"]

    def test_numbered_headings_used_without_bookmarks(self):
        doc = self._doc()
        assign_sections(doc, [])
        assert doc.blocks[2].section == "1.1 Fluids"


class TestChunks:
    def test_sections_are_not_mixed_and_equations_stay_whole(self):
        eq = Block("equation", "p = γh + p_0 (2.8)", 5, number="2.8",
                   latex=r"p=\gamma h+p_0", section="2.3 Fluid at Rest")
        blocks = [Block("text", "Intro sentence. " * 20, 4, section="2.2 Field"),
                  Block("text", "The pressure is given by the equation:", 5,
                        section="2.3 Fluid at Rest"), eq,
                  Block("text", "where h is the depth.", 5, section="2.3 Fluid at Rest")]
        out = build_chunks(blocks, 2000, 60, 0)
        assert [c.section for c in out] == ["2.2 Field", "2.3 Fluid at Rest"]
        assert r"$$p=\gamma h+p_0 \tag{2.8}$$" in out[1].content
        assert out[1].refs == ["eq:2.8"]
        child = next(t for t, _ in out[1].children if "γh" in t)
        assert "given by the equation" in child  # searched together with its introduction

    def test_front_matter_dropped_examples_and_problems_labelled(self):
        out = build_chunks([
            Block("text", "Dear reader, welcome to the book", 1, role="skip"),
            Block("heading", "EXAMPLE 1.7 Speed of Sound", 2, section="1.7"),
            Block("text", "GIVEN a jet flies at 550 mph.", 2, section="1.7"),
            Block("text", "1.12 Find the force on the gate.", 3, section="Problems",
                  role="problem"),
            Block("text", "133", 3, section="Problems", role="problem")])
        assert [c.refs for c in out] == [["example:1.7"], ["problem:1.12"]]
        assert "133" not in out[1].content

    def test_equation_moves_with_the_text_that_explains_it(self):
        blocks = [Block("text", "Earlier text. " * 20, 1),
                  Block("text", "The law can be written as:", 1),
                  Block("equation", "F = ma (1.1)", 1, number="1.1", latex="F=ma"),
                  Block("text", "where m is the mass. " + "More explanation here. " * 10, 2)]
        out = build_chunks(blocks, 350, 100, 0)
        last = out[-1].content
        assert "can be written as" in last and "F=ma" in last and "where m is" in last
        assert "F=ma" not in out[0].content

    def test_long_example_parts_belong_together(self):
        filler = "The flow is steady and the fluid does not compress. " * 6
        blocks = [Block("heading", "EXAMPLE 5.24 Fan Efficiency", 2, section="5.3"),
                  Block("text", "GIVEN a fan. " + filler, 2, section="5.3"),
                  Block("text", "SOLUTION " + filler, 2, section="5.3"),
                  Block("text", "So the efficiency is 0.752 (Ans)", 3, section="5.3"),
                  Block("text", "A new subject starts here. " * 12, 3, section="5.3")]
        out = build_chunks(blocks, 350, 100, 0)
        parts = [c for c in out if c.title]
        assert len(parts) >= 2
        assert all(c.refs == ["example:5.24"] for c in parts)
        assert "0.752" in parts[-1].content
        assert "new subject" in out[-1].content and not out[-1].title

    def test_appendix_example_is_an_example_and_can_be_looked_up(self):
        out = build_chunks([
            Block("text", "Earlier appendix text about grids. " * 4, 729, section="A.5"),
            Block("heading", "EXAMPLE A.1 Flow from a Tank", 729, section="A.5"),
            Block("text", "A viscous oil flows from a large, open tank. " * 4, 729,
                  section="A.5")])
        assert out[-1].title == "EXAMPLE A.1 Flow from a Tank"
        assert out[-1].refs == ["example:a.1"]
        # The question side uses the same key, so "Example A.1" finds it directly.
        assert find_refs("What does Example A.1 compute?") == ["example:a.1"]

    def test_small_leftovers_join_the_chunk_before(self):
        out = build_chunks([Block("text", "A long paragraph. " * 18, 1),
                            Block("text", "A short margin note.", 1)], 330, 100, 0)
        assert len(out) == 1 and "margin note" in out[0].content

    def test_letter_banner_is_not_a_table(self):
        banner = "| F | l | u | i | d | s | i | n | t | h | e | N | e | w | s |\n|---|---|"
        assert is_letter_banner(banner)
        assert not is_letter_banner("| x | y |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n| 5 | 6 |")


class TestChecking:
    """The vision model's answers are compared with the characters on the page."""

    def test_correct_equation_passes_and_wrong_number_fails(self):
        b = Block("equation", "ρ_{Hg} = (13.55)(1.94 slugs/ft^3) = 26.3 slugs/ft^3", 1)
        good = r"\rho_{\mathrm{Hg}}=(13.55)(1.94\,\mathrm{slugs/ft}^3)=26.3\,\mathrm{slugs/ft}^3"
        assert check_equation(good, b) > 0.95
        assert check_equation(good.replace("13.55", "18.22"), b) < check_equation(good, b)
        assert check_equation(r"E = mc^2", b) < 0.5
        assert check_equation(r"\frac{1}{2", b) == 0.0  # broken LaTeX

    def test_two_dimensional_layout_does_not_matter(self):
        b = Block("equation", "∂u ∂v τ_{xy} = τ_{yx} = μ( + ) (6.125d) ∂y ∂x", 1, number="6.125d")
        latex = (r"\tau_{xy}=\tau_{yx}=\mu\left(\frac{\partial u}{\partial y}"
                 r"+\frac{\partial v}{\partial x}\right)")
        assert check_equation(latex, b) == 1.0

    def test_tables(self):
        native = "Prefix 10^{9} giga 10^{6} mega 10^{3} kilo 10^{2} hecto"
        good = ("| F | P |\n|---|---|\n| 10^9 | giga |\n| 10^6 | mega |\n| 10^3 | kilo |\n"
                "| 10^2 | hecto |")
        assert check_table(good, native) == 1.0
        assert check_table(good.replace("10^9", "10^0").replace("10^6", "10^0"), native) < 0.9
        assert check_table("no table here", native) == 0.0

    def test_cleaning(self):
        assert clean_latex(" $$c = { \\sqrt { k R T } } \\qquad ( 1 . 2 0 )$$", "1.20") \
            == r"c ={\sqrt{k R T}}"
        assert clean_latex(r"$$p=\gamma h+p_0\tag{2.8}$$") == r"p=\gamma h+p_0"
        assert clean_latex("$$x = ( 1 3 . 5 5 )$$") == "x = (13.55)"  # a value, not a number
        assert clean_latex(r"a=b{\mathrm{(6.12\mathrm{d})}}", "6.12d") == "a=b"
        assert clean_latex(r"F=ma {\mathbf{13.1}}", "13.1") == "F=ma"
        assert clean_latex(r"y=v t{\mathrm{eq.~}}4.22", "4.22") == "y=v t"
        assert clean_latex(r"d p = g d y 14.9", "14.9") == "d p = g d y"
        assert clean_latex(r"v = 2.12", "2.12") == "v = 2.12"  # a result is never cut
        assert clean_table("Here it is:\n| a | $10^{3}$ |\n|---|---|\n| b | $\\mu$ |") == \
            "| a | 10^{3} |\n|---|---|\n| b | μ |"

    def test_printed_accent_wins(self):
        fixed = restore_accents(r"\dot{h}_2-\ddot{u}+\dot{m}", "h\u02c7_2 − u\u02c7 + ṁ")
        assert fixed == r"\check{h}_2-\check{u}+\dot{m}"  # the mass flow keeps its dot

    def test_runaway_output_detected(self):
        assert looks_runaway("| 0 | 0 | 0 |\n" * 100)
        assert not looks_runaway("A normal sentence about pressure. " * 3)


class TestPdfHandling:
    def _pdf(self, path, pages, crop=False):
        from pypdf import PdfWriter
        from pypdf.generic import RectangleObject

        w = PdfWriter()
        for _ in range(pages):
            p = w.add_blank_page(width=684, height=855)
            if crop:
                p.cropbox = RectangleObject([36, 36, 648, 819])
        with open(path, "wb") as f:
            w.write(f)

    def test_hidden_print_margin_is_trimmed(self, tmp_path):
        from pypdf import PdfReader

        src, out = tmp_path / "a.pdf", tmp_path / "b.pdf"
        self._pdf(src, 3, crop=True)
        write_page_range(str(src), 2, 3, str(out))
        page = PdfReader(str(out)).pages[0]
        assert pdf_page_count(str(out)) == 2
        assert [float(v) for v in page.mediabox] == [36, 36, 648, 819]

    def test_sideways_page_is_turned_upright(self, tmp_path):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        from src.retriever.native_text import build_lines, read_chars
        from src.retriever.parsing import straighten_sideways_pages

        w = PdfWriter()
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        text = "Mercury density 13600 and specific weight 133 in a wide table"
        for matrix in ("0 1 -1 0 300 100", "1 0 0 1 100 300"):  # sideways, then normal
            page = w.add_blank_page(width=600, height=800)
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf {matrix} Tm ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = w._add_object(stream)
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        path = tmp_path / "wide.pdf"
        with open(path, "wb") as f:
            w.write(f)
        assert straighten_sideways_pages(str(path)) == [1]
        for _, chars in read_chars(str(path)):
            assert [ln.text for ln in build_lines(chars)] == [text]

    def test_small_figures(self):
        assert is_small_figure((0, 0, 40, 36), 120)          # 83 px icon
        assert not is_small_figure((0, 0, 72, 54), 120)      # 150 px photo
        assert is_small_figure((0, 0, 400, 5), 120)          # rule
        assert not is_small_figure((0, 0, 5, 5), 0)          # filter disabled


class TestResumableParsing:
    def test_parts_saved_and_resumed(self, tmp_path):
        calls = []

        def fake_partition(pdf, min_image_side, first_page, last_page):
            calls.append((first_page, last_page))
            if first_page == 5 and len(calls) == 2:
                raise RuntimeError("crash mid-run")
            return ParsedDocument(blocks=[Block("text", f"text {first_page}", first_page)])

        work = tmp_path / "work"
        kwargs = dict(pages_per_chunk=4, total_pages=10, partition_fn=fake_partition,
                      outline=[(0, "1 Start", 1)])
        with pytest.raises(RuntimeError):
            partition_in_chunks("book.pdf", str(work), **kwargs)
        assert sorted(p.name for p in work.iterdir()) == ["pages_0001-0004.json"]

        progress = []
        doc = partition_in_chunks("book.pdf", str(work), on_chunk=progress.append, **kwargs)
        assert calls[2:] == [(5, 8), (9, 10)]  # resumed at the first unfinished part
        assert [p.resumed for p in progress] == [True, False, False]
        assert [b.page for b in doc.blocks] == [1, 5, 9]
        assert doc.blocks[-1].section == "1 Start"  # sections carry across parts

        calls.clear()
        partition_in_chunks("book.pdf", str(work), page_limit=6, **kwargs)
        assert calls == []

    def test_document_survives_json(self):
        doc = ParsedDocument(blocks=[Block("equation", "a=b", 1, number="1.1", b64="xx")],
                             images=[ParsedImage("img", 2, caption="FIGURE 1.1")])
        again = ParsedDocument.from_dict(json.loads(json.dumps(doc.to_dict())))
        assert again.blocks[0].number == "1.1" and again.images[0].caption == "FIGURE 1.1"


def png(w=200, h=100):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class TestEnricher:
    class FakeLLM:
        model = "fake"
        num_ctx = 8192

        def __init__(self, answers):
            self.answers = answers  # list of str | Exception, consumed in order
            self.calls = []

        def bind(self, **kwargs):
            outer = self

            class Bound:
                def invoke(self, prompt):
                    outer.calls.append((prompt, kwargs))
                    a = outer.answers.pop(0)
                    if isinstance(a, Exception):
                        raise a
                    return a
            return Bound()

    def _enricher(self, tmp_path, answers):
        from src.retriever.enrichment import Enricher
        from src.retriever.hybrid_retriever import CacheManager

        llm = self.FakeLLM(answers)
        return Enricher(CacheManager(str(tmp_path)), llm, llm, workers=1, retry_wait=0), llm

    def _eq(self, role=""):
        return Block("equation", "p = γh + p_0 (2.8)", 1, number="2.8", b64=png(), role=role)

    def test_verified_equation_is_kept_and_cached(self, tmp_path):
        e, llm = self._enricher(tmp_path, [r"$$p=\gamma h+p_0\tag{2.8}$$"])
        doc = ParsedDocument(blocks=[self._eq()])
        stats = e.run(doc)
        assert stats.equations_verified == 1 and doc.blocks[0].latex == r"p=\gamma h+p_0"
        again = ParsedDocument(blocks=[self._eq()])
        assert e.run(again).equations_verified == 1 and len(llm.calls) == 1  # from the cache

    def test_wrong_answer_retried_then_replaced_by_exact_characters(self, tmp_path):
        e, llm = self._enricher(tmp_path, [r"$$E=mc^2$$", r"$$E=mc^3$$"])
        doc = ParsedDocument(blocks=[self._eq()])
        stats = e.run(doc)
        assert len(llm.calls) == 2 and stats.equations_fallback == 1
        assert doc.blocks[0].latex == "" and doc.blocks[0].content == "p = γh + p_0 (2.8)"
        assert stats.low_scores[0]["number"] == "2.8"

    def test_server_crash_is_retried_and_reported(self, tmp_path):
        e, _ = self._enricher(tmp_path, [RuntimeError("cuda"), r"$$p=\gamma h+p_0$$"])
        assert e.run(ParsedDocument(blocks=[self._eq()])).failures == 0
        e, _ = self._enricher(tmp_path / "b", [RuntimeError("cuda"), RuntimeError("cuda")])
        assert e.run(ParsedDocument(blocks=[self._eq()])).failures == 1

    def test_homework_and_front_matter_are_skipped(self, tmp_path):
        e, llm = self._enricher(tmp_path, [])
        e.run(ParsedDocument(blocks=[self._eq("problem")],
                             images=[ParsedImage(png(), 1, role="skip")]))
        assert llm.calls == []
