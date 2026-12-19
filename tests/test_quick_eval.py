"""Tests for the judge-free evaluation: fact matching must be strict but notation-blind."""

import json
from pathlib import Path

from src.evaluation.quick_eval import apply_settings, declined, has_fact, plain, summarise

QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions_book.json"


class TestFactMatching:
    def test_notation_does_not_matter(self):
        for text in (r"$$p = \gamma h + p_0 \tag{2.8}$$", "p = γh + p₀",
                     r"\(p = \gamma\, h + p_{0}\)"):
            assert has_fact(text, ["p=γh+p0"]), plain(text)
        assert has_fact(r"$$Q=\frac{\pi D^{4}\Delta p}{128\mu\ell}$$", ["πD4Δp/128μℓ"])
        assert has_fact(r"$$h_L = f\,\frac{\ell}{D}\frac{V^2}{2g}$$", ["fℓ/DV2/2g"])
        assert has_fact(r"$$\frac{\delta}{x}=\frac{5}{\sqrt{\mathrm{Re}_x}}$$", ["δ/x=5/√Rex"])
        assert has_fact(r"$$c=\sqrt{kRT}$$", ["√kRT"])
        assert has_fact(r"$\vec{F} = -k\Delta\vec{x}$", ["-kΔx"])

    def test_wrong_symbols_and_numbers_are_caught(self):
        assert not has_fact(r"$p_1 = \gamma h + p_h$", ["p1=γh+p2", "p1=p2+γh"])
        assert not has_fact("The roughness is 0.015 mm", ["0.15"])
        assert not has_fact("n = 0.0125", ["0.012"])
        assert has_fact("The value is 0.15 mm.", ["0.15"])
        assert has_fact("Re > 4000.", ["4000"])

    def test_numbers_that_round_to_the_key(self):
        # The book rounds 441 N and 294 N to two figures; a 4-figure value is the same result.
        assert has_fact("f = 441 N", ["440"]) and has_fact("f = 294 N", ["290"])
        assert has_fact("g = 9.8281 m/s^2", ["9.83"])
        assert has_fact(r"$v = 106.3\,\mathrm{km/h}$", ["106"])
        assert has_fact(r"$R_x = 12.\overline{7}$ cm", ["12.7"])
        assert has_fact(r"$U = 108{,}000$ J", ["108,000"])
        # ... but a different result is still wrong.
        assert not has_fact("g = 9.800 m/s^2", ["9.83"])
        assert not has_fact("T = 3935 N", ["3930"])
        assert not has_fact("T = 3.47 m/s^2", ["3.44"])
        assert not has_fact("about 105 km/h", ["100"])  # one figure and zeros: exact
        assert not has_fact("v = 1060 km/h", ["106"])
        # Source ids and subscripts are labels, not values.
        assert not has_fact("Figure 3.14 [S1] shows the shapes.", ["1.0"])
        assert not has_fact("T = 0.500 s [S5]", ["5.0"]) and not has_fact("v_4 = 2 m/s", ["4"])
        assert has_fact(r"1 psi \approx6894.76 Pa", ["6895"])

    def test_number_lists_with_any_spacing(self):
        assert has_fact(r"$f_n = n\frac{v}{4L}, \ n = 1 , 3 , 5 , \ldots$", ["1, 3, 5"])
        assert has_fact("n = 1,3,5,...", ["1, 3, 5"])
        assert not has_fact("n = 1, 2, 3, ...", ["1, 3, 5"])

    def test_declined(self):
        assert declined("I couldn't find this in the document.")
        assert declined("The sources do not mention the Rossby number.")
        assert not declined("The flow is steady, so the three lines are identical.")


def test_settings_override():
    cfg = apply_settings({"retrieval": {"rerank_top_k": 5}},
                         ["retrieval.rerank_top_k=3", "retrieval.trim_passages=true"])
    assert cfg["retrieval"] == {"rerank_top_k": 3, "trim_passages": True}


def test_summary_counts():
    qs = [{"relevant_pages": [1]}, {"relevant_pages": [], "unanswerable": True}]
    base = dict(type="t", page_hit=True, first_hit=True, context_chars=1, images=0,
                retrieval_s=1, answer_s=1)
    rows = [{**base, "facts": [True, False], "declined": False, "ok": False},
            {**base, "facts": [], "declined": True, "ok": True, "page_hit": None}]
    s = summarise(rows, qs)
    assert s["correct"] == 0 and s["facts"] == 0.5 and s["declined_unanswerable"] == 1.0


def test_reference_answers_satisfy_their_own_facts():
    """Guards against typos in the question file."""
    for q in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        if q.get("unanswerable"):
            assert q["relevant_pages"] == []
            continue
        assert q["relevant_pages"] and q["key_facts"], q["question"]
