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

    def test_powers_of_ten_and_units_are_numbers(self):
        # A key with a power of ten or a unit is rounded like a bare number.
        assert has_fact(r"$V = 7.94\,\mu\mathrm{V}$", ["7.9 μV"])
        assert has_fact("V = 7.94 × 10⁻⁶ V", ["7.9e-6"])
        assert has_fact(r"$F = 8.25 \times 10^{-8}\,\mathrm{N}$", ["8.25 × 10^-8"])
        assert not has_fact(r"$F = 8.24 \times 10^{-8}\,\mathrm{N}$", ["8.25 × 10^-8"])
        assert has_fact(r"emf $= 0.500\,\mathrm{V}$", ["0.50 V"])
        assert has_fact("W = 1.80 × 10^5 J", ["180 kJ"]) and has_fact("W = 180,000 J", ["180 kJ"])
        assert has_fact(r"$59.1^{\circ}\mathrm{C}$", ["59.1 °C"])
        assert has_fact("rho = 2.70 g/cm^3", ["2700 kg/m^3"])

    def test_prefixes_are_compared_by_value(self):
        assert has_fact("I = 37.7 mA", ["0.038 A"])
        assert has_fact(r"$7.94\,\mu\mathrm{V}$", ["7.9 × 10^-6"])  # key without a unit
        assert has_fact("C = 7.55 × 10^-7 F", ["0.755 μF"])
        assert has_fact("v = 0.454 mm/s", ["4.54 × 10^-4"])
        assert not has_fact("I = 0.50 A", ["0.50 V"])  # another unit
        assert not has_fact("d = 6.12 cm", ["6.02 cm"])

    def test_bare_power_of_ten(self):
        assert has_fact(r"on the order of $10^{8}\,\mathrm{m/s}$", ["10^8"])
        assert has_fact("about 10⁸ m/s", ["10^{8}"])
        assert not has_fact("108 m/s", ["10^8"])
        assert not has_fact(r"$3.00 \times 10^{8}$ m/s", ["108"])

    def test_no_match_inside_a_longer_number(self):
        assert not has_fact(r"W = $0.180\,\mathrm{kJ}$", ["180 kJ"])
        assert not has_fact(r"W = $0.180\,\mathrm{kJ}$", ["180 kj"])  # a unit as plain text
        assert not has_fact("W = 1180 kJ", ["180 kJ"])
        # Subscripts and exponents still sit next to digits in formula keys.
        assert has_fact(r"$E = \frac{1}{4\pi\varepsilon_0}\frac{2qz}{(z^2+d^2)}$", ["2qz"])
        assert has_fact(r"$C = 4\pi\varepsilon_0 R_1 \quad (8.4)$", ["4πε0R1"])

    def test_bare_key_matches_the_first_part_of_a_power_of_ten(self):
        # Writers often gave 1.004 and 10^-6 as two keys.
        assert has_fact(r"$1.004 \times 10^{-6}$ m^2/s", ["1.004"])
        assert has_fact(r"$\frac{\varepsilon / D}{3.7}$", ["3.7"])

    def test_the_stated_result_counts(self):
        keys = [["39.2"]]
        q = "Two blocks of 2.0 kg and 4.0 kg; what force moves them at constant speed?"
        # Right value only in the working, a different one stated: wrong.
        wrong = "The force must be **136 N**.\n\nWorking: f = 39.2 N, then ..."
        assert not has_fact(wrong, keys[0], keys, q)
        # ... or after a revision.
        assert not has_fact("F = 19.6 N.\n\nWait, F = 39.2 N.", keys[0], keys, q)
        # Result at the end, nothing else stated: right.
        right = "Using F = 2μmg [S1]:\n\nWith μ = 0.400 and g = 9.80 m/s²: F = 39.2 N."
        assert has_fact(right, keys[0], keys, q)
        # Values the question gives do not count as a different result.
        assert has_fact("The blocks of 2.0 kg and 4.0 kg need a force.\n\nF = 39.2 N",
                        keys[0], keys, q)
        # Another part's key is not a conflict either.
        two = [["5.17"], ["19.6"]]
        assert has_fact("The flowrates are 5.17 ft^3/s\n\nand later 19.6 ft^3/s.", two[1], two)

    def test_signs(self):
        assert has_fact("f = -2.4 N", ["2.4"])  # ignored when the key has none
        assert has_fact("V = −539.4 V", ["-539"])
        assert not has_fact("V = 539.4 V", ["-539"])  # the key asks for the minus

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