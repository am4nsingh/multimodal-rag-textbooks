"""The calculator step: model-written lines are worked out exactly, and nothing else runs."""

import math

from langchain_core.messages import HumanMessage, SystemMessage

from src.generation import calculator
from src.generation.qa import MultimodalQAChain, PreparedAnswer, make_qa_prompt


def values(code):
    return {line.name: line.value for line in calculator.run(code)}


def test_arithmetic_and_functions():
    v = values("m = 75.0\na = 1.20\ng = 9.80\nscale_N = m * (g + a)\n"
               "v = sqrt(80.0**2 + 70.0**2)\ntheta = degrees(atan(70.0 / 80.0))")
    assert v["scale_N"] == 825.0
    assert round(v["v"], 1) == 106.3 and round(v["theta"], 1) == 41.2
    assert math.isclose(values("g = 4 * pi**2 * 0.75 / 1.7357**2")["g"], 9.8281, rel_tol=1e-4)
    assert values("Fx, Fy = 3.0, 4.0\nF = hypot(Fx, Fy)")["F"] == 5.0
    v = values("a = math.sqrt(16.0)\nb = np.pi\nc = round(2.346, 2)\nd = np.arctan2(1, 1)")
    assert v["a"] == 4.0 and v["b"] == math.pi and v["c"] == 2.35 and v["d"] == math.pi / 4
    assert values("x = os.system(1)")["x"] is None  # only the maths modules


def test_nothing_but_arithmetic_runs():
    lines = calculator.run("import os\nx = __import__('os').system('echo hi')\n"
                           "y = open('f').read()\nz = (1).__class__\nw = 2 ** 100000\n"
                           "u = 1 / 0\nok = 2 + 2")
    got = {line.name: line for line in lines}
    assert got["ok"].value == 4.0
    for name in ("x", "y", "w", "u"):
        assert got[name].value is None and got[name].error
    assert "z" not in got or got["z"].value is None


def test_failed_line_does_not_stop_the_rest():
    v = values("a = unknown * 2\nb = 3 * 3\nc = a + 1\nd = b + 1")
    assert v["a"] is None and v["c"] is None and v["d"] == 10.0


def test_extract_code():
    assert calculator.extract_code("NONE") == ""
    assert calculator.needs_calculation("A 75.0-kg man ... accelerates at 1.20 m/s². Scale reading?")
    assert not calculator.needs_calculation("What is Equation 13.9 [S1] in Section 13.4?")
    assert calculator.extract_code("Sure.\n```python\nx = 1\n```\n") == "x = 1\n"
    assert calculator.extract_code("x = 2\ny = x * 3\nThe answer is y.") == "x = 2\ny = x * 3"


class FakeLLM:
    """Returns a calculation for the calculator request and records the answer prompt."""

    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return "```python\nscale_N = 75.0 * (9.80 + 1.20)\n```"

    def stream(self, messages):
        self.prompts.append(messages)
        yield "The scale reads 825 N [S1]."


def test_chain_adds_results_to_the_answer_prompt():
    llm = FakeLLM()
    chain = MultimodalQAChain(retriever=None, text_llm=llm, answer_style=["calculator"])
    prompt = make_qa_prompt()
    q = "A 75.0-kg man is in an elevator accelerating up at 1.20 m/s². What does the scale read?"
    messages = prompt.format_messages(question=q, context="[S1] an elevator example",
                                      chat_history=[])
    prep = PreparedAnswer(question=q, standalone_question="",
                          docs=["doc"], context="", images=[], sources=[], messages=messages)
    assert chain.generate(prep) == "The scale reads 825 N [S1]."
    calc_prompt, answer_prompt = llm.prompts
    assert calc_prompt[0] == messages[0]  # same sources first, so the prompt cache is reused
    assert "Before the answer, write the calculation" in calc_prompt[-1].content
    assert "scale_N = 75.0 * (9.80 + 1.20) = 825" in answer_prompt[-1].content
    assert prep.calculation == "scale_N = 75.0 * (9.80 + 1.20) = 825"
    # the prompt rules are unchanged by the calculator step
    assert make_qa_prompt(["calculator"]).messages[0].prompt.template == \
        prompt.messages[0].prompt.template


def test_no_calculation_leaves_the_prompt_alone():
    msgs = [SystemMessage(content="s"), HumanMessage(content="q")]
    assert calculator.with_results(msgs, calculator.run("")) == msgs


def test_no_numbers_no_calculator_call():
    llm = FakeLLM()
    chain = MultimodalQAChain(retriever=None, text_llm=llm, answer_style=["calculator"])
    messages = make_qa_prompt().format_messages(question="What is Newton's first law?",
                                                context="[S1] text", chat_history=[])
    prep = PreparedAnswer(question="What is Newton's first law?", standalone_question="",
                          docs=["doc"], context="", images=[], sources=[], messages=messages)
    chain.generate(prep)
    assert len(llm.prompts) == 1 and prep.calculation == ""


def test_given_values_are_not_repeated():
    text = calculator.format_results(calculator.run("m = 75.0\nw = m * 9.80"))
    assert text == "m = 75.0\nw = m * 9.80 = 735"


def test_unit_names_convert_to_si():
    v = values("power_W = 3.00 * kW\nwork_J = power_W * 60\nq_C = 2.5 * nC\n"
               "M_kg_mol = 63.5 * gram\nV_m3 = 2.0 * cm3\nf_Hz = 2.45 * GHz")
    assert v["work_J"] == 180000.0 and math.isclose(v["q_C"], 2.5e-9)
    assert math.isclose(v["M_kg_mol"], 0.0635) and math.isclose(v["V_m3"], 2e-6)
    assert v["f_Hz"] == 2.45e9
    # The calculation's own names win: g is gravity, mA a mass.
    v = values("g = 9.8\nmA = 2.0\nw = mA * g")
    assert v["w"] == 2.0 * 9.8


def unit_flags(code):
    return [p.split("uses ")[1].split(",")[0]
            for p in calculator.unit_problems(calculator.run(code))]


def test_unconverted_units_are_reported():
    # Each of these gives a wrong number.
    assert unit_flags("power_kw = 3.00\ntime_s = 60.0\nwork_J = power_kw * time_s") == \
        ["power_kw"]
    assert unit_flags("V_cm3 = 5\nV_m3 = V_cm3 / 1000.0") == ["V_cm3"]
    assert unit_flags("d_cm = 75.0\narea_m2 = d_cm**2") == ["d_cm"]
    assert unit_flags("k = 8.99e9\nq_nC = 2.5\nQ_nC = 3\nr_cm = 2\n"
                      "U = k * q_nC * Q_nC / (r_cm / 100.0)") == ["q_nC"]
    assert unit_flags("rho_kg_m3 = 8960\nM_g_mol = 63.5\nNA = 6.02e23\n"
                      "n = rho_kg_m3 / M_g_mol * NA") == ["M_g_mol"]
    assert unit_flags("theta_deg = 30\nv0 = 2\nx = v0 * sin(theta_deg)") == ["theta_deg"]
    assert unit_flags("work_J = 5\nheat_kJ = 2\ntotal_J = work_J + heat_kJ") == ["heat_kJ"]
    # ... and a result that stayed in cm is still in cm later.
    assert unit_flags("a_cm = 3\nb_cm = 4\nd = hypot(a_cm, b_cm)\nF_N = 2.0 * d") == ["d"]
    note = calculator.unit_problems(calculator.run("power_kw = 3.0\nwork_J = power_kw * 60"))[0]
    assert "`work_J = power_kw * 60`" in note and "kW" in note and "power_SI = 3 * kW" in note


def test_converted_units_are_not_reported():
    for code in [
        "power_W = 3.00 * kW\nwork_J = power_W * 60",
        "power_kw = 3.00\nwork_J = power_kw * 1000 * 60",
        "d_cm = 75.0\nd_m = d_cm / 100\narea = (d_cm / 100)**2\nA2 = d_cm**2 * 1e-4",
        "a_cm = 1\nb_cm = 2\ntotal_cm = a_cm + b_cm\nh = hypot(a_cm, b_cm)\ny1 = a_cm",
        "mass_g = 10\nM_g_mol = 63.5\nn_mol = mass_g / M_g_mol",
        "theta_deg = 30\nx = sin(radians(theta_deg))\ny = cos(theta_deg * pi / 180)\n"
        "z = math.radians(theta_deg)",
        "q_nC = 2.5\nq_C = q_nC * nC\nG = 8.99e9 * (q_nC * 1e-9)**2",
        "k_N_per_cm = 5\nx_1_cm = 3\nU = 0.5 * k_N_per_cm * x_1_cm**2 / 100.0",
        "w_rpm = 300\nw0_rpm = 0\nt_s = 5\na = (w_rpm - w0_rpm) / 60.0 / t_s * 2 * pi",
        "I_A = 20\narea_mm2 = 3.3\nJ = I_A / (area_mm2 * 1e-6)",
        "N = 1000\nprobability_over_225_cm = 0.01\nn = N * probability_over_225_cm",
        "t_minutes = 1.0\nt_seconds = t_minutes * 60.0",
        "F_g = 9.8\nm_kg = 2\nx = F_g * m_kg",  # F_g is gravity, not grams
        "rho_kg_m3 = 8960\nrho_g_m3 = rho_kg_m3 * 1000\nM_g_mol = 63.5\nn = rho_g_m3 / M_g_mol",
        # Results that stay in one unit carry it: hypotenuse is in cm, x2 in km.
        "a_cm = 3\nb_cm = 4\nhypotenuse = hypot(a_cm, b_cm)\nangle = atan(a_cm / hypotenuse)",
        "r_km = 6770\ntheta_deg = 30\nx2 = r_km * cos(radians(theta_deg))",
        "m_c_kg = 2400\nm_n_kg = 1400\nv_km_hr = 30\nv0_km_hr = (1 + m_c_kg / m_n_kg) * v_km_hr",
    ]:
        assert unit_flags(code) == [], code


class ScriptedLLM:
    """Replies in order to whole-reply calls (invoke); streams a fixed first answer."""

    def __init__(self, replies, answer):
        self.replies, self.answer, self.prompts = list(replies), answer, []

    def invoke(self, messages):
        self.prompts.append(messages)
        return self.replies.pop(0)

    def stream(self, messages):
        self.prompts.append(messages)
        yield self.answer


def lawn_mower_prep():
    q = ("A lawn mower has an efficiency of 25.0% and an average power of 3.00 kW. "
         "What work does it deliver in one minute?")
    messages = make_qa_prompt().format_messages(question=q, context="[S1] example",
                                                chat_history=[])
    return PreparedAnswer(question=q, standalone_question="", docs=["doc"], context="",
                          images=[], sources=[], messages=messages)


def test_unit_problem_gets_one_retry():
    llm = ScriptedLLM(["```python\npower_kw = 3.00\nwork_J = power_kw * 60\n```",
                       "```python\npower_W = 3.00 * kW\nwork_J = power_W * 60\n```"],
                      answer="The work is 180 kJ [S1].")
    chain = MultimodalQAChain(retriever=None, text_llm=llm, answer_style=["calculator"])
    prep = lawn_mower_prep()
    assert chain.generate(prep) == "The work is 180 kJ [S1]."
    retry = llm.prompts[1]
    assert "power_kw" in retry[-1].content and "Write the whole calculation again" in \
        retry[-1].content and retry[-2].content.startswith("```python\npower_kw")
    assert "work_J = power_W * 60 = 180000" in prep.calculation
    assert prep.steps == ["unit retry (1)", "retry used"]


def test_retry_that_is_no_better_is_not_used():
    bad = "```python\npower_kw = 3.00\nwork_J = power_kw * 60\n```"
    llm = ScriptedLLM([bad, bad], answer="The work is 180 J [S1].")
    chain = MultimodalQAChain(retriever=None, text_llm=llm, answer_style=["calculator"])
    prep = lawn_mower_prep()
    chain.generate(prep)
    assert prep.steps == ["unit retry (1)"] and "work_J = power_kw * 60 = 180" in \
        prep.calculation


def test_answer_without_the_result_is_written_again():
    llm = ScriptedLLM(["```python\npower_W = 3.00 * kW\nwork_J = power_W * 60\n```",
                       "The work is 1.80 × 10^5 J [S1]."],
                      answer="The work is 45 J [S1].")
    chain = MultimodalQAChain(retriever=None, text_llm=llm, answer_style=["calculator"])
    prep = lawn_mower_prep()
    assert chain.generate(prep) == "The work is 1.80 × 10^5 J [S1]."
    rewrite = llm.prompts[-1]
    assert rewrite[-2].content == "The work is 45 J [S1]."
    assert "work_J = 180000" in rewrite[-1].content and "power_W" not in rewrite[-1].content
    assert prep.steps == ["answer rewritten"]


def test_answer_with_the_result_is_kept():
    for answer in ["The work is 180 kJ [S1].", "W = 1.8e5 J", "about 180,000 J"]:
        llm = ScriptedLLM(["```python\npower_W = 3.00 * kW\nwork_J = power_W * 60\n```"],
                          answer=answer)
        chain = MultimodalQAChain(retriever=None, text_llm=llm, answer_style=["calculator"])
        prep = lawn_mower_prep()
        assert chain.generate(prep) == answer and prep.steps == [], answer


def test_final_values_are_the_results():
    lines = calculator.run("efficiency = 0.250\npower_W = 3.00 * kW\nt_s = 60\n"
                           "work_J = power_W * t_s\nheat_in_J = work_J / efficiency\n"
                           "heat_out_J = heat_in_J - work_J")
    assert [x.name for x in calculator.final_values(lines)] == ["heat_out_J"]
    assert calculator.states_any("It discharges 540 kJ.", calculator.final_values(lines))
    assert not calculator.states_any("It discharges 0.540 kJ.", calculator.final_values(lines))
