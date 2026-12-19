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
