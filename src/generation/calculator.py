"""A calculator step before the answer (program of thought).

Small models set up a worked calculation correctly and then get the arithmetic wrong
(75 x 11 = 930). With ``generation.answer_style: [calculator]`` the model first writes the
calculation as a few lines of Python-style assignments; they are worked out here, exactly,
and the results are given to the model with the sources when it writes the answer.

The lines are never run as Python. They are parsed and only numbers, names that earlier
lines assigned, + - * / ** %, and the maths functions below are allowed, so model-written
code cannot import, read files or loop.
"""

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from langchain_core.messages import HumanMessage

MAX_LINES = 40

FUNCTIONS: Dict[str, Callable] = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10,
    "radians": math.radians, "degrees": math.degrees, "abs": abs, "hypot": math.hypot,
    "min": min, "max": max, "round": lambda x, n=0: round(x, int(n)),
    # numpy spellings
    "arcsin": math.asin, "arccos": math.acos, "arctan": math.atan, "arctan2": math.atan2,
}
CONSTANTS = {"pi": math.pi, "e": math.e}
# Models often write math.sqrt or np.pi; the prefix is accepted and ignored.
MODULES = {"math", "np", "numpy"}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}

# Code decides when to ask (needs_calculation): offered a "no calculation needed" reply,
# qwen3.5:4b took it even for plain arithmetic questions.
INSTRUCTION = (
    "Before the answer, write the calculation that answers this question as Python "
    "assignments, one per line, inside one ```python block. Write only the code block.\n"
    "- Take the formula from the sources and every number from the question or the "
    "sources; convert to SI units first (75.000 cm -> 0.75000).\n"
    "- Use only + - * / ** ( ), names assigned above, pi, and sqrt, sin, cos, tan, asin, "
    "acos, atan, atan2, exp, log, log10, radians, degrees, abs, hypot. Angles are in "
    "radians: sin(radians(35)).\n"
    "- Do not define functions or lambdas; write each value out.\n"
    "- Name each result after what it is.\n"
    "Example:\n```python\nmass_kg = 2.0\nspeed_m_s = 3.0\n"
    "kinetic_energy_J = 0.5 * mass_kg * speed_m_s**2\n```\n\n"
    "Question: {question}"
)
_GIVEN_NUMBER = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")


def needs_calculation(question: str) -> bool:
    """The question gives at least two numbers (a worked problem, not 'What is Eq. 13.9?')."""
    q = re.sub(r"(?i)\b(?:equations?|eqs?\.?|examples?|figures?|figs?\.?|tables?|sections?|"
               r"chapters?|problems?|appendix)\s*[A-Z]?\d+(?:\.\d+)*[a-z]?", " ", question)
    return len(_GIVEN_NUMBER.findall(q)) >= 2


RESULTS_NOTE = (
    "\n\nCalculator results, worked out exactly from the calculation below. Use these "
    "numbers for any value you report instead of doing the arithmetic yourself; give them "
    "with units, to three significant figures (more only if the given values have more):"
    "\n{results}"
)


class CalculationError(ValueError):
    pass


@dataclass
class Line:
    name: str
    expression: str
    value: Optional[float] = None
    error: str = ""


def _eval(node: ast.AST, names: Dict[str, float]) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise CalculationError(f"unknown name {node.id}")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id in MODULES and node.attr in CONSTANTS:
        return CONSTANTS[node.attr]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left, names), _eval(node.right, names)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise CalculationError("exponent too large")
        return float(_BINARY[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand, names))
    if isinstance(node, ast.Call) and not node.keywords:
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                and f.value.id in MODULES:
            name = f.attr
        else:
            name = f.id if isinstance(f, ast.Name) else ""
        if name in FUNCTIONS:
            return float(FUNCTIONS[name](*(_eval(a, names) for a in node.args)))
    raise CalculationError(f"not allowed: {ast.dump(node)[:60]}")


def extract_code(reply: str) -> str:
    """The calculation lines of the model's reply."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S | re.I)
    if blocks:
        return "\n".join(blocks)
    # No fence: keep the lines that look like assignments.
    return "\n".join(line for line in reply.splitlines()
                     if re.match(r"\s*[A-Za-z_]\w*\s*=[^=]", line))


def run(code: str) -> List[Line]:
    """Work out each assignment in order. A line that fails is reported, not fatal."""
    names: Dict[str, float] = {}
    lines: List[Line] = []
    for raw in code.splitlines()[:MAX_LINES * 2]:
        text = raw.split("#", 1)[0].strip()
        if not text or text.startswith(("import ", "from ", "print(")):
            continue
        try:
            tree = ast.parse(text, mode="exec")
        except SyntaxError:
            continue
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign) \
                or len(tree.body[0].targets) != 1:
            continue
        target = tree.body[0].targets[0]
        targets = target.elts if isinstance(target, ast.Tuple) else [target]
        values = tree.body[0].value.elts if isinstance(tree.body[0].value, ast.Tuple) \
            else [tree.body[0].value]
        if len(targets) != len(values) or not all(isinstance(t, ast.Name) for t in targets):
            continue
        for t, v in zip(targets, values):
            line = Line(t.id, ast.get_source_segment(text, v) or ast.unparse(v))
            try:
                line.value = _eval(v, names)
                if math.isnan(line.value) or math.isinf(line.value):
                    raise CalculationError("not a finite number")
                names[t.id] = line.value
            except (CalculationError, ArithmeticError, ValueError, TypeError) as e:
                line.error = str(e) or type(e).__name__
            lines.append(line)
        if len(lines) >= MAX_LINES:
            break
    return lines


def format_value(v: float) -> str:
    return f"{v:.6g}"


def format_results(lines: List[Line]) -> str:
    out = []
    for line in lines:
        if line.value is None:
            out.append(f"{line.name} = {line.expression} = error ({line.error})")
        elif _GIVEN_NUMBER.fullmatch(line.expression.strip()):
            out.append(f"{line.name} = {line.expression}")  # a given value, as written
        else:
            out.append(f"{line.name} = {line.expression} = {format_value(line.value)}")
    return "\n".join(out)


def calculator_messages(messages: list, question: str) -> list:
    """The answer prompt's system message (same sources, so the model's prompt cache is
    reused) with the question replaced by the request for a calculation."""
    return list(messages[:-1]) + [HumanMessage(content=INSTRUCTION.format(question=question))]


def with_results(messages: list, lines: List[Line]) -> list:
    """The answer prompt with the calculator results added after the question."""
    if not any(line.value is not None for line in lines):
        return list(messages)
    last = messages[-1]
    note = RESULTS_NOTE.format(results=format_results(lines))
    return list(messages[:-1]) + [HumanMessage(content=f"{last.content}{note}")]
