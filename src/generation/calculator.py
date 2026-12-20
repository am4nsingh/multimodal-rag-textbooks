"""A calculator step before the answer (program of thought).

Small models set up a worked calculation correctly and then get the arithmetic wrong
(75 x 11 = 930). With ``generation.answer_style: [calculator]`` the model first writes the
calculation as a few lines of Python-style assignments; they are worked out here, exactly,
and the results are given to the model with the sources when it writes the answer.

The lines are never run as Python. They are parsed and only numbers, names that earlier
lines assigned, + - * / ** %, and the maths functions below are allowed, so model-written
code cannot import, read files or loop.

Given values are written with their unit (``power_W = 3.00 * kW``), and the unit names below
turn them into SI units; a value whose name says it is not in SI units (``power_kw``) and
that a later line uses without converting is reported, so the model can write the
calculation again (``unit_problems``).
"""

import ast
import itertools
import math
import operator
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage

from src.quantities import quantities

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
_EV = 1.602176634e-19
# Unit names for given values: power_W = 3.00 * kW. Only prefixed and non-SI units; the SI
# ones (m, s, C, ...) would clash with the model's own names. Grams are "gram": g stays free
# for gravity. A name the calculation assigns itself wins over a unit name.
UNITS: Dict[str, float] = {
    "kW": 1e3, "MW": 1e6, "mW": 1e-3, "kJ": 1e3, "MJ": 1e6, "mJ": 1e-3, "kWh": 3.6e6,
    "eV": _EV, "keV": 1e3 * _EV, "MeV": 1e6 * _EV, "cal": 4.184, "kcal": 4184.0,
    "pC": 1e-12, "nC": 1e-9, "uC": 1e-6, "μC": 1e-6, "mC": 1e-3,
    "uA": 1e-6, "μA": 1e-6, "mA": 1e-3, "kA": 1e3, "mV": 1e-3, "kV": 1e3, "MV": 1e6,
    "pm": 1e-12, "nm": 1e-9, "um": 1e-6, "μm": 1e-6, "mm": 1e-3, "cm": 1e-2, "km": 1e3,
    "mm2": 1e-6, "cm2": 1e-4, "km2": 1e6, "mm3": 1e-9, "cm3": 1e-6, "liter": 1e-3,
    "litre": 1e-3, "mL": 1e-6,
    "gram": 1e-3, "grams": 1e-3, "mg": 1e-6, "tonne": 1e3,
    "ns": 1e-9, "us": 1e-6, "μs": 1e-6, "ms": 1e-3, "minute": 60.0, "hour": 3600.0,
    "day": 86400.0, "year": 3.156e7,
    "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "rpm": 2 * math.pi / 60,
    "kPa": 1e3, "MPa": 1e6, "GPa": 1e9, "atm": 101325.0, "kN": 1e3,
    "pF": 1e-12, "nF": 1e-9, "uF": 1e-6, "μF": 1e-6, "mF": 1e-3,
    "uH": 1e-6, "μH": 1e-6, "mH": 1e-3, "uT": 1e-6, "μT": 1e-6, "mT": 1e-3, "gauss": 1e-4,
    "kOhm": 1e3, "kohm": 1e3, "MOhm": 1e6, "Mohm": 1e6, "km_h": 1 / 3.6,
}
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
    "sources. Write each given value times its unit name and the code converts it to SI "
    "units: power_W = 3.00 * kW, d_m = 75.0 * cm, q_C = 2.5 * nC, M_kg_mol = 63.5 * gram. "
    "Unit names: kW MW kJ MJ kWh eV keV MeV nC uC pC mA uA mV kV nm um mm cm km cm2 cm3 "
    "mm2 liter mL gram mg ns us ms minute hour kHz MHz GHz kPa MPa GPa atm kN pF nF uF mH "
    "mT uT kOhm (g is not grams: write gram).\n"
    "- Use only + - * / ** ( ), names assigned above, unit names, pi, and sqrt, sin, cos, tan, asin, "
    "acos, atan, atan2, exp, log, log10, radians, degrees, abs, hypot. Angles are in "
    "radians: sin(radians(35)).\n"
    "- Do not define functions or lambdas; write each value out.\n"
    "- Name each result after what it is.\n"
    "Example:\n```python\nmass_kg = 200.0 * gram\nspeed_m_s = 3.0\n"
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
        if node.id in UNITS:
            return UNITS[node.id]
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


RETRY_NOTE = (
    "Some lines use a value that is not in SI units without converting it:\n{problems}\n"
    "Write the whole calculation again, in one ```python block, with each given value times "
    "its unit name."
)
REWRITE_NOTE = (
    "Your answer does not state the calculator's results. Write the whole answer again and "
    "state these values as the result, with units, to three significant figures (more only "
    "if the given values have more):\n{results}"
)


def retry_messages(messages: list, reply: str, problems: List[str]) -> list:
    """The calculation request again, with the model's first reply and what was wrong."""
    return list(messages) + [AIMessage(content=reply), HumanMessage(
        content=RETRY_NOTE.format(problems="\n".join(f"- {p}" for p in problems)))]


def final_values(lines: List[Line]) -> List[Line]:
    """The calculation's results: worked-out lines that no later line uses (not the given
    values, not the steps in between)."""
    out = []
    for i, line in enumerate(lines):
        if line.value is None:
            continue
        try:
            used = {n.id for n in ast.walk(ast.parse(line.expression, mode="eval"))
                    if isinstance(n, ast.Name)}
        except SyntaxError:
            continue
        if not used - set(UNITS) - set(CONSTANTS):
            continue  # a given value, such as 3.00 * kW
        later = " ".join(x.expression for x in lines[i + 1:])
        if not re.search(rf"(?<![\w.]){re.escape(line.name)}(?!\w)", later):
            out.append(line)
    return out


def states_any(answer: str, lines: List[Line]) -> bool:
    """Does the answer give any of these values, as written or with a prefixed unit
    (0.180 kJ for 180 J), to the precision it writes or within half a percent?"""
    for q in quantities(answer):
        for written in [q.value] + ([q.value * q.unit[0]] if q.unit else []):
            for line in lines:
                v = abs(line.value)
                if abs(written - v) * 2 <= q.rounding * (1 + 1e-9) or \
                        abs(written - v) <= 0.005 * v:
                    return True
    return False


def rewrite_messages(messages: list, answer: str, lines: List[Line]) -> list:
    """The answer prompt again, with the first answer and the results it must state. The
    model writes the new answer; code never edits it."""
    results = "\n".join(f"{line.name} = {format_value(line.value)}" for line in lines)
    return list(messages) + [AIMessage(content=answer),
                             HumanMessage(content=REWRITE_NOTE.format(results=results))]


def with_results(messages: list, lines: List[Line]) -> list:
    """The answer prompt with the calculator results added after the question."""
    if not any(line.value is not None for line in lines):
        return list(messages)
    last = messages[-1]
    note = RESULTS_NOTE.format(results=format_results(lines))
    return list(messages[:-1]) + [HumanMessage(content=f"{last.content}{note}")]


# Name endings that say a value is not in SI units (power_kw, d_cm, M_g_mol), with the
# factor to SI. Endings that are also common symbols (h, L, mv) are left out.
_SUFFIXES: Dict[str, float] = {
    **{k.lower(): v for k, v in UNITS.items() if k not in ("mV", "mF", "ms", "us", "mm")},
    "mV": 1e-3, "ms": 1e-3, "us": 1e-6, "mm": 1e-3, "kj": 1e3, "kw": 1e3,
    "g": 1e-3, "g_mol": 1e-3, "g_cm3": 1e3, "g_m3": 1e-3, "g_l": 1.0, "kg_cm3": 1e6,
    "min": 60.0, "mins": 60.0, "minutes": 60.0, "hr": 3600.0, "hours": 3600.0,
    "deg": math.pi / 180, "degrees": math.pi / 180,
    "km_hr": 1 / 3.6, "km_per_h": 1 / 3.6, "km_per_hr": 1 / 3.6, "mph": 0.44704,
}
_SHOWN = {"g": "g", "g_mol": "g/mol", "g_cm3": "g/cm³", "g_m3": "g/m³", "g_l": "g/L",
          "kg_cm3": "kg/cm³", "min": "minutes", "mins": "minutes", "minutes": "minutes",
          "hr": "hours", "hours": "hours", "deg": "degrees", "degrees": "degrees"}
_TRIG = {"sin", "cos", "tan"}
_LABEL = {"over", "under", "above", "below", "than", "at", "within"}  # probability_over_225_cm
_TO_RADIANS = {"radians", "deg2rad"}


def non_si_suffix(name: str) -> Optional[str]:
    """The ending of a name that says its value is not in SI units, if any: power_kw -> kw.
    F_g, a_g (gravity) and probability_over_225_cm (a label) have none."""
    parts = name.split("_")
    for n in (2, 1):  # g_mol before g
        if len(parts) > n:
            end = "_".join(parts[-n:])
            key = end if end in _SUFFIXES else end.lower() if end.lower() in _SUFFIXES else None
            if key is None:
                continue
            before = parts[-n - 1]
            if key == "g" and len(before) == 1 and before != "m":
                return None
            if before.isdigit() and len(parts) > n + 1 and parts[-n - 2].lower() in _LABEL:
                return None
            return key
    return None


# A result named like this says it is in SI units (work_J, area_m2, n_atoms_m3).
_SI_ENDINGS = {"m", "m2", "m3", "s", "s2", "kg", "J", "j", "W", "w", "N", "C", "V", "A", "Hz",
               "Pa", "F", "H", "T", "K", "Ohm", "ohm", "rad", "SI", "si"}


def _names(node: ast.AST) -> List[str]:
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]


def _function(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        f = node.func
        return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) \
            else ""
    return ""


def _factors(node: ast.AST, up: bool = True):
    """The factors of a product or quotient: (node, power), division as a negative power."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        yield from _factors(node.left, up)
        yield from _factors(node.right, up if isinstance(node.op, ast.Mult) else not up)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) \
            and isinstance(node.right, ast.Constant) and isinstance(node.left, ast.Name):
        yield node.left, float(node.right.value) * (1 if up else -1)
    else:
        yield node, 1.0 if up else -1.0


def _is_product(node: ast.AST) -> bool:
    return isinstance(node, ast.BinOp) and (isinstance(node.op, (ast.Mult, ast.Div)) or (
        isinstance(node.op, ast.Pow) and isinstance(node.left, ast.Name)
        and isinstance(node.right, ast.Constant)))


def _is_sum(node: ast.AST) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) \
        or isinstance(node, ast.UnaryOp) or _function(node) in ("abs", "hypot", "min", "max")


class _UnitCheck:
    """Follows the calculation line by line. A value's unit comes from its name (d_cm), or
    from the line that made it when that line stayed in one non-SI unit
    (hypotenuse = hypot(a_cm, b_cm) is in cm)."""

    def __init__(self):
        self.values: Dict[str, float] = {}
        self.inherited: Dict[str, str] = {}
        self.unknown: set = set()  # x1 = 0.0: a plain number, unit not said

    def suffix(self, name: str) -> Optional[str]:
        if name not in self.values:
            return None
        return non_si_suffix(name) or self.inherited.get(name)

    def factor(self, name: str) -> float:
        suffix = self.suffix(name)
        if name in self.inherited:
            return _SUFFIXES[suffix]
        parts, n = name.split("_"), len(suffix.split("_"))
        per = len(parts) > n + 1 and parts[-n - 1] == "per"
        return 1 / _SUFFIXES[suffix] if per else _SUFFIXES[suffix]

    def unit_of_sum(self, node: ast.AST) -> Optional[str]:
        """For a sum, difference or copy of values in one non-SI unit, one of them."""
        names = [n for n in _names(node) if n in self.values]
        suffixes = {self.suffix(n) for n in names}
        return names[0] if names and len(suffixes) == 1 and None not in suffixes else None

    def product(self, chain):
        """(first unconverted name or None, does the product hold another physical value).
        The non-SI names need a conversion factor, and some of the product's plain numbers
        (or unit names, pi, or names like cm_to_m) must give it."""
        needed, constants, culprits, physical = 1.0, [], [], False
        for node, power in chain:
            name = node.id if isinstance(node, ast.Name) and node.id in self.values else None
            if name is None and _is_sum(node):
                name = self.unit_of_sum(node)
            if name and self.suffix(name):
                needed *= self.factor(name) ** power
                culprits.append(name)
            elif not any(n in self.values for n in _names(node)):
                try:
                    constants.append(_eval(node, {}) ** power)
                except (CalculationError, ArithmeticError, ValueError, TypeError):
                    pass
            elif name and re.search(r"(?i)to_|conv|factor", name):
                constants.append(self.values[name] ** power)
            elif _function(node) not in _TRIG | {"exp", "log", "log10", "ln", "sqrt"}:
                physical = True
        if not culprits or math.isclose(needed, 1.0, rel_tol=1e-3):
            return None, physical
        for k in range(min(len(constants), 6) + 1):
            for subset in itertools.combinations(constants[:6], k):
                if math.isclose(math.prod(subset), needed, rel_tol=1e-3):
                    return None, physical
        return culprits[0], physical

    def problem(self, node: ast.AST, claims_si: bool) -> Optional[str]:
        """The first value this expression uses without converting it, or None."""
        if _function(node) in _TO_RADIANS:
            return None
        if _function(node) in _TRIG:
            for arg in node.args:
                name = arg.id if isinstance(arg, ast.Name) else \
                    self.unit_of_sum(arg) if _is_sum(arg) else None
                if self.suffix(name or "") in ("deg", "degrees"):
                    return name
        if _is_product(node):
            chain = list(_factors(node))
            culprit, physical = self.product(chain)
            if culprit and (physical or claims_si):
                return culprit
            return next((p for n, _ in chain if not isinstance(n, ast.Name)
                         for p in [self.problem(n, False)] if p), None)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            names = [n for n in _names(node) if n in self.values and n not in self.unknown]
            suffixes = {self.suffix(n) for n in names}
            if len(suffixes) > 1 and suffixes - {None} and not any(
                    _is_product(x) for x in (node.left, node.right)):
                return next(n for n in names if self.suffix(n))
        return next((p for c in ast.iter_child_nodes(node)
                     for p in [self.problem(c, claims_si and _is_sum(node))] if p), None)

    def stays_in(self, node: ast.AST) -> Optional[str]:
        """The non-SI unit a line's result is still in, if it never converted: a copy, a sum
        in one unit, or a product with no conversion (r_km * cos(theta))."""
        if isinstance(node, ast.Name) or _is_sum(node):
            name = self.unit_of_sum(node)
            return self.suffix(name) if name else None
        if _is_product(node):
            chain = list(_factors(node))
            culprit, _ = self.product(chain)
            units = {self.suffix(n.id) for n, _ in chain if isinstance(n, ast.Name)} - {None}
            return self.suffix(culprit) if culprit and len(units) == 1 else None
        return None


def unit_problems(lines: List[Line]) -> List[str]:
    """Lines that use a value in non-SI units (its name ends in kw, cm, nC, g_mol ...)
    without converting it, as notes for the model. An unconverted value counts when it is
    multiplied with another physical value (power_kw * time_s), added to one in another
    unit, put into sin or cos as degrees, or when the line's own name says SI (area_m2).
    Fine: power_kw * 1000, d_cm / 100, mass_g / M_g_mol, x_cm * cm, radians(angle_deg),
    sums that stay in one unit (total_cm = a_cm + b_cm). Lines that failed are left to the
    error report."""
    check, problems = _UnitCheck(), []
    for line in lines:
        if line.value is None:
            continue
        try:
            tree = ast.parse(line.expression, mode="eval").body
        except SyntaxError:
            continue
        own = non_si_suffix(line.name)
        claims_si = line.name.split("_")[-1] in _SI_ENDINGS and "_" in line.name
        culprit = None if own and own == check.stays_in(tree) else \
            check.problem(tree, claims_si)
        if culprit:
            suffix = check.suffix(culprit)
            shown = _SHOWN.get(suffix) or _unit_name(suffix)
            stem = culprit[: -len(suffix)].rstrip("_") if culprit.endswith(suffix) else culprit
            fix = (f"use radians({culprit})" if suffix in ("deg", "degrees") else
                   f"write it in SI units with its unit name, for example "
                   f"{stem or 'value'}_SI = {format_value(check.values[culprit])} * "
                   f"{_unit_name(suffix)}")
            problems.append(f"`{line.name} = {line.expression}` uses {culprit}, which is in "
                            f"{shown}, without converting it to SI units: {fix}.")
        elif own is None and not claims_si:
            stays = check.stays_in(tree)
            if stays:
                check.inherited[line.name] = stays
            elif _GIVEN_NUMBER.fullmatch(line.expression.strip().lstrip("-")):
                check.unknown.add(line.name)
        check.values[line.name] = line.value
    return problems


def _unit_name(suffix: str) -> str:
    for name in UNITS:
        if name.lower() == suffix.lower():
            return name
    return {"g": "gram", "g_mol": "gram", "min": "minute", "mins": "minute",
            "minutes": "minute", "hr": "hour", "hours": "hour"}.get(suffix, suffix)
