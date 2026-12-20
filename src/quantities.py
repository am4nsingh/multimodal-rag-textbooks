"""Reading numbers out of text: a value, its power of ten, its unit and how it was rounded.

``8.24 \\times 10^{-8}\\,\\mathrm{N}``, ``8.24 × 10⁻⁸ N`` and ``8.24e-8 N`` all read as
8.24e-8 with the unit N. Used by the scorer (src/evaluation/quick_eval.py) and by the answer
check that looks for the calculator's results in an answer (src/generation/qa.py).
"""

import re
from typing import Any, List, NamedTuple, Optional


def rounding_unit(key: str) -> float:
    """Half of this is how far an answer may be from the key and still round to it.

    The unit of the key's last significant digit: 3.44 -> 0.01, 440 -> 10 (the book rounded
    to two figures), 3930 -> 10. A key with one significant figure and zeros (100, 4000) is
    taken as exact, since there the zeros are usually not rounding.
    """
    if "." in key:
        return 10.0 ** -len(key.split(".")[1])
    digits = key.replace(",", "")
    zeros = len(digits) - len(digits.rstrip("0"))
    return 10.0 ** zeros if zeros and len(digits) - zeros >= 2 else 1.0


_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def quantity_text(text: str) -> str:
    """Text with numbers, powers of ten and units in one spelling.

    ``8.24 \\times 10^{-8}\\,\\mathrm{N}``, ``8.24 × 10⁻⁸ N`` and ``8.24e-8 N`` all become
    ``8.24 × 10^-8 N``; ``59.1^{\\circ}\\text{C}`` becomes ``59.1°C``.
    """
    s = text.replace("$", "").replace("{,}", ",")
    s = re.sub(r"(?<=\d)\\[,;!: ](?=\d{3})", "", s)
    s = re.sub(r"\\(?:overline|bar|dot)\{(\d+)\}", r"\1", s)
    s = re.sub(r"[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m.group().translate(_SUPERSCRIPTS), s)
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|\\circ(?![A-Za-z])|\\degree(?![A-Za-z])", "°", s)
    s = re.sub(r"\\times(?![A-Za-z])", "×", s)
    s = re.sub(r"\\cdot(?![A-Za-z])", "·", s)
    s = re.sub(r"\\(?:mu|micro)(?![A-Za-z])", "μ", s)
    s = re.sub(r"\\Omega(?![A-Za-z])", "Ω", s)
    s = re.sub(r"\\[A-Za-z]+|\\.", " ", s)
    s = s.replace("}{", " ").replace("{", "").replace("}", "")  # \\frac{a}{3.7}: two numbers
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"μ\s+(?=[A-Za-zΩ])", "μ", s.replace("µ", "μ"))  # \mu\,\text{V}
    s = re.sub(r"(?<=10)\*\*(?=[-+]?\d)", "^", s)  # 10**-6
    return re.sub(r"°\s*([CF])(?![A-Za-z])", r"°\1", s)


# A number: mantissa, then a power of ten (× 10^-6, e-6) or a bare power (10^8), then a unit.
_MANTISSA = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])|\d+(?:\.\d+)?"
_UNIT_ATOM = r"(?:°[CF]?|%|[A-Za-zμΩ]+(?:\^-?\d+)?)"
_QUANTITY = re.compile(
    rf"(?<![A-Za-z\u0370-\u03ff_\d.^])(?<!\^-)(?<!\^\+)(?P<m>{_MANTISSA})"
    r"(?:\s*[×x·*]\s*10\s*\^\s*\(?\s*(?P<x>[-+]?\d+)\s*\)?"
    r"|\s?E(?P<e1>[-+]?\d+)(?![A-Za-z])|e(?P<e2>[-+]?\d+)(?![A-Za-z])"
    r"|\s*\^\s*\(?\s*(?P<p>[-+]?\d+)\s*\)?)?"
    rf"(?:[ \t]*(?P<u>{_UNIT_ATOM}(?:[/·]{_UNIT_ATOM})*))?")
_PREFIXES = {"p": 1e-12, "n": 1e-9, "μ": 1e-6, "u": 1e-6, "m": 1e-3, "c": 1e-2, "k": 1e3,
             "M": 1e6, "G": 1e9}
_UNITS = {"m", "g", "s", "A", "V", "W", "J", "N", "C", "Hz", "Pa", "Ω", "F", "H", "T", "K",
          "eV", "L", "mol", "Wb", "rad", "h", "min", "°C", "°F", "°", "%"}
_NO_PREFIX = {"h", "min", "°C", "°F", "°", "%", "rad", "mol"}


# Units with two common spellings, compared as one.
_SAME_UNIT = {"N/m^2": "Pa", "J/s": "W", "N·m": "J", "kg·m^2/s^2": "J", "C/s": "A", "W/A": "V",
              "J/C": "V", "V/A": "Ω", "C/V": "F", "Wb/m^2": "T", "N/C": "V/m", "1/s": "Hz",
              "s^-1": "Hz"}


def unit_of(token: Optional[str]):
    """(factor to SI, unit without prefixes) for units like mA, kJ, cm^3, g/cm^3, km/h; None
    for anything else (a word after the number, or an unknown unit)."""
    if not token:
        return None
    factor, parts, sign = 1.0, [], 1
    for piece in re.split(r"(?=[/·])", token):
        if piece.startswith("/"):
            sign = -1  # J/kg·°C: everything after the slash divides
        m = re.fullmatch(r"[/·]?(°[CF]?|%|[A-Za-zμΩ]+)(?:\^(-?\d+))?", piece)
        if not m:
            return None
        name, power = m.group(1), int(m.group(2) or 1)
        name = "h" if name == "hr" else name
        if name in _UNITS:
            scale = 1.0
        elif name[0] in _PREFIXES and name[1:] in _UNITS - _NO_PREFIX:
            scale, name = _PREFIXES[name[0]], name[1:]
        else:
            return None
        if name == "g":  # SI mass is the kilogram: 7.86 g/cm^3 is 7860 kg/m^3
            scale, name = scale * 1e-3, "kg"
        factor *= scale ** (power * sign)
        parts.append(("/" if sign < 0 else "") + name + (f"^{power}" if power != 1 else ""))
    base = "".join(parts)
    return factor, _SAME_UNIT.get(base, base)


class Quantity(NamedTuple):
    value: float                # as written, power of ten included
    rounding: float             # unit of its last significant digit
    unit: Optional[tuple]       # (factor to SI, unit without prefixes), or None
    mantissa: Optional[float]   # the part before "× 10^n", if written that way
    negative: bool
    match: Any


def quantities(text: str) -> List[Quantity]:
    """Every number in the text."""
    out = []
    text = quantity_text(text)
    for m in _QUANTITY.finditer(text):
        mantissa = m.group("m")
        exponent = m.group("x") or m.group("e1") or m.group("e2")
        if m.group("p") is not None and mantissa == "10":  # 10^8 is a power of ten
            mantissa, exponent = "1", m.group("p")
        power = int(exponent) if exponent else 0
        if abs(power) > 300:
            continue  # not a physical value
        scale = 10.0 ** power
        number = float(mantissa.replace(",", ""))
        out.append(Quantity(number * scale, rounding_unit(mantissa) * scale,
                             unit_of(m.group("u")), number if exponent else None,
                             bool(re.search(r"-\s*$", text[max(0, m.start() - 3):m.start()])),
                             m))
    return out
