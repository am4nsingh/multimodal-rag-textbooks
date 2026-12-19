"""Decoding tables for maths fonts whose PDF characters are not real text.

Many textbooks typeset symbols with fonts such as "MathematicalPi" or "PBB" that
store private codes: the character "1" in PBB *draws* an opening parenthesis and
"g" in Grk draws a gamma. Copy-paste (and any text extractor) then returns
nonsense. The glyphs are always the same shape for a given font + glyph name, so a
fixed table recovers the exact symbol. The entries below were read off a rendered
contact sheet of every symbol-font glyph used in ``sample.pdf``.

To support another book: run ``python scripts/inspect_fonts.py book.pdf``, look at
the contact sheet it writes, and add any missing glyphs here. Fonts not listed are
passed through unchanged.
"""

from typing import Dict, Optional

# Glyph names of the MathematicalPi family. Names are unique across the family, so
# the table does not depend on the (often scrambled) font name.
MATHPI: Dict[str, str] = {
    "H11001": "+", "H11002": "−", "H11003": "×", "H11005": "=", "H11006": "±",
    "H11008": "∝", "H11009": "∞", "H11011": "~", "H11013": "≡", "H11015": "≈",
    "H11018": ":", "H11021": "<", "H11022": ">", "H11032": "′", "H11034": "°",
    "H11039": "≐", "H11061": "≅", "H11080": "·", "H11229": "≃", "H11270": "≪",
    "H11271": "≫", "H11349": "≤", "H11350": "≥", "H11351": "≲", "H11407": "≳",
    "H11408": "/", "H11541": "′", "H11543": "°", "H11545": "+", "H11546": "−",
    "H11547": "×", "H11549": "=", "H11550": "±", "H11554": "·", "H11612": "∇",
    "H11633": "∇", "H11634": "∂", "HS11005": "≠",
    "H9003": "Γ", "H9004": "Δ", "H9013": "N", "H9016": "Π", "H9018": "Σ",
    "H9251": "α", "H9252": "β", "H9253": "γ", "H9254": "δ", "H9257": "η",
    "H9258": "θ", "H9262": "μ", "H9263": "ν", "H9266": "π", "H9267": "ρ",
    "H9268": "σ", "H9270": "τ", "H9275": "ω", "H9278": "φ",
    "H17034": "∮", "H20841": "|", "H20848": "∫", "H20858": "Σ", "H20862": "/",
    "H20898": "(", "H20899": ")", "H20900": "[", "H20901": "]", "H20903": "",
    "H20910": "∫", "H33522": "~",
    "H5101": "𝒜", "H5104": "𝒟", "H5112": "ℒ", "H5116": "𝒫", "H5118": "ℛ",
    "H5120": "𝒯", "H5123": "𝒲", "H5129": "ℓ", "H5133": "ℓ", "H5214": "𝒟",
    "H6013": "γ̇", "H6126": "ū",
    "a73": "",  # ZapfDingbats filled square (decorative bullet)
}

_GREEK = {
    "a": "α", "b": "β", "c": "ψ", "d": "δ", "e": "ε", "f": "φ", "g": "γ", "h": "η",
    "k": "κ", "l": "λ", "m": "μ", "n": "ν", "p": "π", "r": "ρ", "s": "σ", "t": "τ",
    "u": "θ", "v": "ω", "y": "v", "z": "ζ",
}
GRK = {**_GREEK, **{k.upper(): v for k, v in _GREEK.items()}}  # capitals = bold face

_BRACKETS = {
    "1": "(", "2": ")", "3": "[", "4": "]", "5": "{", "6": "}", "0": "|",
    "a": "(", "b": ")", "c": "[", "d": "]", "e": "{", "f": "}", "`": "|",
    "§": "]", "∞": "|", "^": "/", "£": "[",
}
_OPERATORS = {
    "0": "∂", "/": "ℓ", "#": "·", "¢": "Δ", "6": "<", "ß": "Π", "7": ">", "¿": "′",
    "S": "→", "™": "Θ", "§": "∇", "q": "∞", "p": "…", "r": "∝", "≠": "Γ", "f": "≲",
    ";": "±", "Z": "≠", "o": "⋮", "g": "≳", "‡": "‴", "–": "″", "K": "≡", "ƒ": "|",
}
_SCRIPT = {
    "a": "𝒜", "d": "𝒟", "i": "ℐ", "l": "ℒ", "p": "𝒫", "r": "ℛ", "t": "𝒯", "w": "𝒲",
}
_ROOT = {"1": "√", "2": "√", "A": "√", "B": "√"}
_SUM = {"a": "∑", "g": "∑"}
_SYMBOL_ITALIC = {
    "a": "α", "d": "δ", "e": "ε", "g": "γ", "h": "η", "l": "λ", "m": "μ", "q": "θ",
    "r": "ρ", "t": "τ", "w": "ω",
}

# TeX's Computer Modern and AMS maths fonts (books typeset with LaTeX, such as Crowell's
# "Simple Nature"). Most of their characters carry Unicode values; these are the ones that
# came out as "(cid:N)", read off the contact sheet of scripts/inspect_fonts.py. N is the
# position in the font's standard TeX encoding (OML, OMS, OMX, msam, msbm).
def _cids(table: Dict[int, str]) -> Dict[str, str]:
    return {f"(cid:{n})": v for n, v in table.items()}


_CM_MATH_ITALIC = _cids({15: "ϵ", 46: "▷", 47: "◁", 63: "⋆", 91: "♭", 92: "♮", 93: "♯",
                         96: "ℓ", 126: ""})  # 126: the arrow drawn over a vector
_CM_SYMBOLS = _cids({13: "○", 28: "≪", 29: "≫", 48: "′", 54: "/", 104: "⟨", 105: "⟩",
                     106: "|", 107: "‖"})
_CM_LARGE = _cids({0: "(", 1: ")", 2: "[", 3: "]", 12: "|", 13: "‖", 16: "(", 17: ")",
                   18: "(", 19: ")", 20: "[", 21: "]", 26: "{", 27: "}", 32: "(", 33: ")",
                   34: "[", 35: "]", 40: "{", 41: "}", 80: "∑", 82: "∫", 88: "∑", 90: "∫",
                   104: "[", 105: "]", 112: "√", 113: "√", 114: "√", 115: "√"})
_AMS_A = _cids({8: "↻", 9: "↺", 38: "≳", 46: "≲"})
_AMS_B = _cids({126: "ℏ", 127: "ℏ"})
_CALLIGRAPHIC = _cids({69: "ℰ", 79: "𝒪", 80: "𝒫", 102: "f"})

# Keyed by font name without the subset prefix; inner keys are the extracted characters.
# A name that is not listed is also tried without its point size ("CMMI10" -> "CMMI").
FONT_MAPS: Dict[str, Dict[str, str]] = {
    "PBB": _BRACKETS, "Grk": GRK, "Optr": _OPERATORS, "Fancy": _SCRIPT,
    "Rads": _ROOT, "ISUIP": _SUM, "SymbolItalic": _SYMBOL_ITALIC,
    "Mtx": {"B": "", "R": "", "C": ""},
    # Subsets in sample.pdf that lost their original font name.
    "HANRKP": _BRACKETS, "IQIOUN": _BRACKETS, "QSEZHV": _BRACKETS, "HADUKL": _BRACKETS,
    "FBTAOD": GRK, "SOGLJC": GRK, "NUXQRI": GRK, "LMGOTL": _SCRIPT, "WOBTXW": _OPERATORS,
    "CMMI": _CM_MATH_ITALIC, "CMMIB": _CM_MATH_ITALIC, "EURM": _CM_MATH_ITALIC,
    "CMSY": _CM_SYMBOLS, "CMBSY": _CM_SYMBOLS, "CMEX": _CM_LARGE,
    "MSAM": _AMS_A, "MSBM": _AMS_B, "DutchCalligraphic-Regular": _CALLIGRAPHIC,
    "LINE": _cids({0: "", 8: "", 24: "", 26: ""}),  # strokes that cross out cancelled units
}

# Fonts that only ever draw mathematics: used to recognise formula lines.
MATH_FONT_HINTS = ("MathematicalPi", "MathPi", "PBB", "Grk", "Optr", "Rads", "ISUIP", "Fancy",
                   "Symbol", "CoreTTI", "CMMI", "CMSY", "CMEX", "CMBSY", "EURM", "MSAM",
                   "MSBM")


def decode_glyph(font: str, glyph_name: Optional[str], text: str) -> str:
    """Real text for one PDF character. ``font`` has no subset prefix."""
    if glyph_name and glyph_name in MATHPI:
        return MATHPI[glyph_name]
    table = FONT_MAPS.get(font)
    if table is None:
        table = FONT_MAPS.get(font.rstrip("0123456789"))
    if table is not None:
        return table.get(text, text)
    if text.startswith("(cid:"):
        return ""  # no Unicode value and not in our tables: nothing useful to keep
    return text


def is_math_font(font: str) -> bool:
    return any(font.startswith(h) for h in MATH_FONT_HINTS)
