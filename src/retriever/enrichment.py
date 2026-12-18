"""Vision-model pass over equations, tables and figures, with automatic checking.

The parser already knows the exact characters of every equation and table but not their
two-dimensional structure (what is above a fraction bar, which cell is in which column).
The vision model supplies the structure. Because the characters are known, its answer can
be *checked*: if the symbols or numbers do not match the page, the answer is retried once
and then discarded in favour of the plain characters. Nothing unverified gets through
silently: every item's score is kept and summarised in the quality report.

Every result is cached on disk under a key made of the picture, the prompt and the model,
so a rerun only does missing work and a changed prompt never reuses old answers.
"""

import logging
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.retriever.parsing import Block, ParsedDocument, ParsedImage, ParsedTable

logger = logging.getLogger(__name__)

EQUATION_MIN_SCORE = 0.80
TABLE_MIN_SCORE = 0.90

EQUATION_PROMPT = (
    "Transcribe the equation in this image as LaTeX. If an equation number such as (1.9) "
    "is printed, add it as \\tag{1.9}. Output only the LaTeX."
)
TABLE_PROMPT = (
    "Transcribe this table exactly as one Markdown table. Keep every row and every number. "
    "Write powers as ^ (e.g. 10^-3, LT^-2). If a header spans two lines, join it into one "
    "header cell. Output only the table."
)
FIGURE_PROMPT = (
    "You are describing a figure from a textbook so that it can be found by search and "
    "understood without seeing it.\n{facts}\n"
    "In 3 to 6 sentences: say what the figure shows; for a graph name both axes with units, "
    "every labelled curve and the main trend; for a diagram name the labelled parts, "
    "points and given values; if it has parts (a), (b), describe each. Use only what is "
    "visible or stated above. Do not guess, and do not mention image quality. No preamble."
)
TABLE_SUMMARY_PROMPT = (
    "In 2 or 3 sentences, say what this table from a textbook contains: its subject, the "
    "quantities and units in its columns, and the range or items its rows cover. Do not "
    "list the values. No preamble.\n{facts}\n\n{table}"
)


# --------------------------------------------------------------------------
# Checking model output against the exact characters
# --------------------------------------------------------------------------

_LATEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "θ",
    "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ",
    "varrho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "v", "phi": "φ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
    "Lambda": "Λ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "partial": "∂", "nabla": "∇", "infty": "∞", "sum": "Σ", "int": "∫", "oint": "∫",
    "ell": "l", "sqrt": "√", "prod": "Π",
}
_WORD_COMMANDS = {"sin", "cos", "tan", "ln", "log", "exp", "lim", "cot", "sinh", "cosh",
                  "tanh", "max", "min", "arcsin", "arccos", "arctan"}
_FOLD = {"ℓ": "l", "∑": "Σ", "∮": "∫", "ϕ": "φ", "υ": "v", "𝜈": "ν", "ϵ": "ε", "µ": "μ",
         "I": "l", "|": "l"}


def _fold(text: str) -> Counter:
    """Letters, digits and main symbols of ``text``, ignoring layout and style."""
    text = unicodedata.normalize("NFKD", text)
    return Counter(_FOLD.get(c, c) for c in text
                   if (c.isalnum() or c in "∂∇∞∫√ΣΠ∑∮|") and not unicodedata.combining(c))


def latex_symbols(latex: str) -> Counter:
    """The characters a LaTeX formula would print."""
    s = re.sub(r"\\tag\*?\{[^}]*\}", " ", latex)
    s = re.sub(r"\\(?:begin|end)\s*\{[^}]*\}(?:\s*\{[^}]*\})?", " ", s)
    s = re.sub(r"\\(?:q?quad|left|right|displaystyle|textstyle|[,;:! ])", " ", s)
    s = re.sub(r"\\[hv]space\*?\{[^}]*\}", " ", s)

    def command(m):
        name = m.group(1)
        if name in _LATEX_SYMBOLS:
            return _LATEX_SYMBOLS[name]
        return name if name in _WORD_COMMANDS else " "

    return _fold(re.sub(r"\\([A-Za-z]+)", command, s))


def similarity(got: Counter, want: Counter) -> float:
    """Share of characters in common (F1), 0 to 1."""
    total = sum(got.values()) + sum(want.values())
    return 2 * sum((got & want).values()) / total if total else 0.0


def check_equation(latex: str, block: Block) -> float:
    """How well a transcription matches the characters printed on the page."""
    if not latex or latex.count("{") != latex.count("}"):
        return 0.0
    printed = block.text
    if block.number:
        printed = re.sub(rf"\(\s*{re.escape(block.number)}\s*\)", " ", printed)
    printed = re.sub(r"\(Ans\)", " ", printed)
    want = _fold(re.sub(r"[\^_{}]", "", printed))
    got = latex_symbols(re.sub(r"\(\s*(?:\\\w+\s*\{)?\s*Ans\s*\}?\s*\)", " ", latex))
    score = similarity(got, want)
    digits_got = Counter(c for c in got.elements() if c.isdigit())
    digits_want = Counter(c for c in want.elements() if c.isdigit())
    if digits_want or digits_got:  # a wrong number matters more than a wrong letter
        score = min(score, 0.5 + 0.5 * similarity(digits_got, digits_want))
    return score


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> Counter:
    text = re.sub(r"(?<=\d)([⁻⁰¹²³⁴-⁹]+)", r" \1", text)  # 10⁵ is 10 and 5, not 105
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"\\[A-Za-z]+|[\^_{}$\s]", " ", text)
    return Counter(_NUMBER.findall(text))


def check_table(markdown: str, native: str) -> float:
    """Share of the table's numbers (or, without numbers, letters) that match."""
    rows = [r for r in markdown.splitlines() if r.count("|") >= 2]
    if len(rows) < 2:
        return 0.0
    want, got = _numbers(native), _numbers("\n".join(rows))
    if sum(want.values()) >= 4:
        return similarity(got, want)
    return similarity(_fold(" ".join(rows)), _fold(re.sub(r"[\^_{}]", "", native)))


# --------------------------------------------------------------------------
# Tidying model output
# --------------------------------------------------------------------------

def clean_latex(raw: str, number: str = "") -> str:
    """Strip delimiters, the printed number and the model's generous spacing."""
    s = raw.strip()
    s = re.sub(r"^```(?:latex|tex)?|```$", "", s, flags=re.MULTILINE).strip()
    s = re.sub(r"\$\$\s*\$\$|\\\]\s*\\\[", r" \\\\ ", s)
    s = re.sub(r"\$+|\\\[|\\\]", " ", s)
    s = re.sub(r"(?<!\\)\\[ ,;:!](?=\s|$|\{)", " ", s)  # explicit thin spaces
    s = re.sub(r"\\tag\*?\s*\{[^}]*\}", " ", s)
    s = re.sub(r"\\mathrm\s*\{([^{}]*)\}", lambda m: "\\mathrm{" + _despace(m.group(1)) + "}", s)
    s = re.sub(r"(?<=\d) (?=[\d.])", "", s)
    s = re.sub(r"(?<=\d\.) (?=\d)", "", s)
    s = re.sub(r"\\q?quad|\\hspace\*?\s*\{[^}]*\}", " ", s)
    s = re.sub(r"\s*([{}^_])\s*", r"\1", s)
    s = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", s))
    s = re.sub(r"\s+", " ", s).strip()
    if number:  # drop the equation number the model copied from the end of the line
        digits = number.rstrip("abcdefghijklmnopqrstuvwxyz")
        letter = number[len(digits):]
        tail = (r"\s*\{?(?:\\(?:mathrm|text|mathbf)\{)?\(" + re.escape(digits)
                + r"\s*(?:\\mathrm\{" + letter + r"\}|" + letter + r")\)\}*$")
        cut = re.sub(tail, "", s)
        if cut.count("{") == cut.count("}"):
            s = cut
    return s


def restore_accents(latex: str, printed: str) -> str:
    """Use the accent that is printed: the model confuses ǔ with \\ddot{u} and \\dot{u}.

    It matters, because a dot means "per second". Only the caron is handled: it is a
    separate character in the page text, so we know exactly which letters carry it.
    """
    for letter in set(re.findall(r"([A-Za-z])ˇ", printed)):
        latex = re.sub(r"\\(?:d?dot|tilde|hat|check|breve|bar|acute|grave|v)\s*"
                       rf"(?:\{{\s*{letter}\s*\}}|\s+{letter}(?![A-Za-z]))",
                       lambda m: rf"\check{{{letter}}}", latex)
    return latex


def _despace(s: str) -> str:
    """``k g / m`` -> ``kg/m`` when every letter was spaced out."""
    tokens = s.split()
    return "".join(tokens) if tokens and all(len(t) == 1 for t in tokens) else s


def clean_table(raw: str) -> str:
    """Keep only the Markdown table lines, with plain powers instead of LaTeX."""
    rows = [ln.strip() for ln in raw.replace("```markdown", "").replace("```", "").splitlines()]
    rows = [ln for ln in rows if ln.count("|") >= 2]
    text = "\n".join(rows)
    text = re.sub(r"\\(?:mathrm|text|mathbf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\([A-Za-z]+)", lambda m: _LATEX_SYMBOLS.get(
        m.group(1), {"circ": "°", "times": "×", "cdot": "·", "degree": "°"}.get(
            m.group(1), m.group(0))), text)
    return text.replace("$", "").replace("^{°}", "°").replace("^°", "°")


def looks_runaway(text: str) -> bool:
    """Small models sometimes repeat themselves until cut off."""
    tail = text[-600:]
    return len(tail) >= 600 and any(tail.count(tail[-n:]) >= 6 for n in (12, 25, 50))


# --------------------------------------------------------------------------
# The enrichment pass
# --------------------------------------------------------------------------

@dataclass
class EnrichmentStats:
    equations: int = 0
    equations_verified: int = 0
    equations_fallback: int = 0
    tables: int = 0
    tables_verified: int = 0
    tables_fallback: int = 0
    images: int = 0
    failures: int = 0                  # model calls that errored (retried on the next run)
    low_scores: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, other: "EnrichmentStats") -> None:
        for k in ("equations", "equations_verified", "equations_fallback", "tables",
                  "tables_verified", "tables_fallback", "images", "failures"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.low_scores.extend(other.low_scores)


def model_name(llm) -> str:
    return str(getattr(llm, "model", None) or getattr(llm, "model_name", None)
               or type(llm).__name__)


class Enricher:
    """Fills ``latex``, table Markdown and ``summary`` fields of a parsed document."""

    def __init__(self, cache, text_llm, vision_llm, workers: int = 2,
                 retry_wait: float = 8.0):
        self.cache = cache
        self.text_llm = text_llm
        self.vision_llm = vision_llm
        self.workers = workers
        self.retry_wait = retry_wait
        self._lock = threading.Lock()

    # -- model calls --

    def _ask(self, kind: str, prompt: str, image: str = "", max_tokens: int = 768
             ) -> Optional[str]:
        """Cached model call. Returns None when the model is unavailable."""
        llm = self.vision_llm if image else self.text_llm
        prefix = f"{kind}:{model_name(llm)}"
        key = f"{image}\n{prompt}"
        cached = self.cache.get(key, prefix=prefix)
        if cached:
            return cached
        for attempt in range(2):
            try:
                kwargs: Dict[str, Any] = {"options": self._options(llm, max_tokens)}
                if image:
                    kwargs["images"] = [image]
                answer = str(llm.bind(**kwargs).invoke(prompt)).strip()
            except Exception as e:
                logger.warning("%s call failed (attempt %d): %s", kind, attempt + 1, e)
                if attempt == 0:
                    time.sleep(self.retry_wait)  # Ollama restarts a crashed runner itself
                continue
            if answer:
                self.cache.set(key, answer, prefix=prefix)
                return answer
        return None

    @staticmethod
    def _options(llm, max_tokens: int) -> Dict[str, Any]:
        ctx = getattr(llm, "num_ctx", None)
        return {"temperature": 0.0, "num_predict": max_tokens,
                "num_ctx": ctx if isinstance(ctx, int) else 8192}

    # -- items --

    def equation(self, b: Block, stats: EnrichmentStats) -> None:
        best, best_score, failed = "", 0.0, False
        prompts = [EQUATION_PROMPT,
                   EQUATION_PROMPT + f" The printed characters, in no particular order, "
                                     f"are: {b.text}"]
        for prompt in prompts:
            raw = self._ask("eq", prompt, b.b64, 700)
            if raw is None:
                failed = True
                break
            latex = restore_accents(clean_latex(raw, b.number), b.text)
            score = 0.0 if looks_runaway(raw) else check_equation(latex, b)
            if score > best_score:
                best, best_score = latex, score
            if best_score >= EQUATION_MIN_SCORE:
                break
        with self._lock:
            stats.equations += 1
            if best_score >= EQUATION_MIN_SCORE:
                b.latex = best
                stats.equations_verified += 1
            elif failed:
                stats.failures += 1
            else:
                stats.equations_fallback += 1
                stats.low_scores.append({"kind": "equation", "page": b.page,
                                         "number": b.number, "score": round(best_score, 2),
                                         "printed": b.text, "model": best})

    def table(self, t: ParsedTable, stats: EnrichmentStats) -> None:
        failed = False
        if t.b64:
            raw = self._ask("table", TABLE_PROMPT, t.b64, 3000)
            failed = raw is None
            if raw is not None:
                markdown = clean_table(raw)
                score = 0.0 if looks_runaway(raw) else check_table(markdown, t.text)
                with self._lock:
                    if score >= TABLE_MIN_SCORE:
                        t.html = restore_accents(markdown, t.text)
                        stats.tables_verified += 1
                    else:
                        stats.tables_fallback += 1
                        stats.low_scores.append({"kind": "table", "page": t.page,
                                                 "caption": t.caption, "score": round(score, 2)})
        facts = _facts(t.caption, t.context, "")
        summary = self._ask("tablesum", TABLE_SUMMARY_PROMPT.format(
            facts=facts, table=t.html[:5000]), max_tokens=220)
        t.summary = summary or ""
        with self._lock:
            stats.tables += 1
            stats.failures += int(failed or summary is None)

    def image(self, im: ParsedImage, stats: EnrichmentStats) -> None:
        raw = self._ask("fig", FIGURE_PROMPT.format(
            facts=_facts(im.caption, im.context, im.ocr_text)), im.b64, 400)
        im.summary = "" if raw is None or looks_runaway(raw) else raw
        with self._lock:
            stats.images += 1
            stats.failures += int(raw is None)

    # -- whole document --

    def run(self, doc: ParsedDocument) -> EnrichmentStats:
        """Enrich everything except front matter and homework problems.

        Problem figures and formulas keep their exact characters and captions, which is
        enough to look a problem up; describing them would take hours and they never
        contain explanations.
        """
        stats = EnrichmentStats()
        jobs: List[Tuple[Callable, Any]] = []
        jobs += [(self.equation, b) for b in doc.equations if not b.role and b.b64]
        jobs += [(self.table, t) for t in doc.tables if not t.role]
        jobs += [(self.image, i) for i in doc.images if not i.role]
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            list(pool.map(lambda job: job[0](job[1], stats), jobs))
        self.cache.flush()
        return stats


def _facts(caption: str, context: str, labels: str) -> str:
    out = []
    if caption:
        out.append(f"Caption: {caption}")
    if context:
        out.append(f"What the book says nearby: {context}")
    if labels:
        out.append(f"Text printed inside the figure: {labels[:300]}")
    return "\n".join(out)
