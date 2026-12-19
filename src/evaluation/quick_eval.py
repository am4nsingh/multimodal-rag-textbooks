"""Fast, repeatable evaluation without a judge model.

A judge LLM is slow on a laptop and can miss a wrong subscript. Here every question lists
the facts a correct answer must contain (``key_facts``), and code checks for them after
putting the answer and the fact into the same plain notation (so ``\\gamma h``, ``γh`` and
``γ h`` are equal). Reported per setting:

  facts     share of required facts present in the answer (answerable questions)
  correct   share of answerable questions with *all* facts present
  declined  share of unanswerable questions where the system says it cannot find it
  wrongly declined   share of answerable questions it gave up on
  page hit  a page where a required fact is printed (``evidence_pages``; older sets:
            ``relevant_pages``) is among the sources the model is given
  seconds   retrieval + answer time

``--baseline naive`` / ``naive_parsed`` runs the same questions through the naive RAG
baselines in ``baseline.py`` instead of this pipeline. ``--repeat 3`` runs everything three
times (``<name>_r1.json`` ...): retrieval is deterministic, the answer model is not.

Usage (from the project folder, Ollama running):
    python -m src.evaluation.quick_eval --pdf sample.pdf --questions eval/questions_book.json \\
        --set retrieval.rerank_top_k=3 --set retrieval.trim_passages=true --name top3_trim
"""

import argparse
import copy
import json
import logging
import re
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import load_config
from src.generation.qa import NOT_FOUND
from src.retriever.enrichment import _LATEX_SYMBOLS

_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def plain(text: str) -> str:
    """Reduce LaTeX, Unicode maths and plain text to one comparable spelling."""
    s = text.translate(_SUBSCRIPTS)
    s = re.sub(r"\\(?:d|t)?frac", r"\\frac", s)
    s = re.sub(r"\\(?:left|right|mathrm|text|mathbf|mathit|operatorname|quad|qquad|"
               r"displaystyle|,|;|!|:)", " ", s)
    s = re.sub(r"\\tag\{[^}]*\}", "", s)
    # Vector marks, like the bold above: F and \vec{F} are the same symbol here.
    s = re.sub(r"\\(?:vec|overrightarrow|hat|boldsymbol|bm)(?![A-Za-z])", " ", s)
    for _ in range(6):  # nested fractions, innermost first
        s, n = re.subn(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", s)
        s, m = re.subn(r"\\sqrt\s*\{([^{}]*)\}", r"√\1", s)
        s, k = re.subn(r"([_^])\{([^{}]*)\}", r"\1\2", s)
        # plain grouping braces (not the arguments of \frac and \sqrt)
        s, j = re.subn(r"(?<!frac)(?<!sqrt)(?<![}^_])\{([^{}]*)\}", r"\1", s)
        if not (n or m or k or j):
            break
    names = {**_LATEX_SYMBOLS, "times": "×", "cdot": "", "ell": "ℓ", "approx": "≈",
             "geq": "≥", "leq": "≤", "gt": ">", "lt": "<", "circ": "°", "prime": "'"}
    s = re.sub(r"\\([A-Za-z]+)", lambda m: names.get(m.group(1), m.group(1)), s)
    s = unicodedata.normalize("NFKC", s).replace("ϕ", "φ").replace("·", "").replace("*", "")
    s = s.replace("sqrt", "√").replace("−", "-").replace("–", "-")
    s = s.replace("’", "'").replace("′", "'")
    s = re.sub(r"[\s${}()\[\]\\_^|]", "", s).lower()
    return s.replace("l/d", "ℓ/d")


# One number: plain digits, or digits with thousands commas (108,000).
_ONE_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])|\d+(?:\.\d+)?"


def _raw_numbers_text(answer: str) -> str:
    """The answer with LaTeX spacing taken out of numbers: 108{,}000, 108\\,000, 12.\\overline{7}.

    Other LaTeX commands become spaces, so \\approx6894 still shows its number.
    """
    s = answer.replace("$", "").replace("{,}", ",")
    s = re.sub(r"(?<=\d)\\[,;!: ](?=\d{3})", "", s)
    s = re.sub(r"\\(?:overline|bar|dot)\{(\d+)\}", r"\1", s)
    return re.sub(r"\\[A-Za-z]+|\\.", " ", s)


# Digits right after a letter are a label, not a value: [S1], v_2, x10.
_NOT_A_VALUE = r"(?<![A-Za-z\u0370-\u03ff_\d.])"


def _rounding_unit(key: str) -> float:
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


def _has_number(answer: str, key: str) -> bool:
    """A number in the answer rounds to the key, the way the book rounded it.

    441 N matches a printed 440 N and 9.8281 matches 9.83, but 9.800 does not match 9.83 and
    0.0125 does not match 0.012. Signs are ignored, as before.
    """
    k = float(key.replace(",", ""))
    unit = _rounding_unit(key)
    for m in re.finditer(rf"{_NOT_A_VALUE}(?:{_ONE_NUMBER})", _raw_numbers_text(answer)):
        if abs(float(m.group().replace(",", "")) - k) * 2 < unit * (1 - 1e-9):
            return True
    return False


def has_fact(answer: str, alternatives: List[str]) -> bool:
    """One of the accepted spellings occurs. A key that is one number matches a number in
    the answer that rounds to it; a list of numbers ("1, 3, 5") matches with any spacing."""
    text = plain(answer)
    for alt in alternatives:
        a = plain(alt)
        if re.fullmatch(_ONE_NUMBER, a):
            if _has_number(answer, a):
                return True
        elif re.fullmatch(r"[\d.,]+", a):
            # A list of numbers: look in the raw text, commas spaced any way, so that digits
            # of neighbouring numbers do not merge.
            raw = re.sub(r"\s*,\s*", ",", _raw_numbers_text(answer))
            if re.search(rf"{_NOT_A_VALUE}{re.escape(a)}(?!\d)", raw):
                return True
        elif a in text:
            return True
    return False


def declined(answer: str) -> bool:
    low = answer.lower().replace("’", "'")
    return NOT_FOUND.lower() in low or len(low) < 400 and bool(re.search(
        r"(couldn't|could not|cannot|can't) find|not (?:mentioned|found|provided|contain)|"
        r"do(?:es)? not (?:contain|mention|provide|include)|no information", low))


def apply_settings(config: Dict[str, Any], settings: List[str]) -> Dict[str, Any]:
    config = copy.deepcopy(config)
    for item in settings:
        path, value = item.split("=", 1)
        node = config
        *parents, last = path.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = json.loads(value) if re.fullmatch(
            r"true|false|null|-?\d+(\.\d+)?|\[.*\]", value) else value
    return config


def gold_pages(q: Dict[str, Any]) -> List[int]:
    """Pages where the answer is printed; older question sets only list related pages."""
    return q.get("evidence_pages") or q.get("relevant_pages") or []


def evaluate(chain, questions: List[Dict[str, Any]], show=print) -> Dict[str, Any]:
    from src.retriever.parsing import pages_from_metadata

    rows = []
    for q in questions:
        gold = set(gold_pages(q))
        t0 = time.perf_counter()
        docs = chain.retrieve(q["question"])
        t1 = time.perf_counter()
        prep = chain.prepare_from_docs(q["question"], docs)
        answer = chain.generate(prep)
        t2 = time.perf_counter()
        pages = sorted({p for d in docs for p in pages_from_metadata(d.metadata)})
        facts = [has_fact(answer, alts) for alts in q.get("key_facts", [])]
        gave_up = declined(answer)
        row = {
            "type": q.get("type", ""), "question": q["question"], "answer": answer,
            "facts": facts, "declined": gave_up, "pages": pages,
            "page_hit": bool(set(pages) & gold) if gold else None,
            "first_hit": bool(docs) and bool(set(pages_from_metadata(docs[0].metadata)) & gold),
            "context_chars": len(prep.context), "images": len(prep.images),
            "retrieval_s": round(t1 - t0, 2), "answer_s": round(t2 - t1, 2),
            "ok": gave_up if q.get("unanswerable") else bool(facts) and all(facts),
        }
        if prep.calculation:
            row["calculation"] = prep.calculation
        if prep.evidence:
            row["evidence"] = prep.evidence
        rows.append(row)
        show(f"{'ok ' if row['ok'] else 'BAD'} {row['type']:12} {row['retrieval_s']:4.1f}+"
             f"{row['answer_s']:4.1f}s {q['question'][:80]}")
    return {"summary": summarise(rows, questions), "rows": rows}


def summarise(rows, questions) -> Dict[str, Any]:
    real = [r for r, q in zip(rows, questions) if not q.get("unanswerable")]
    none = [r for r, q in zip(rows, questions) if q.get("unanswerable")]

    def mean(xs) -> Optional[float]:
        xs = [float(x) for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    by_type: Dict[str, List[bool]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r["ok"])
    return {
        "correct": mean(r["ok"] for r in real),
        "facts": mean(mean(r["facts"]) for r in real),
        "declined_unanswerable": mean(r["declined"] for r in none),
        "wrongly_declined": mean(r["declined"] and not r["ok"] for r in real),
        "page_hit": mean(r["page_hit"] for r in real),
        "first_source_hit": mean(r["first_hit"] for r in real),
        "context_chars": mean(r["context_chars"] for r in rows),
        "retrieval_s": mean(r["retrieval_s"] for r in rows),
        "answer_s": mean(r["answer_s"] for r in rows),
        "by_type": {t: f"{sum(v)}/{len(v)}" for t, v in by_type.items()},
    }


def build_chain(config: Dict[str, Any], pdf: str, pipeline=None, baseline: str = ""):
    from src.generation.qa import MultimodalQAChain
    from src.llm import make_llm
    from src.retriever.hybrid_retriever import HybridRetrieverPipeline

    text, vision = make_llm(config, "text"), make_llm(config, "vision")
    pipeline = pipeline or HybridRetrieverPipeline(config)
    pipeline.config = config
    pipeline._reranker = None  # limits such as rerank_top_k are read when it is created
    stats = pipeline.build_index(pdf, text, vision)
    retriever = pipeline
    if baseline:
        from src.evaluation.baseline import NaiveRetriever

        retriever = NaiveRetriever(pipeline, pdf, stats["source_id"], baseline, text, vision)
    style = config.get("generation", {}).get("answer_style") or ()
    return MultimodalQAChain(retriever, make_llm(config, "answer"),
                             make_llm(config, "answer_vision"), source_ids=[stats["source_id"]],
                             answer_style=style), pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default="sample.pdf")
    parser.add_argument("--questions", default="eval/questions_book.json")
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value")
    parser.add_argument("--name", default="default")
    parser.add_argument("--types", help="Only these question types, comma separated")
    parser.add_argument("--out-dir", default="eval/runs")
    parser.add_argument("--baseline", choices=["naive", "naive_parsed"],
                        help="run a naive RAG baseline instead of this pipeline")
    parser.add_argument("--repeat", type=int, default=1, help="runs, saved as <name>_r<i>")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.types:
        wanted = set(args.types.split(","))
        questions = [q for q in questions if q.get("type") in wanted]
    config = apply_settings(load_config(), args.set)
    chain, _ = build_chain(config, args.pdf, baseline=args.baseline or "")
    chain.retrieve("warm up")
    path = Path(args.out_dir)
    path.mkdir(parents=True, exist_ok=True)
    for i in range(1, args.repeat + 1):
        name = f"{args.name}_r{i}" if args.repeat > 1 else args.name
        if args.repeat > 1 and (path / f"{name}.json").exists():
            continue  # already done; delete the file to redo it
        out = evaluate(chain, questions, show=lambda s: print(s, flush=True))
        out["settings"] = args.set + ([f"baseline={args.baseline}"] if args.baseline else [])
        (path / f"{name}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
