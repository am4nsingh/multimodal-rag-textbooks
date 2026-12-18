"""
Evaluation runner for the multimodal RAG pipeline.

Supports:
- RAGAS-style evaluation with an external judge LLM (not the answering model)
- Answer accuracy against a reference answer (judge-scored correctness + token F1)
- Retrieval metrics: context precision (page-label or judge based), page hit rate,
  page recall@k, MRR, and measured retrieval latency
- Faithfulness judged against the context the generator actually used when
  ``qa_fn`` returns ``{"answer": ..., "contexts": [...]}``
- Ablation study framework for comparing pipeline configurations

Test questions may be plain strings or dicts:

    {"question": "...", "ground_truth": "...", "relevant_pages": [3, 4]}

``ground_truth`` (alias: ``reference``/``answer``) enables the accuracy check.
``relevant_pages`` (alias: ``pages``; 1-based) enables page-based retrieval metrics.
"""

import json
import logging
import re
import string
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)


@dataclass
class EvalQuestion:
    question: str
    ground_truth: Optional[str] = None
    relevant_pages: List[int] = field(default_factory=list)

    @classmethod
    def from_any(cls, item: Union[str, Dict[str, Any], "EvalQuestion"]) -> "EvalQuestion":
        if isinstance(item, EvalQuestion):
            return item
        if isinstance(item, str):
            return cls(question=item)
        if isinstance(item, dict):
            question = item.get("question")
            if not question:
                raise ValueError(f"Test item is missing 'question': {item!r}")
            gt = item.get("ground_truth", item.get("reference", item.get("answer")))
            pages = item.get("relevant_pages", item.get("pages")) or []
            if isinstance(pages, (int, str)):
                pages = [pages]
            return cls(
                question=question,
                ground_truth=str(gt) if gt else None,
                relevant_pages=[int(p) for p in pages],
            )
        raise TypeError(f"Unsupported test item type: {type(item).__name__}")


@dataclass
class EvalResult:
    question: str
    answer: str
    ground_truth: Optional[str] = None
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    overall_score: Optional[float] = None
    # Accuracy against the reference answer
    answer_correctness: Optional[float] = None
    answer_f1: Optional[float] = None
    # Page-level retrieval diagnostics (1-based page numbers)
    relevant_pages: List[int] = field(default_factory=list)
    retrieved_pages: List[List[int]] = field(default_factory=list)
    page_hit: Optional[float] = None
    page_recall: Optional[float] = None
    mrr: Optional[float] = None


@dataclass
class AblationRun:
    name: str
    description: str
    results: List[EvalResult] = field(default_factory=list)
    avg_faithfulness: Optional[float] = None
    avg_relevancy: float = 0.0
    avg_precision: float = 0.0
    avg_overall: float = 0.0
    avg_latency_ms: float = 0.0
    avg_context_precision: Optional[float] = None
    avg_correctness: Optional[float] = None
    avg_answer_f1: Optional[float] = None
    avg_page_hit: Optional[float] = None
    avg_retrieval_ms: Optional[float] = None
    avg_page_recall: Optional[float] = None
    avg_mrr: Optional[float] = None


# ---------------------------------------------------------------------------
# Pure metric helpers (no LLM required)
# ---------------------------------------------------------------------------

def _normalize_answer(text: str) -> List[str]:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token-overlap F1 between an answer and a reference answer."""
    pred, ref = _normalize_answer(prediction or ""), _normalize_answer(reference or "")
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def average_precision(relevance: Sequence[bool]) -> Optional[float]:
    """RAGAS-style context precision: mean of precision@k over relevant ranks.

    Returns 0.0 if nothing retrieved is relevant, None if nothing was retrieved.
    """
    if not relevance:
        return None
    hits, total = 0, 0.0
    for k, rel in enumerate(relevance, start=1):
        if rel:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def _normalize_contexts(raw: Any) -> List[Dict[str, Any]]:
    """Coerce retrieve_fn output into [{"text": str, "pages": [int, ...]}, ...].

    Accepts dicts ({"text"/"page_content", "pages"/"page"/"page_number"}),
    LangChain-style objects with ``page_content``/``metadata``, or plain strings.
    """
    out = []
    for item in raw or []:
        text, pages = "", []
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = item.get("text", item.get("page_content", "")) or ""
            pages = item.get("pages")
            if pages is None:
                page = item.get("page", item.get("page_number"))
                pages = [] if page is None else [page]
        elif hasattr(item, "page_content"):
            text = item.page_content or ""
            meta = getattr(item, "metadata", {}) or {}
            page = meta.get("page_number")
            pages = [] if page is None else [page]
        if isinstance(pages, (int, str)):
            pages = [pages]
        out.append({"text": str(text), "pages": [int(p) for p in pages]})
    return out


def page_retrieval_metrics(gold: Sequence[int], retrieved_pages: List[List[int]]):
    """(hit, recall, reciprocal rank) of gold pages within ranked retrieved contexts."""
    gold_set = set(gold)
    found = {p for pages in retrieved_pages for p in pages}
    hit = 1.0 if found & gold_set else 0.0
    recall = len(found & gold_set) / len(gold_set)
    rr = 0.0
    for rank, pages in enumerate(retrieved_pages, start=1):
        if gold_set & set(pages):
            rr = 1.0 / rank
            break
    return hit, recall, rr


def _mean(values: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


class RAGEvaluator:
    """Evaluates RAG pipeline quality using RAGAS-style metrics with an external judge."""

    # How many retrieved contexts (and chars each) feed the faithfulness judge
    # when the context is derived from retrieve_fn.
    FAITHFULNESS_TOP_N = 5
    FAITHFULNESS_CHARS = 1500
    FAITHFULNESS_MAX_CONTEXT = 8000

    def __init__(self, judge_model: str = "gpt-4o-mini", judge_backend: str = "openai",
                 ollama_base_url: str = "http://localhost:11434"):
        self.judge_model = judge_model
        self.judge_backend = judge_backend
        self.ollama_base_url = ollama_base_url
        self._judge = None

    def _get_judge(self):
        if self._judge is not None:
            return self._judge
        if self.judge_backend == "openai":
            from openai import OpenAI
            self._judge = OpenAI()
        elif self.judge_backend == "ollama":
            from langchain_ollama.llms import OllamaLLM
            self._judge = OllamaLLM(
                model=self.judge_model, base_url=self.ollama_base_url,
                timeout=300, temperature=0.0, num_predict=16, reasoning=False,
            )
        return self._judge

    def _judge_score(self, prompt: str) -> Optional[float]:
        """Send a prompt to the judge and parse the first number as a 0–1 score."""
        try:
            judge = self._get_judge()
            if self.judge_backend == "openai":
                response = judge.chat.completions.create(
                    model=self.judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=10,
                ).choices[0].message.content
            else:
                response = judge.invoke(prompt)
            for token in str(response).strip().split():
                try:
                    return max(0.0, min(1.0, float(token.strip(".,;:()[]"))))
                except ValueError:
                    continue
        except Exception as e:
            logger.warning("Judge call failed: %s", e)
        return None

    def evaluate_faithfulness(self, question: str, answer: str, context: str) -> Optional[float]:
        prompt = (
            "Rate how faithfully this answer is grounded in the given context: 1.0 if every "
            "claim is supported by the context, 0.0 if it is unsupported or contradicted. "
            "An answer that correctly says the information is not in the context counts as "
            "faithful. Return only a number between 0.0 and 1.0.\n\n"
            f"Context: {context[: self.FAITHFULNESS_MAX_CONTEXT]}\n\n"
            f"Question: {question}\n\n"
            f"Answer: {answer}"
        )
        return self._judge_score(prompt)

    def evaluate_answer_relevancy(self, question: str, answer: str) -> Optional[float]:
        prompt = (
            "Rate how well this answer addresses the question. "
            "Return only a number between 0.0 and 1.0.\n\n"
            f"Question: {question}\n\n"
            f"Answer: {answer}"
        )
        return self._judge_score(prompt)

    def evaluate_answer_correctness(
        self, question: str, answer: str, ground_truth: str
    ) -> Optional[float]:
        """Judge-scored factual agreement between the answer and the reference answer."""
        prompt = (
            "Compare the candidate answer with the reference answer. Rate how factually "
            "correct and complete the candidate is relative to the reference "
            "(1.0 = all key facts match with no contradictions, 0.0 = wrong or contradicts "
            "the reference). Return only a number between 0.0 and 1.0.\n\n"
            f"Question: {question}\n\n"
            f"Reference answer: {ground_truth}\n\n"
            f"Candidate answer: {answer}"
        )
        return self._judge_score(prompt)

    def evaluate_context_relevance(
        self, question: str, context: str, ground_truth: str
    ) -> Optional[bool]:
        """Judge whether one retrieved context helps arrive at the reference answer."""
        prompt = (
            "Decide whether the retrieved context contains information useful for "
            "arriving at the reference answer to the question. "
            "Return only 1 if it is useful, or 0 if it is not.\n\n"
            f"Question: {question}\n\n"
            f"Reference answer: {ground_truth}\n\n"
            f"Retrieved context: {context[:1500]}"
        )
        score = self._judge_score(prompt)
        return None if score is None else score >= 0.5

    def evaluate_context_precision(
        self, item: EvalQuestion, contexts: List[Dict[str, Any]]
    ) -> Optional[float]:
        """Rank-aware context precision.

        Uses page labels when ``relevant_pages`` is given (a context is relevant if
        any of its pages is a labelled page). Otherwise falls back to an LLM judge
        against the reference answer, scoring only contexts that have text.
        """
        if not contexts:
            return None
        if item.relevant_pages:
            gold = set(item.relevant_pages)
            return average_precision([bool(gold & set(c["pages"])) for c in contexts])
        if item.ground_truth:
            relevance = []
            for c in contexts:
                if not c["text"].strip():
                    continue
                verdict = self.evaluate_context_relevance(
                    item.question, c["text"], item.ground_truth
                )
                if verdict is None:
                    return None  # judge unavailable; don't report a partial score
                relevance.append(verdict)
            return average_precision(relevance)
        return None

    def _faithfulness_context(self, contexts: List[Dict[str, Any]]) -> str:
        texts = [
            c["text"][: self.FAITHFULNESS_CHARS]
            for c in contexts[: self.FAITHFULNESS_TOP_N]
            if c["text"].strip()
        ]
        return "\n---\n".join(texts)

    def run_evaluation(
        self,
        qa_fn: Callable[[str], str],
        test_questions: List[Union[str, Dict[str, Any], EvalQuestion]],
        context_fn: Optional[Callable[[str], str]] = None,
        retrieve_fn: Optional[Callable[[str], List[Any]]] = None,
    ) -> List[EvalResult]:
        """Evaluate a QA callable.

        Args:
            qa_fn: question -> answer string, or {"answer": str, "contexts": [...]} where
                contexts are what the generator saw (preferred for faithfulness).
                End-to-end; timed as generation_time_ms.
            test_questions: strings or dicts with optional ground_truth / relevant_pages.
            context_fn: optional question -> context string for the faithfulness judge.
            retrieve_fn: optional question -> ranked list of retrieved contexts, each a
                dict {"text": str, "pages": [int]} (or str / Document). Timed as
                retrieval_time_ms and used for context precision and page hit rate.
                Also supplies faithfulness context when context_fn is not given.
        """
        results = []
        for raw_item in test_questions:
            item = EvalQuestion.from_any(raw_item)
            question = item.question

            contexts: List[Dict[str, Any]] = []
            retrieval_time = 0.0
            if retrieve_fn is not None:
                t0 = time.perf_counter()
                contexts = _normalize_contexts(retrieve_fn(question))
                retrieval_time = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            raw_answer = qa_fn(question)
            gen_time = (time.perf_counter() - t0) * 1000
            used_contexts = None
            if isinstance(raw_answer, dict):
                answer = str(raw_answer.get("answer", ""))
                if raw_answer.get("contexts") is not None:
                    used_contexts = _normalize_contexts(raw_answer["contexts"])
            else:
                answer = str(raw_answer)

            if context_fn is not None:
                context = context_fn(question)
            elif used_contexts is not None:
                context = "\n---\n".join(c["text"] for c in used_contexts if c["text"].strip())
            else:
                context = self._faithfulness_context(contexts)
            faithfulness = (
                self.evaluate_faithfulness(question, answer, context) if context else None
            )
            relevancy = self.evaluate_answer_relevancy(question, answer)

            correctness = f1 = None
            if item.ground_truth:
                correctness = self.evaluate_answer_correctness(
                    question, answer, item.ground_truth
                )
                f1 = token_f1(answer, item.ground_truth)

            precision = (
                self.evaluate_context_precision(item, contexts) if retrieve_fn else None
            )
            retrieved_pages = [c["pages"] for c in contexts]
            page_hit = page_recall = mrr = None
            if item.relevant_pages and retrieve_fn is not None:
                page_hit, page_recall, mrr = page_retrieval_metrics(
                    item.relevant_pages, retrieved_pages
                )

            overall = _mean([faithfulness, relevancy, correctness, precision])

            results.append(
                EvalResult(
                    question=question,
                    answer=answer,
                    ground_truth=item.ground_truth,
                    retrieval_time_ms=retrieval_time,
                    generation_time_ms=gen_time,
                    faithfulness=faithfulness,
                    answer_relevancy=relevancy,
                    context_precision=precision,
                    overall_score=overall,
                    answer_correctness=correctness,
                    answer_f1=f1,
                    relevant_pages=list(item.relevant_pages),
                    retrieved_pages=retrieved_pages,
                    page_hit=page_hit,
                    page_recall=page_recall,
                    mrr=mrr,
                )
            )
        return results


class AblationStudy:
    """Run and compare multiple pipeline configurations."""

    def __init__(self, evaluator: RAGEvaluator,
                 test_questions: List[Union[str, Dict[str, Any], EvalQuestion]]):
        self.evaluator = evaluator
        self.test_questions = [EvalQuestion.from_any(q) for q in test_questions]
        self.runs: List[AblationRun] = []

    def add_run(
        self,
        name: str,
        description: str,
        qa_fn: Callable[[str], str],
        context_fn: Optional[Callable[[str], str]] = None,
        retrieve_fn: Optional[Callable[[str], List[Any]]] = None,
    ) -> AblationRun:
        results = self.evaluator.run_evaluation(
            qa_fn, self.test_questions, context_fn, retrieve_fn=retrieve_fn
        )

        run = AblationRun(name=name, description=description, results=results)
        run.avg_faithfulness = _mean([r.faithfulness for r in results])
        run.avg_relevancy = _mean([r.answer_relevancy for r in results]) or 0.0
        run.avg_overall = _mean([r.overall_score for r in results]) or 0.0
        run.avg_latency_ms = _mean([r.generation_time_ms for r in results]) or 0.0
        run.avg_context_precision = _mean([r.context_precision for r in results])
        run.avg_precision = run.avg_context_precision or 0.0
        run.avg_correctness = _mean([r.answer_correctness for r in results])
        run.avg_answer_f1 = _mean([r.answer_f1 for r in results])
        run.avg_page_hit = _mean([r.page_hit for r in results])
        run.avg_page_recall = _mean([r.page_recall for r in results])
        run.avg_mrr = _mean([r.mrr for r in results])
        if retrieve_fn is not None:
            run.avg_retrieval_ms = _mean([r.retrieval_time_ms for r in results])

        self.runs.append(run)
        return run

    def summary_table(self) -> str:
        def fmt(value: Optional[float], width: int, spec: str = ".3f", suffix: str = "") -> str:
            if value is None:
                return f"{'N/A':>{width}}"
            return f"{format(value, spec) + suffix:>{width}}"

        header = (
            f"{'Configuration':<30} {'Faithfulness':>13} {'Relevancy':>10} "
            f"{'Correct':>8} {'F1':>6} {'CtxPrec':>8} {'PageHit':>8} {'Recall':>7} {'MRR':>6} "
            f"{'Overall':>8} {'Retrieval':>10} {'Latency':>10}"
        )
        lines = [header, "-" * len(header)]
        for run in self.runs:
            # "N/A" marks metrics that were never measured (no context/reference/labels)
            lines.append(
                f"{run.name:<30} {fmt(run.avg_faithfulness, 13)} "
                f"{run.avg_relevancy:>10.3f} "
                f"{fmt(run.avg_correctness, 8)} {fmt(run.avg_answer_f1, 6, '.2f')} "
                f"{fmt(run.avg_context_precision, 8)} {fmt(run.avg_page_hit, 8, '.2f')} "
                f"{fmt(run.avg_page_recall, 7, '.2f')} {fmt(run.avg_mrr, 6, '.2f')} "
                f"{run.avg_overall:>8.3f} "
                f"{fmt(run.avg_retrieval_ms, 10, '.0f', 'ms')} "
                f"{run.avg_latency_ms:>8.0f}ms"
            )
        return "\n".join(lines)

    def save_results(self, path: str):
        data = []
        for run in self.runs:
            run_data = {
                "name": run.name,
                "description": run.description,
                "avg_faithfulness": run.avg_faithfulness,
                "avg_relevancy": run.avg_relevancy,
                "avg_correctness": run.avg_correctness,
                "avg_answer_f1": run.avg_answer_f1,
                "avg_context_precision": run.avg_context_precision,
                "avg_page_hit": run.avg_page_hit,
                "avg_page_recall": run.avg_page_recall,
                "avg_mrr": run.avg_mrr,
                "avg_overall": run.avg_overall,
                "avg_retrieval_ms": run.avg_retrieval_ms,
                "avg_latency_ms": run.avg_latency_ms,
                "results": [asdict(r) for r in run.results],
            }
            data.append(run_data)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
