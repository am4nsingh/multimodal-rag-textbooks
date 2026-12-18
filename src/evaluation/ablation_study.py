"""
Ablation study runner.

Measures what each component contributes by running the same labelled
question set through different pipeline configurations:
- Hybrid retrieval (layout parsing + BM25/vector + rerank) with cited generation
- Hybrid + CRAG self-correction
- ColPali page retrieval + VLM generation

Usage:
    python -m src.evaluation.ablation_study --pdf eval/sample_subset.pdf \
        --questions eval/questions_subset.json --output eval/results_subset.json
"""

import argparse
import gc
import json
import logging
import time

import torch

from src.config import load_config
from src.evaluation.eval_runner import AblationStudy, EvalQuestion, RAGEvaluator

logger = logging.getLogger(__name__)


def _doc_context(doc) -> dict:
    from src.retriever.hybrid_retriever import rerank_text
    from src.retriever.parsing import pages_from_metadata

    return {"text": rerank_text(doc, max_chars=4000) if doc.metadata.get("data_type") != "text"
            else doc.page_content,
            "pages": pages_from_metadata(doc.metadata)}


class HybridRunner:
    """Hybrid pipeline + QA chain; retrieval is cached per question so the
    evaluator's retrieve_fn and qa_fn share one retrieval."""

    def __init__(self, pdf_path: str, config: dict):
        from src.generation.qa import MultimodalQAChain
        from src.llm import make_llm
        from src.retriever.hybrid_retriever import HybridRetrieverPipeline

        self.config = config
        self.text_llm = make_llm(config, "text")
        self.pipeline = HybridRetrieverPipeline(config)
        stats = self.pipeline.build_index(pdf_path, self.text_llm, make_llm(config, "vision"))
        print(f"  index: {stats}")
        self.chain = MultimodalQAChain(
            self.pipeline, self.text_llm, make_llm(config, "vision"),
            source_ids=[stats["source_id"]],
        )
        self._cache = {}

    def _docs(self, question: str):
        if question not in self._cache:
            self._cache[question] = self.chain.retrieve(question)
        return self._cache[question]

    def retrieve_fn(self, question: str):
        return [_doc_context(d) for d in self._docs(question)]

    def qa_fn(self, question: str):
        docs = self._docs(question)
        prep = self.chain.prepare_from_docs(question, docs)
        return {"answer": self.chain.generate(prep), "contexts": [_doc_context(d) for d in docs]}

    def crag_fn(self):
        from src.agent.graph import build_hybrid_graph, run_crag
        from src.llm import make_llm

        graph = build_hybrid_graph(self.chain, make_llm(self.config, "grader"), self.config)

        def qa_fn(question: str):
            out = run_crag(graph, question)
            return {"answer": out["answer"],
                    "contexts": [_doc_context(d) for d in out["relevant_docs"]]}
        return qa_fn


def make_colpali_fns(pdf_path: str, config: dict, questions):
    from src.generation.vlm import VLMGenerator
    from src.retriever.colpali_retriever import ColPaliRetriever

    cfg = config.get("colpali", {})
    k = cfg.get("top_k", 3)
    retriever = ColPaliRetriever(model_name=config["models"]["colpali"],
                                 store_dir=config["paths"].get("colpali_dir", "./data/colpali"))
    retriever.index_pdf(pdf_path, dpi=cfg.get("dpi", 100), batch_size=cfg.get("batch_size", 1))

    # Retrieve for every question up front, timing each, then free ColPali from the
    # GPU so the answering VLM and the judge fit (ColPali ~6 GB + VLM ~3 GB > 8 GB).
    cache, timings = {}, {}
    for q in questions:
        t0 = time.perf_counter()
        cache[q.question] = retriever.retrieve(q.question, k=k)
        timings[q.question] = time.perf_counter() - t0
    retriever.release()
    gc.collect()

    vlm = VLMGenerator(
        backend="ollama", model_name=config["models"]["vision_llm"],
        base_url=config.get("ollama_base_url"), timeout=config["generation"]["timeout"],
        max_tokens=config["generation"]["max_tokens"],
        max_image_side=cfg.get("max_image_side", 1400),
    )
    def results(question):
        return cache[question]

    def retrieve_fn(question):
        # Replay the real retrieval latency measured above.
        time.sleep(timings[question])
        return [{"text": "", "pages": [p]} for p, _, _ in results(question)]

    def qa_fn(question):
        res = results(question)
        answer = vlm.generate(question, [img for _, _, img in res],
                              page_numbers=[p for p, _, _ in res])
        # Page images have no text; faithfulness is not judged for this run.
        return {"answer": answer, "contexts": []}

    return qa_fn, retrieve_fn


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument("--pdf", required=True, help="Path to PDF document")
    parser.add_argument("--questions", required=True,
                        help="JSON list of questions (strings or {question, ground_truth, relevant_pages})")
    parser.add_argument("--output", default="ablation_results.json")
    parser.add_argument("--judge-model", default="qwen3.5:latest",
                        help="Judge model (use a different/stronger model than the generator)")
    parser.add_argument("--judge-backend", default="ollama", choices=["ollama", "openai"])
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N questions")
    parser.add_argument("--skip-crag", action="store_true")
    parser.add_argument("--skip-colpali", action="store_true")
    args = parser.parse_args()

    config = load_config()
    with open(args.questions, "r", encoding="utf-8") as f:
        questions = [EvalQuestion.from_any(q) for q in json.load(f)][: args.limit]

    evaluator = RAGEvaluator(judge_model=args.judge_model, judge_backend=args.judge_backend,
                             ollama_base_url=config.get("ollama_base_url"))
    study = AblationStudy(evaluator, questions)
    print(f"Ablation study: {len(questions)} questions")

    print("\n[hybrid] building / loading index...")
    runner = HybridRunner(args.pdf, config)
    print("[hybrid] evaluating...")
    study.add_run("Hybrid", "Layout parsing + BM25/vector + rerank, cited generation",
                  qa_fn=runner.qa_fn, retrieve_fn=runner.retrieve_fn)
    study.save_results(args.output)  # save after each run

    if not args.skip_crag:
        print("[hybrid+crag] evaluating...")
        study.add_run("Hybrid + CRAG", "Hybrid retrieval with graded, self-correcting retrieval",
                      qa_fn=runner.crag_fn(), retrieve_fn=runner.retrieve_fn)
        study.save_results(args.output)

    if not args.skip_colpali:
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[colpali] building / loading index...")
        try:
            qa_fn, retrieve_fn = make_colpali_fns(args.pdf, config, questions)
            print("[colpali] evaluating...")
            study.add_run("ColPali + VLM", "Vision-native page retrieval, VLM answers from page images",
                          qa_fn=qa_fn, retrieve_fn=retrieve_fn)
            study.save_results(args.output)
        except ImportError as e:
            print(f"[colpali] SKIPPED: colpali-engine not installed ({e})")
        except torch.cuda.OutOfMemoryError as e:
            print(f"[colpali] SKIPPED: out of GPU memory ({e})")

    print("\n" + study.summary_table())
    study.save_results(args.output)
    print(f"\nFull results saved to {args.output}")


if __name__ == "__main__":
    main()
