"""Build the hybrid (and optionally ColPali) index for a PDF from the command line.

Long documents take hours to index on a laptop, so do it here instead of in the
Streamlit app. Work is saved as it goes: each finished page chunk is saved to disk
and each figure/table summary is cached. If the run stops (crash, reboot, Ctrl+C),
run the same command again and it resumes at the next unfinished chunk.

Examples:
    # Time the first 40 pages and project the full run on this machine
    python scripts/index_pdf.py sample.pdf --calibrate 40

    # Full hybrid index (resumable), then the ColPali page index
    python scripts/index_pdf.py sample.pdf --colpali

    # Only the ColPali page index
    python scripts/index_pdf.py sample.pdf --colpali-only

The app picks up the finished index automatically (same PDF file, same config).
Ollama must be running with the configured models pulled.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.llm import make_llm  # noqa: E402


def fmt_duration(seconds: float) -> str:
    seconds = int(round(max(0.0, seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def keep_awake(enable: bool) -> None:
    """Stop Windows from sleeping on idle while this process runs (lid close still sleeps)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        flags = es_continuous | (es_system_required if enable else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:  # best effort only
        pass


def gpu_ok() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


class ProgressPrinter:
    """Prints one line per chunk with throughput and an ETA from chunks done in this run."""

    def __init__(self):
        self.start = time.perf_counter()
        self.work_seconds = 0.0   # parse + summaries, chunks processed in this run only
        self.work_pages = 0
        self.work_parse_seconds = 0.0
        self.work_summary_seconds = 0.0
        self.work_images = 0
        self.work_tables = 0
        self.parse_seconds = 0.0
        self.summary_seconds = 0.0
        self.images = 0
        self.tables = 0
        self.small_skipped = 0
        self.failures = 0
        self.equations = 0
        self.equations_verified = 0
        self.last = None

    def __call__(self, info: dict) -> None:
        self.last = info
        pages = info["last_page"] - info["first_page"] + 1
        chunk_seconds = info["parse_seconds"] + info["summarize_seconds"]
        # A resumed chunk whose summaries were all cached costs ~0 s; one whose
        # summaries were redone is real work and counts toward the rate.
        if not info["resumed"]:
            self.work_seconds += chunk_seconds
            self.work_pages += pages
            self.work_parse_seconds += info["parse_seconds"]
            self.work_summary_seconds += info["summarize_seconds"]
            self.work_images += info["images"]
            self.work_tables += info["tables"]
        self.parse_seconds += info["parse_seconds"]
        self.summary_seconds += info["summarize_seconds"]
        self.images += info["images"]
        self.tables += info["tables"]
        self.small_skipped += info["small_images_skipped"]
        self.failures += info["failures"]
        self.equations += info["equations"]
        self.equations_verified += info["equations_verified"]

        remaining = info["target_pages"] - info["last_page"]
        pct = 100.0 * info["last_page"] / max(1, info["target_pages"])
        if self.work_pages:
            rate = self.work_seconds / self.work_pages
            eta = rate * remaining
            finish = time.strftime("%H:%M", time.localtime(time.time() + eta))
            eta_txt = f"{rate:.1f} s/page, ETA {fmt_duration(eta)} (~{finish})"
        else:
            eta_txt = "ETA after the first newly processed chunk"
        state = "resumed" if info["resumed"] else f"parsed {fmt_duration(info['parse_seconds'])}"
        print(
            f"[{info['chunk']:>3}/{info['num_chunks']}] pages {info['first_page']:>4}-"
            f"{info['last_page']:<4} {state}, vision {fmt_duration(info['summarize_seconds'])}"
            f" | {info['equations_verified']}/{info['equations']} equations ok, "
            f"{info['images']} figs, {info['tables']} tables, {info['failures']} failed"
            f" | {pct:5.1f}% | elapsed {fmt_duration(time.perf_counter() - self.start)}, {eta_txt}",
            flush=True,
        )


def run_calibration(args, config) -> int:
    from src.retriever.hybrid_retriever import HybridRetrieverPipeline
    from src.retriever.parsing import pdf_page_count

    total_pages = pdf_page_count(args.pdf)
    text_llm, vision_llm = make_llm(config, "text"), make_llm(config, "vision")
    pipeline = HybridRetrieverPipeline(config)
    pipeline._check_llms(text_llm, vision_llm)

    printer = ProgressPrinter()
    print(f"Calibrating on the first {args.calibrate} of {total_pages} pages "
          f"({config['pdf_parsing'].get('pages_per_chunk', 40)} pages per chunk)...", flush=True)
    pipeline.parse_and_enrich(args.pdf, text_llm, vision_llm,
                                 page_limit=args.calibrate, progress=printer)
    info = printer.last
    if info is None:
        print("Nothing was processed.")
        return 1
    done_through = info["last_page"]
    pages = printer.work_pages
    if not pages:
        print(f"Pages 1-{done_through} were already processed by an earlier run, so there is "
              f"nothing to time. Use --calibrate {done_through + 40} to time the next chunk.")
        return 0

    # Only chunks parsed in this run are timed (resumed ones cost ~0 s).
    per_page_parse = printer.work_parse_seconds / pages
    per_page_sum = printer.work_summary_seconds / pages
    per_page = per_page_parse + per_page_sum
    remaining = total_pages - done_through
    print()
    print(f"Calibration on {pages} newly processed pages (through page {done_through}):")
    print(f"  layout parsing : {fmt_duration(printer.work_parse_seconds)} "
          f"({per_page_parse:.1f} s/page)")
    print(f"  equations      : {printer.equations_verified} of {printer.equations} verified")
    print(f"  vision model   : {fmt_duration(printer.work_summary_seconds)} "
          f"({per_page_sum:.1f} s/page; {printer.work_images} figures, "
          f"{printer.work_tables} tables)")
    print(f"  figures/page   : {printer.work_images / pages:.2f}")
    print(f"  small skipped  : {printer.small_skipped}")
    print(f"  failed         : {printer.failures}")
    print(f"Projected remaining {remaining} pages: ~{fmt_duration(per_page * remaining)} "
          f"(full book ~{fmt_duration(per_page * total_pages)}).")
    print("These pages are saved; the full run continues after them.")
    print("Figure density varies across the book, so treat this as +/-30%.")
    return 0


def run_hybrid(args, config) -> int:
    from src.retriever.hybrid_retriever import HybridRetrieverPipeline

    text_llm, vision_llm = make_llm(config, "text"), make_llm(config, "vision")
    pipeline = HybridRetrieverPipeline(config)
    printer = ProgressPrinter()
    print(f"Indexing {args.pdf} (hybrid). Safe to stop; rerun the same command to resume.",
          flush=True)
    t0 = time.perf_counter()
    stats = pipeline.build_index(args.pdf, text_llm, vision_llm, force=args.force,
                                 progress=printer)
    failures = stats.get("failures", 0)
    print()
    print(f"Hybrid index {'reused (already complete)' if stats.get('cached') else 'built'} "
          f"in {fmt_duration(time.perf_counter() - t0)}:")
    for key in ("source_id", "text_chunks", "child_chunks", "equations", "equations_verified",
                "equations_unchecked", "texts_transcribed", "texts_rejected",
                "tables", "tables_verified", "images", "references", "small_images_skipped",
                "failures", "images_unindexed"):
        if key in stats:
            print(f"  {key:<24}{stats[key]}")
    if failures:
        print(f"\n{failures} model calls failed (those items keep their plain text). "
              "Rerun the same command to retry just those.")
        return 2
    print("\nNo failed model calls.")
    return 0


def free_gpu(config) -> None:
    """Release GPU memory before ColPali (~6 GB): torch caches and Ollama's loaded models."""
    import gc
    import json
    import urllib.request

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    base = config.get("ollama_base_url", "http://localhost:11434").rstrip("/")
    models = {config["models"].get(k) for k in ("text_llm", "vision_llm", "grader_llm")}
    for model in filter(None, models):
        try:
            req = urllib.request.Request(
                f"{base}/api/generate",
                data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=30).read()
        except Exception:
            pass  # not loaded / server down: nothing to free


def run_colpali(args, config) -> int:
    from src.retriever.colpali_retriever import ColPaliRetriever

    free_gpu(config)
    cfg = config.get("colpali", {})
    print(f"Indexing {args.pdf} (ColPali page embeddings)...", flush=True)
    t0 = time.perf_counter()
    retriever = ColPaliRetriever(model_name=config["models"]["colpali"],
                                 store_dir=config["paths"].get("colpali_dir", "./data/colpali"))
    n = retriever.index_pdf(args.pdf, dpi=cfg.get("dpi", 100),
                            batch_size=cfg.get("batch_size", 1), force=args.force)
    print(f"ColPali: {n} pages indexed in {fmt_duration(time.perf_counter() - t0)}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", help="Path to the PDF")
    parser.add_argument("--calibrate", type=int, metavar="N",
                        help="Only process the first N pages and project the full run time")
    parser.add_argument("--colpali", action="store_true",
                        help="Also build the ColPali page index after the hybrid index")
    parser.add_argument("--colpali-only", action="store_true",
                        help="Only build the ColPali page index")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if a complete index exists (saved parse chunks "
                             "and cached summaries are still reused)")
    parser.add_argument("--config", help="Config YAML (default: configs/default.yaml)")
    parser.add_argument("--log-file", default="logs/index_pdf.log",
                        help="Detailed log file (default: logs/index_pdf.log)")
    args = parser.parse_args()

    if not Path(args.pdf).is_file():
        parser.error(f"PDF not found: {args.pdf}")
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8")],
    )
    # This project's warnings (e.g. a failed summary) also go to the console; third-party
    # noise (pdfminer prints thousands of colour-space warnings) stays in the log file.
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.addFilter(lambda record: record.name.startswith("src."))
    console.setFormatter(logging.Formatter("  ! %(message)s"))
    logging.getLogger().addHandler(console)

    config = load_config(args.config)
    if not args.colpali_only and not gpu_ok():
        print("WARNING: CUDA is not available. Layout parsing and Ollama will run on the CPU and "
              "take many times longer. If this machine has a GPU, reboot (or restart the driver) "
              "and check that Ollama shows the model on the GPU (`ollama ps`).", flush=True)
    keep_awake(True)
    try:
        if args.calibrate:
            return run_calibration(args, config)
        code = 0
        if not args.colpali_only:
            code = run_hybrid(args, config)
        if args.colpali or args.colpali_only:
            code = run_colpali(args, config) or code
        return code
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; rerun the same command to resume.")
        return 130
    finally:
        keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
