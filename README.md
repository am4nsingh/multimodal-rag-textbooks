# Multimodal RAG Pipeline

Ask questions about a PDF textbook, including its equations, tables and figures, and get
answers with page citations. Everything runs locally on one laptop with an 8 GB GPU, using a
4-billion-parameter model through Ollama. Nothing leaves the machine.

On the 783-page fluid mechanics book in this repository it answers **100** of 101 test
questions fully correctly and declines **all 16** questions the book cannot answer, in about
**6–7 s** per question. See [docs/RESULTS_AND_DECISIONS.md](docs/RESULTS_AND_DECISIONS.md).

**New to the project?** Read [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) first. It explains every
step in plain words and says where the code for each step is.

## Architecture

```
INDEXING (once per book)                         ANSWERING (seconds)

PDF                                              question
 ├ trim hidden print margins, straighten          ├ names "Eq. 2.7", "Table B.2", "Example 5.21"? fetch it
 │ sideways pages                                 ├ meaning search (bge-m3) + keyword search (BM25)
 ├ layout model (YOLOX) finds boxes               ├ combine rankings (weighted RRF)
 ├ boxes filled with the PDF's own characters     ├ rerank (bge-reranker-v2-m3); tables shown with the
 │ (symbol fonts decoded; OCR only for scans)     │ rows that match the question
 ├ sections from bookmarks; captions; context     ├ join the parts of a worked example
 ├ vision model: equations -> LaTeX, tables ->    ├ keep within a context budget
 │ Markdown, figure descriptions; every equation  └ qwen3.5:4b answers from numbered sources [S1]..,
 │ and table checked against the printed chars      sees retrieved figures, or says it cannot find it
 └ chunks that keep equations, their explanations
   and worked examples together
```

Optional modes: **CRAG** (grades what was found and searches again; slower, same accuracy
here) and **ColPali** (searches pictures of whole pages).

## Setup

```bash
pip install -e "."            # core
pip install -e ".[colpali]"   # + ColPali page-picture retrieval
pip install -e ".[all]"       # + evaluation and development tools
ollama pull qwen3.5:4b
```

Also needed: Python 3.10+, [Ollama](https://ollama.com), Tesseract (only for scanned pages)
and Poppler (only for ColPali). The first run downloads `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`
and the YOLOX layout model from Hugging Face.

Run only **one** Ollama server. On Windows the `ollama` command also starts the desktop app's
server, and two servers competing for the GPU make everything slow.

## Usage

| I want to ... | Command |
|---|---|
| index a book (resumable; about 2 h 20 min for 783 pages the first time) | `python scripts/index_pdf.py sample.pdf` |
| estimate indexing time first | `python scripts/index_pdf.py sample.pdf --calibrate 40` |
| ask one question and see every step | `python scripts/ask.py "What does Eq. 2.7 state?" --context` |
| open the web app | `streamlit run src/ui/app.py` |
| see where the right page got lost | `python scripts/trace_search.py --only "Navier" -v` |
| see how a page was read | `python scripts/inspect_page.py sample.pdf 66 --out page.png` |
| check a new book's symbol fonts | `python scripts/inspect_fonts.py book.pdf` |
| score the system (about 14 min for 117 questions) | `python -m src.evaluation.quick_eval --questions eval/questions_book_hard.json --name my_run` |
| try a setting without editing files | add `--set retrieval.rerank_top_k=3` |
| run the settings comparison | `bash eval/run_experiments.sh`, then `python eval/rescore.py` |
| run the tests | `pytest tests/` |

Indexing saves each group of 40 pages and every model answer as it goes. If it stops, run the
same command again. A later rebuild that only changes chunking or storage takes minutes.

### Docker

Ollama runs on the host; the container reaches it through `OLLAMA_BASE_URL`
(default `http://host.docker.internal:11434`).

```bash
docker build -t multimodal-rag .
docker run -p 8501:8501 -v rag-data:/app/data multimodal-rag
# Linux: add --add-host=host.docker.internal:host-gateway
```

## Results

| Setting | Answerable correct (of 101) | Declined when not in book (of 16) | Text given to the model (characters) | Seconds per question |
|---|---|---|---|---|
| **5 sources (default)** | **99 (98 %)** | **16** | 8,300 | 6.7 |
| 3 sources | 97 (96 %) | 16 | 5,500 | 5.9 |
| 2 sources | 94 (93 %) | 16 | 3,900 | 5.0 |
| 5 sources, trimmed | 91 (90 %) | 16 | 5,000 | 6.1 |
| 3 sources, trimmed | 89 (88 %) | 16 | 3,200 | 5.4 |
| 5 sources, examples not joined | 98 (97 %) | 16 | 8,100 | 7.0 |
| 5 sources, no table rows | 94 (93 %) | 16 | 8,200 | 6.4 |

The default is 5 sources, no trimming. All unanswerable questions are declined at every setting.
This comparison was measured before the appendix-example fix; the default now gets 100 of
101 (6.2 s per question).

Test sets: `eval/questions_book.json` (47 questions, written during development) and
`eval/questions_book_hard.json` (70 questions from randomly chosen pages, scored before the
fixes they led to). Each lists the facts a correct answer must contain; code checks them.
Details, failures and the research behind each choice are in
[docs/RESULTS_AND_DECISIONS.md](docs/RESULTS_AND_DECISIONS.md).

## Configuration

Every setting is in `configs/default.yaml`, with a comment. Override the file with
`RAG_CONFIG` and the Ollama address with `OLLAMA_BASE_URL`.

| Section | Main settings |
|---|---|
| `models` | `embedding`, `reranker`, `text_llm`, `vision_llm`, `grader_llm`, `colpali` |
| `retrieval` | `rerank_top_k` (sources per answer), `min_rerank_score`, `exact_references`, `whole_examples`, `table_rows`, `max_context_chars`, `trim_passages`, `top_k`, `candidate_k` |
| `chunking` | parent and child sizes |
| `pdf_parsing` | `min_image_side`, `pages_per_chunk` |
| `generation` | `temperature`, `max_tokens`, `num_ctx` |
| `agent` | CRAG retries and thresholds |

## Project structure

```
src/
  retriever/
    parsing.py            pages -> structured document (sections, captions, roles)
    layout_parser.py      layout boxes, characters into boxes, reading order
    native_text.py        the PDF's own characters: lines, sub/superscripts
    glyph_maps.py         symbol-font decoding
    enrichment.py         vision model + automatic checks
    chunking.py           chunks that keep equations and examples together
    hybrid_retriever.py   index, search, reranking, look-ups, context assembly
    colpali_retriever.py  optional page-picture retrieval
  generation/qa.py        prompt, numbered sources, answer
  agent/                  optional CRAG loop (LangGraph)
  evaluation/quick_eval.py  scoring by required facts
  ui/app.py               Streamlit app
scripts/                  index_pdf, ask, trace_search, inspect_page, inspect_fonts
configs/default.yaml
eval/                     question sets, experiment script, saved runs
docs/                     HOW_IT_WORKS.md, RESULTS_AND_DECISIONS.md
tests/                    pytest
```

## License

MIT
