# Multimodal RAG for textbooks

Ask questions about a PDF textbook, including its equations, tables, figures and worked
examples, and get answers with page citations. Everything runs locally on one laptop with an
8 GB GPU, using a 4-billion-parameter model through Ollama. Nothing leaves the machine.

**How well it works.** On a physics textbook it was not built on (OpenStax *University
Physics Volume 1*), it answers **36.7 of 40** questions correctly (mean of 3 runs), and
declines all 8 questions the book cannot answer, in about 10 s per question. A plain
"naive RAG" with the same model gets 32.3 of 40 on the same questions. On 40 questions that
difference is not statistically significant. On a final test set of 145 questions about two
more unseen books, written by another model and run once, it gets **124 (86 %)** as first
scored, **126 (87 %)** after a scorer fix (one of those two is a wrong answer the scorer
still passes), against naive RAG's 118, and declines all 20 unanswerable questions. Where the pipeline clearly pays
off is books whose PDF text is hard to read (maths in symbol fonts, drawn formulas,
tables). How every number was measured, and what was tried and dropped:
[docs/RESULTS_AND_DECISIONS.md](docs/RESULTS_AND_DECISIONS.md).

**New to the project?** Read [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) first. It explains
every step in plain words and says where the code for each step is.

## Architecture

```
INDEXING (once per book)                         ANSWERING (seconds)

PDF                                              question
 ├ trim hidden print margins, straighten          ├ names "Eq. 2.7", "Table B.2", "Example 5.21"? fetch it
 │ sideways pages                                 ├ meaning search (bge-m3) + keyword search (BM25)
 ├ layout model (YOLOX) finds boxes               ├ combine rankings (weighted RRF)
 ├ boxes filled with the PDF's own characters     ├ rerank (bge-reranker-v2-m3); tables shown with the
 │ (symbol fonts decoded; OCR only for scans)     │ rows that match the question
 ├ sections from bookmarks or numbered headings   ├ join the parts of a worked example
 ├ vision model: equations -> LaTeX, tables ->    ├ keep within a context budget
 │ Markdown, figure descriptions, drawn maths;    ├ the model writes any calculation as code;
 │ each checked against the printed characters    │ code computes it
 └ chunks that keep equations, their explanations └ qwen3.5:4b answers from numbered sources [S1]..,
   and worked examples together                     sees retrieved figures, or says it cannot find it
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

## Use your own PDF

No book is included. Use any textbook PDF that has real text in it (not only scanned
pictures), or download the open books used for testing:

```bash
python scripts/get_open_book.py --all    # OpenStax University Physics Vol. 1 and 2, Simple Nature
```

Then:

| I want to ... | Command |
|---|---|
| check the book's fonts first | `python scripts/inspect_fonts.py book.pdf` |
| estimate indexing time | `python scripts/index_pdf.py book.pdf --calibrate 40` |
| index the book (resumable; about 1–3 h for 600–1,100 pages) | `python scripts/index_pdf.py book.pdf` |
| ask one question and see every step | `python scripts/ask.py "What does Eq. 2.7 state?" --context` |
| open the web app | `streamlit run src/ui/app.py` |
| see how a page was read | `python scripts/inspect_page.py book.pdf 66 --out page.png` |
| see where the right page got lost | `python scripts/trace_search.py --only "Navier" -v` |
| run the tests | `pytest tests/` |

Indexing saves each group of 40 pages and every model answer as it goes. If it stops, run the
same command again.

Most books work as they are. A few conventions differ from book to book (maths drawn as
shapes instead of characters, where the homework is, how a worked example starts and ends).
They go in a small **book profile**, `configs/books/<pdf name>.yaml`, set up from checks of
the PDF in about 15 minutes: see [configs/books/README.md](configs/books/README.md) and
"Using another book" in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

### Docker

Ollama runs on the host; the container reaches it through `OLLAMA_BASE_URL`
(default `http://host.docker.internal:11434`).

```bash
docker build -t multimodal-rag .
docker run -p 8501:8501 -v rag-data:/app/data multimodal-rag
# Linux: add --add-host=host.docker.internal:host-gateway
```

## Results

Correct answers, mean of 3 runs (range in brackets). Details:
[docs/RESULTS_AND_DECISIONS.md](docs/RESULTS_AND_DECISIONS.md).

| Book and question set | Naive RAG | This pipeline |
|---|---|---|
| **Held-out**: OpenStax *University Physics Vol. 1*, 40 questions, frozen before the pipeline read the book | 32.3 (31–34) | **36.7 (36–37)** |
| **Test**: *University Physics Vol. 2*, 85 questions by another model, run once | 61 | **67** |
| **Test**: *Simple Nature* (LaTeX, different publisher), 60 questions, run once | 57 | **57** |
| Second development set: Vol. 1, other pages, 134 questions | 107 (1 run) | 122.0 (120–125) |
| Development book: 783-page fluid mechanics book (copyrighted, not included), 101 questions | 53.7 (52–55) | 101.0 (101–101) |

* **The development book was used to build the pipeline.** Every failure on it was read and
  fixed, so its 101 of 101 shows what the fixes do on that book, not the system's accuracy.
  Its maths is set in symbol fonts that plain PDF text gets wrong, which is why naive RAG
  does so badly there.
* **Every question set also has questions the book cannot answer.** The pipeline declined
  all of them in every run except one (9 of 10, a rejected candidate change).
* **Search is not the bottleneck.** A page with the answer is among the 5 sources the model
  gets for 97–99 % of the questions. Most remaining errors are reasoning and arithmetic;
  the calculator step (the model writes the calculation as code, code computes it) gained
  7 of 134 on the second development set.

How it is measured: code checks that every required fact (the book's value or term) is in
the answer, numbers matching if they round to the key; 3 runs per setting; Wilson intervals
and exact McNemar tests between settings (`eval/report.py`). Every run is saved in
`eval/runs/`.

## Configuration

Every setting is in `configs/default.yaml`, with a comment. Override the file with
`RAG_CONFIG` and the Ollama address with `OLLAMA_BASE_URL`. To try a setting in an
evaluation without editing files, add `--set section.key=value`.

| Section | Main settings |
|---|---|
| `models` | `embedding`, `reranker`, `text_llm`, `vision_llm`, `answer_llm`, `grader_llm`, `colpali` |
| `retrieval` | `rerank_top_k` (sources per answer), `min_rerank_score`, `exact_references`, `whole_examples`, `table_rows`, `max_context_chars`, `top_k`, `candidate_k` |
| `chunking` | parent and child sizes |
| `pdf_parsing` | `min_image_side`, `pages_per_chunk` |
| `generation` | `answer_style` (`[calculator]` by default), `temperature`, `max_tokens`, `num_ctx` |
| `agent` | CRAG retries and thresholds |

## Project structure

```
src/
  retriever/
    parsing.py            pages -> structured document (sections, captions, roles)
    layout_parser.py      layout boxes, characters into boxes, reading order
    native_text.py        the PDF's own characters: lines, sub/superscripts
    glyph_maps.py         symbol-font decoding
    book_profile.py       the few conventions that differ between books
    enrichment.py         vision model + automatic checks
    chunking.py           chunks that keep equations and examples together
    hybrid_retriever.py   index, search, reranking, look-ups, context assembly
    colpali_retriever.py  optional page-picture retrieval
  generation/
    qa.py                 prompt, numbered sources, answer
    calculator.py         the model's calculation, computed by code (arithmetic only)
  agent/                  optional CRAG loop (LangGraph)
  evaluation/             scoring by required facts, naive baselines
  ui/app.py               Streamlit app
scripts/                  get_open_book, index_pdf, ask, trace_search, inspect_page, inspect_fonts
configs/                  default.yaml, books/ (book profiles)
eval/                     question sets, run scripts, report, saved runs
docs/                     HOW_IT_WORKS.md, RESULTS_AND_DECISIONS.md
tests/                    pytest
```

## License

The code is MIT licensed.

The question sets quote short facts from the books they test, and are shared under those
books' licenses: OpenStax *University Physics* Volumes 1 and 2 (Ling, Sanny and Moebs;
CC BY-NC-SA 4.0; free at [openstax.org](https://openstax.org)) and *Simple Nature* by
Benjamin Crowell (CC BY-SA; free at [archive.org](https://archive.org/details/simple_nature)).
No book is included in this repository.
