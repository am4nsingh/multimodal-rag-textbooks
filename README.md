# Multimodal RAG for textbooks

Ask a question about a PDF textbook and get an answer with page citations. It understands the
hard parts of a textbook too: equations, tables, figures and worked examples.

Everything runs on one laptop (8 GB GPU) with a small 4-billion-parameter model through
Ollama. No data leaves the machine.

## Why this is harder than normal RAG

Most RAG demos extract a PDF's text, cut it into chunks and search them. On a textbook that
breaks in three ways:

1. **The maths comes out wrong.** Many PDFs store maths in special fonts or draw it as
   shapes, so the extracted text has wrong or missing symbols.
2. **The meaning gets split.** An equation lands in one chunk and its explanation in
   another; a worked example is cut in half.
3. **Small models are bad at arithmetic.** Even with the right page, the answer's numbers
   are often wrong.

## What this project does about it

| Problem | Solution |
|---|---|
| Wrong maths | Reads the PDF's real characters and decodes symbol fonts. Where maths or tables are drawn, a vision model reads them, and each reading is checked against the printed characters. |
| Split meaning | Chunks keep an equation with its explanation and a worked example in one piece. Asking for "Eq. 2.7" or "Example 5.21" fetches it directly. |
| Finding the page | Hybrid search: meaning search (bge-m3) plus keyword search (BM25), combined, then reranked. |
| Bad arithmetic | A calculator step: the model writes the calculation as code, and the code computes it. |
| Made-up answers | Answers only from the retrieved pages, with citations, and says "I couldn't find this" otherwise. |

## Results

Tested on books the pipeline was **not** built on, with questions written by a different
model. "Naive RAG" is the standard approach (plain text, fixed chunks, top-5 search) with the
same answer model.

| Test | Naive RAG | This pipeline |
|---|---|---|
| *University Physics Vol. 1*: 40 questions, fixed before the pipeline saw the book (mean of 3 runs) | 29.3 / 40 | **36.7 / 40** |
| *University Physics Vol. 2* and *Simple Nature*: 145 questions, run once | 115 / 145 | **124 / 145 (86 %)** |
| Questions the book cannot answer | declined 19 of 20 | **declined 20 of 20** |

* The gain is largest on books whose PDF text is hard to read. On a book that sets its
  maths in symbol fonts, naive RAG got 54 of 101 and this pipeline 101 of 101. That book was
  used during development, so it shows what the fixes do, not general accuracy.
* On the 145-question test the lead over naive RAG is not yet statistically significant
  (p = 0.11). Most of it comes from worked examples with calculations.
* About 10 seconds per question.

## How it works

```
INDEXING (once per book)                    ANSWERING (about 10 s)

PDF                                         question
 │                                           │
 ├ find text, tables, figures, equations     ├ "Eq. 2.7" / "Example 5.21"? fetch it directly
 ├ read the PDF's real characters            ├ meaning search + keyword search, combined
 ├ vision model reads drawn maths and        ├ rerank, keep the best 5 sources
 │ tables; each result is checked            ├ model writes any calculation as code,
 └ chunks that keep equations and              │ code computes it
   worked examples whole                     └ answer with citations [S1], [S2] ...
```

## Quick start

You need Python 3.10+ and [Ollama](https://ollama.com).

```bash
pip install -e "."
ollama pull qwen3.5:4b

python scripts/get_open_book.py --all          # download the free test books (or use your own PDF)
python scripts/index_pdf.py book.pdf           # index a book: about 1-3 hours, can be resumed
python scripts/ask.py "What does Eq. 2.7 state?"
streamlit run src/ui/app.py                    # or use the web app
```

The first run downloads the search and layout models from Hugging Face. Tesseract is needed
only for scanned pages.

<details>
<summary>More commands, Docker and settings</summary>

| I want to ... | Command |
|---|---|
| check a book's fonts before indexing | `python scripts/inspect_fonts.py book.pdf` |
| estimate indexing time | `python scripts/index_pdf.py book.pdf --calibrate 40` |
| see every step of one answer | `python scripts/ask.py "your question" --context` |
| see how a page was read | `python scripts/inspect_page.py book.pdf 66 --out page.png` |
| see where the right page got lost in search | `python scripts/trace_search.py --only "Navier" -v` |
| run the tests | `pytest tests/` |
| install extras (ColPali page search, evaluation tools) | `pip install -e ".[all]"` |

**Other books.** Most books work as they are. A few conventions differ between books (maths
drawn as shapes, how a worked example starts and ends). They go in a short **book profile**,
`configs/books/<pdf name>.yaml`; see [configs/books/README.md](configs/books/README.md).

**Settings.** All settings are in `configs/default.yaml`, each with a comment. Use
`RAG_CONFIG` for another settings file and `OLLAMA_BASE_URL` for another Ollama address.

**Docker.** Ollama runs on the host machine:

```bash
docker build -t multimodal-rag .
docker run -p 8501:8501 -v rag-data:/app/data multimodal-rag
# Linux: add --add-host=host.docker.internal:host-gateway
```

**Tip.** Run only one Ollama server. On Windows the `ollama` command also starts the desktop
app's server, and two servers sharing the GPU make everything slow.

</details>

## How it was evaluated

* **Held-out and test questions** were written by a different model, from books the pipeline
  was not developed on. The test set was run once and is never used to make changes.
* **Scoring is done by code**, not by a model: each answer must contain the book's values or
  terms. Numbers count if they round to the book's value.
* **Each setting is run 3 times**, with confidence intervals and significance tests.
  Every run is saved in `eval/runs/`.

## Status and next steps

A separate development set on the two test books (other pages) is used to study the
remaining errors without touching the test. The largest real cause was units in the
calculation (kW, nC, cm³ not converted). In progress:

1. **Unit-aware calculator**: the model writes `3.00 * kW` and the code converts.
2. **Drawn maths in figure captions**, which indexing currently drops.
3. **A second test run** with these changes, reported next to the first.

## Project layout

```
src/retriever/     reading the PDF, chunking, search
src/generation/    answering and the calculator
src/ui/app.py      web app (Streamlit)
scripts/           command-line tools
configs/           settings and book profiles
eval/              question sets, scoring, saved runs
tests/             tests (pytest)
```

## License

The code is MIT licensed ([LICENSE](LICENSE)). No book is included.

The question sets quote short facts from the books they test and follow those books'
licenses: OpenStax *University Physics* Volumes 1 and 2 (CC BY-NC-SA 4.0,
[openstax.org](https://openstax.org)) and *Simple Nature* by Benjamin Crowell (CC BY-SA,
[archive.org](https://archive.org/details/simple_nature)). The development book's question
sets hold only questions, short answer keys and model answers, for evaluation.
