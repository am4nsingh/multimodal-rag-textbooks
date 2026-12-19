# Book profiles

Most of the pipeline works on any textbook PDF that has real text in it. A few conventions
differ from book to book; they live in a profile named after the PDF file:
`configs/books/<pdf file name without .pdf>.yaml`. Settings you leave out keep the
defaults (`src/retriever/book_profile.py`), which fit the development book.

| Setting | Default | What it controls |
|---|---|---|
| `example_title` | `^EXAMPLE\s+(number)` | first line of a worked example; group 1 is its number |
| `example_title_before` | `false` | the example's name is printed on the line *before* its number ("The speed of sound" / "example 3") |
| `example_end` | `(Ans)` or `COMMENT` | the paragraph that ends an example |
| `problem_titles` | `problems`, `exercises`, `answers` | bookmark titles whose pages are homework |
| `problem_headings` | none | printed headings that start homework inside a section |
| `unchecked_equations` | `false` | keep the vision model's LaTeX when an equation has no printed characters |
| `drawn_math` | `false` | transcribe paragraphs whose maths is drawn as shapes (checked against the printed words) |

## Setting up a new book

Use checks of how the pages are read, not test questions (see `docs/HOW_IT_WORKS.md`,
"Using another book"):

1. `python scripts/inspect_fonts.py book.pdf`: unknown symbol fonts? Add them to
   `src/retriever/glyph_maps.py`. No maths fonts at all, but formulas on the page? The book
   draws its maths: set `unchecked_equations: true` and `drawn_math: true`.
2. Look at the bookmarks (any PDF reader). Where are the homework problems and answers?
3. Look at one worked example: how does its first line read, and how does it end?
4. Index, then check the quality report in `data/index/quality/<id>.json`.

Profiles so far: `university-physics-volume-1` and `-2` (OpenStax, maths drawn as shapes)
and `simple-nature` (LaTeX, no bookmarks). The two test-set books were set up from these
checks only, before their questions were run.

Changing a profile gives the book its own parse folder and index, so nothing is mixed.
