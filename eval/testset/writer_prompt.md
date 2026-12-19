# Instructions given to the writer (Claude Sonnet)

Each book was written by its own Claude Sonnet agent, given these instructions word for word
(Volume 2 shown; the *Simple Nature* differences are listed at the end). The agents saw only
pictures and extracted text of the drawn pages and the page after each, rendered from the
PDF at 1100 px width; they were told not to open anything else in the project.

---

You are writing the questions of a frozen TEST SET for a question-answering system (a RAG pipeline) about a physics textbook: OpenStax "University Physics Volume 2" (CC BY-NC-SA 4.0). Be careful and exact; the test is only as good as its answer keys.

## Inputs
Folder: `<scratch>/testpages/university-physics-volume-2/`
- `draw_order.txt`: page numbers drawn at random, one per line, in draw order. Use them in exactly this order.
- `pNNNN.png`: picture of PDF page NNNN (4 digits, e.g. p0123.png). `pNNNN.txt`: the text extracted from it. The text MISSES most equations and symbols (the book draws its maths as shapes), so trust the picture for every number, symbol and equation. The page after each drawn page is also there (a worked example may end on it).
Do NOT open anything under the project's eval/ folder (other drafts or reviews) or any other file; work only from these pages.

## Task
Go through the drawn pages in draw order. For each page write ONE question that the page answers, or skip the page. Stop once you have written 85 questions (not counting skips), or when the list ends.

Rules for each question:
1. Prefer, in this order: "example" (a worked example on the page: ask for its final result and give ALL the givens the question needs), "equation" (a formula or relationship the page states or derives), "figure" (a value or fact in a figure, caption or table), "concept" (a definition, explanation or fact in the text). Do not pick only easy concept questions; follow the order when the page allows it.
2. Standalone: someone who has not seen the page must understand it. Never say "this page", "the figure above", "the passage". You may say "in the book's example about ...", but still give the numbers needed.
3. Paraphrase; do not copy a sentence of the book into the question.
4. No yes/no questions. Skip pages that are end-of-chapter material or exercises the book does not answer there: "Conceptual Questions", "Problems", "Additional Problems", "Challenge Problems", "Check Your Understanding", chapter review lists of homework. Also skip full-page pictures, title pages, or pages with nothing a reader would ask. Give a short skip reason.
5. key_facts: 1 to 3 facts that a correct ANSWER must contain and that the question does not already contain. Each fact is a LIST of accepted spellings (alternatives), e.g. [["2.65 × 10^11", "2.65×10^11", "2.65 \\times 10^{11}"]] or [["q^2/2C", "q2/2C"], ["Li^2/2", "LI^2/2", "1/2 L I^2"]]. Copy numbers EXACTLY as the book prints its result (do not recompute or round differently; if the book prints 3.20, give "3.20" and also "3.2" only if that is unambiguous). For formulas give the key part in plain text without LaTeX plus a LaTeX spelling. For terms use 1-4 words, with common variants. How the scorer matches: an answer contains a fact if any spelling appears in it after both are normalised (LaTeX, Unicode and plain maths reduced to one notation, spaces and brackets removed, lower case); a pure number must not be part of a longer number. So keep spellings short and distinctive, and never a key that the question text itself contains.
6. answer: a short correct answer in your own words. evidence: copy the sentence or equation from the page (from the picture) that contains the answer. evidence_pages: the page(s) where the key facts are printed.
7. Every key fact must be printed on the page(s) in evidence_pages. Double-check each number against the picture.

## Output
Append one JSON object per drawn page (written or skipped), one per line, to `eval/testset/drafts/university-physics-volume-2_sonnet.jsonl` [...format as in the file...]

## Unanswerable questions
After that, write 15 questions about topics close to this book's subject (electricity, magnetism, optics-adjacent physics) that a student might ask but that this book does NOT answer, each with a definite real-world answer, no calculations. Choose topics you believe the book does not cover (the person checking will search every page of the book and discard any it answers). Write them [...] as {"question": "...", "why_absent": "...", "search_terms": ["one-word term", ...]}.

---

**Simple Nature differences.** Book named as Benjamin Crowell, "Simple Nature" (CC BY-SA);
the text note says the book is typeset with LaTeX, so the text is mostly usable but numbers,
symbols and equations should be checked against the picture; target 60 questions; skip
"Problems" sections, "Exercises", end-of-chapter homework lists and "self-check" questions
(answered at the back of the book); example formula keys [["mv^2/r", "m v^2/r"],
["centripetal"]]; unanswerable topics "introductory physics: mechanics, thermodynamics,
waves, relativity, electromagnetism, quantum".
