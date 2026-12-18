# Test set (two unseen books)

147 questions about two open textbooks that nothing in this project was tuned on:

| File | Book | Answerable | Unanswerable |
|---|---|---|---|
| `questions_up2.json` | OpenStax *University Physics Volume 2* (781 pages) | 76 | 9 |
| `questions_sn.json` | Benjamin Crowell, *Simple Nature* (1,106 pages) | 53 | 9 |

The two books test different things. Volume 2 has the same layout as Volume 1, which the
held-out set already uses, but new content. Its maths is drawn as shapes, with no maths
fonts. *Simple Nature* is typeset with LaTeX, so its maths uses real fonts. It also has a
different layout, numbering ("example 66") and problem style.

**Frozen on 2026-12-19, before the pipeline read either book.** Checksums of the parsed
question lists:

```
questions_up2.json  43a4f35594414d784bd9ddbd9bda61b59ba8df640b2cde8cad064c3656e9d60a
questions_sn.json   32dcde2fc1da4ff5fb2ed8c7f9d34f82c7f267b07887a6abb002f6820f66d743
```

Check them with:

```bash
python -c "import json,hashlib,sys;q=json.load(open(sys.argv[1],encoding='utf-8'));print(hashlib.sha256(json.dumps(q,sort_keys=True,ensure_ascii=False).encode()).hexdigest())" eval/testset/questions_up2.json
```

## Rules

1. This is the final test. Improvements are developed and measured on the development sets
   and on the held-out set (whose misses have been looked at), never on these questions.
2. Each book may get a book profile before the run (`configs/books/`). It may come only from
   checks that do not look at these questions: font report, page pictures, how many
   equations were verified.
3. The set is run once with the final pipeline, and that number is reported whatever it is.
   Any later fix is reported as a separate number.
4. If a question or key turns out to be wrong, it is fixed in a new commit with the reason,
   and both numbers are shown.

## How the questions were made

1. **Pages.** `sample_pages.py` draws pages at random with a fixed seed from each book's
   chapters, leaving out front matter, appendices, answer keys and the index:
   * Volume 2: pages 17–710, seed 20261219, 150 pages.
   * *Simple Nature*: pages 13–1017, seed 20261220, 100 pages.
2. **Writer.** `write_questions.py` shows another model, **gemma4:e4b** (Google Gemma 4, run
   locally with thinking on), a picture of each drawn page plus its extracted text. It works
   in draw order and writes one question per page, or skips the page, until it has 100
   (Volume 2) or 61 (*Simple Nature*) questions. The writer is from a different model family
   than both Claude and the answer model (Qwen).
   * The prompt asks for one question the page answers, with required facts copied from the
     page. It prefers worked-example results, then formulas, then figures and tables, then
     concepts.
   * The writer's raw output is kept unchanged in `drafts/<book>.jsonl`.
   * A 3-page trial of an earlier prompt was thrown away before the run. That prompt let
     through homework questions and LaTeX keys.
   * *Simple Nature* page 928 hit a server error during the run. It was retried so the draw
     order holds, which is why that book has 61 drafts.
3. **Unanswerable questions.** `write_unanswerable.py` shows the writer each book's table of
   contents and asks for 30 questions that sound like the book but that it does not answer.
   Each proposal comes with search words, and every page is searched for them.
   * A first prompt was thrown away because most of its proposals were calculations the
     book's formulas can do.
   * Of the second round, 9 per book were kept.
   * Proposals were dropped if the book answers them, or if they were vague or ill-posed.
     Examples the book answers: the electron's mass (constants table, page 719), nitrogen's
     critical temperature (Table 2.1, page 85), Maxwell's year (page 679), Hall's experiment
     (page 494), the thyroid iodine isotope (*Simple Nature*, page 865).
   * Two kept questions are deliberate near misses. The book mentions lithium-ion batteries
     but not their cathode chemistry. It mentions superconductors but not YBCO.
4. **Review by Claude** (`check_drafts.py`, then `review.json`). Every draft got a decision
   and a reason. `check_drafts.py` looks for each required fact in the page text and flags
   homework pages. For Volume 2, whose maths is not in the text, every number and formula
   was checked against a picture of the page. The review:
   * **Rejected 32 drafts:**
     * 16 from homework pages or exercises, where the book prints no answer on the page.
     * 4 whose givens were not the book's (for example 25 °C where the book's example uses
       100 °C).
     * 6 that cannot be understood without the page ("Figure 7.18", "loop ebcde", "the
       worked example"), or that give no givens and point to no example.
     * 6 others:
       * the answer was in the question (2);
       * it asked for a multi-step procedure (1);
       * it used terms the book does not use (1);
       * its result was garbled or not printed in the book (2).
   * **Rewrote the required facts** as short facts with the spellings a correct answer may
     use. The writer's facts were often whole phrases, or values that were wrong. Wrong
     values included equation numbers taken as results ("11.9", "11.35", "7.2"), gold's
     temperature coefficient given as its resistivity, and computed values that do not match
     the book (10.0 Ω for 1.67 Ω, −54 V for −539 V). Every correction is listed in
     `review.json`.
   * **Edited 7 question texts**:
     * Four reworded "the table" or "the graph" so the question stands alone.
     * One asked for "C_V as a multiple of R", because the table gives C_V/R.
     * Two fixed garbled symbols in unanswerable questions.

## Weaknesses

* **Claude still decided what counts as correct.** The questions are another model's, but
  Claude wrote every required fact, and Claude also helped build the pipeline. Required-fact
  matching is also both strict and loose:
  * Strict: a correct answer in an unexpected spelling can fail.
  * Loose: a short key such as "cancel" can pass a weak answer.

  A second check by a judge model, with every disagreement read by hand, is planned for the
  scoring.
* **The writer's mix of question types was kept.** It is equation-heavy: 26 formulas out of
  76 for Volume 2.
* **Some questions name a book example without its givens.** For example: "the machinist
  polishing a copper fitting". These test finding the example, not calculating.
* **129 answerable questions give a 95% interval of about ±7 points** at 80% accuracy. A
  difference between two settings needs roughly 8–10 points to be significant.

## License and attribution

The question files quote short facts from the books:

* "University Physics Volume 2" by Samuel J. Ling, Jeff Sanny and William Moebs, OpenStax
  (Rice University), CC BY-NC-SA 4.0. Download for free at
  https://openstax.org/details/books/university-physics-volume-2.
* "Simple Nature" by Benjamin Crowell, CC BY-SA, https://archive.org/details/simple_nature.

The books themselves are never committed. Get them with
`python scripts/get_open_book.py university-physics-volume-2 simple-nature`.
