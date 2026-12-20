# Test set (two unseen books)

165 questions about two open textbooks that nothing in this project was tuned on:

| File | Book | Answerable | Unanswerable |
|---|---|---|---|
| `questions_up2.json` | OpenStax *University Physics Volume 2* (781 pages) | 85 | 10 |
| `questions_sn.json` | Benjamin Crowell, *Simple Nature* (1,106 pages) | 60 | 10 |

The two books test different things. Volume 2 has the same layout as Volume 1, which the
held-out set already uses, but new content. Its maths is drawn as shapes, with no maths
fonts. *Simple Nature* is typeset with LaTeX, so its maths uses real fonts. It also has a
different layout, numbering ("example 66") and problem style.

**Frozen on 2026-12-19, before the pipeline read either book.** Checksums of the parsed
question lists:

```
questions_up2.json  3624238d4923052ae4d6cb026423517a63ca670ac13bea4f60b50867c9a1db7f
questions_sn.json   15222c6908fdb3f38d5222b94bb485179a182a20649b032c02c23f565b99c5fe
```

Check them with:

```bash
python -c "import json,hashlib,sys;q=json.load(open(sys.argv[1],encoding='utf-8'));print(hashlib.sha256(json.dumps(q,sort_keys=True,ensure_ascii=False).encode()).hexdigest())" eval/testset/questions_up2.json
```

**This is the second version, written by Claude Sonnet.** A first version, drafted by a
small local model (gemma4:e4b) and frozen earlier the same day (commit a86b833), was
replaced at the user's request before it was ever run: the user had meant Sonnet to write
it. Nothing was run on either version. The first version's drafts and review are in the
git history.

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

   These are the same draws as the first version.
2. **Writer.** One **Claude Sonnet** agent per book was given a picture (1100 px wide) and
   the extracted text of each drawn page and of the page after it, and the instructions in
   `writer_prompt.md`. It worked in draw order, writing one question per page or skipping
   the page, until it had 85 (Volume 2) or 60 (*Simple Nature*) questions. It was told not
   to open anything else in the project.
   * The instructions ask for one question the page answers, with the required facts
     copied from the page as the book prints them. They prefer worked-example results, then
     formulas, then figures and tables, then concepts, and skip homework.
   * Volume 2: 85 written, 50 pages skipped (draws 1–135). *Simple Nature*: 60 written,
     14 skipped (draws 1–74). Every skip has a reason in the drafts.
   * The writer's output is kept unchanged in `drafts/<book>_sonnet.jsonl`.
3. **Unanswerable questions.** The same agents proposed 15 questions per book on nearby
   topics the book does not cover, with search words. Every page of the book was searched
   for each topic (exact phrases too), and the first 10 per book whose topic gets no hit
   were kept (`build_testset.py` lists which and why the others were left out: the book
   mentions electric eels, lithium-ion batteries, superconductors near the Meissner effect,
   Bernoulli and Bose-Einstein condensates).
4. **Review by Claude** (a key-in-page check like `check_drafts.py`, then `review.json`). Each required
   fact was looked for in the text of its evidence pages; every fact not found there (41
   drafts in Volume 2, whose maths is not in the text, and 9 in *Simple Nature*) was checked
   against the page picture. **All of them matched the book.** No draft was rejected and no
   question was reworded. 17 drafts got a recorded change, all to the keys or evidence
   pages, never to the question:
   * formula keys split into their terms, or given more spellings, so that a correct
     answer in another order or in the book's own form counts (for example the book prints
     l²B²v²/R where the writer wrote B²l²v²/R, and (1/2πε₀)(Q/rl) for Q/(2πε₀rl));
   * two bare-number keys ("4", "7") given context, since a lone digit matches almost any
     answer;
   * keys the question already gives were dropped (2), and one intermediate value;
   * evidence pages corrected where the fact is printed on another page (3).

   Every change has its reason in `review.json`.

## Weaknesses

* **The writer is a Claude model.** Sonnet is from the same family as the Claude model that
  helped build the pipeline and reviewed the keys, so its idea of a natural question may
  suit the system more than a stranger's would. A person's questions would be a stronger
  test.
* **Required-fact matching is both strict and loose.** Strict: a correct answer in an
  unexpected spelling can fail. Loose: a short key such as "scalar" can pass a weak
  answer. A second check by a judge model, with every disagreement read by hand, is
  planned for the scoring.
* **The writer's mix of question types was kept.** It is concept-heavy: 53 of 145
  answerable questions are concepts, 42 worked examples, 31 formulas, 19 figures or tables.
* **145 answerable questions give a 95% interval of about ±6–7 points** at 80% accuracy. A
  difference between two settings needs roughly 8 points to be significant.

## License and attribution

The question files quote short facts from the books:

* "University Physics Volume 2" by Samuel J. Ling, Jeff Sanny and William Moebs, OpenStax
  (Rice University), CC BY-NC-SA 4.0. Download for free at
  https://openstax.org/details/books/university-physics-volume-2.
* "Simple Nature" by Benjamin Crowell, CC BY-SA, https://archive.org/details/simple_nature.

The books themselves are never committed. Get them with
`python scripts/get_open_book.py university-physics-volume-2 simple-nature`.
