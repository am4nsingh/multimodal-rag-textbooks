# Second development set (Vol. 1, outside the held-out pages)

134 questions about OpenStax *University Physics Volume 1* that the book answers, and 10 it
does not. **This is development data, not a test**: improvements are chosen by looking at
its failures. The first development set (on the copyrighted development book) is solved by
the full pipeline (101/101), so it can no longer show what to fix.

| Type | Questions |
|---|---|
| Worked example (final result) | 55 |
| Equation | 34 |
| Concept | 29 |
| Figure or table | 16 |
| Unanswerable | 10 |

## How it was made

* **Pages.** `sample_pages.py` draws 240 chapter pages (17-874) with seed 20261221. The 47
  pages the held-out set was written from, and the pages on either side of them, are left
  out, so no development question shares a page with a held-out question.
* **Drafts.** `write_questions.py` runs the test set's writer unchanged (gemma4:e4b, page
  picture plus text, same prompt) on the drawn pages in order until 160 questions were
  written (182 pages; 22 skipped by the writer; pages 780 and 832 failed with broken JSON
  and were not retried). Raw output: `drafts/university-physics-volume-1.jsonl`.
* **Review.** `check_drafts.py` looks for each key fact on its page (PDF text, then the
  index's transcription of the drawn maths). Claude then decided keep, edit or reject for
  every draft, with the reason, in `review.json`: 26 rejected (homework pages, answers
  that only restate the question, questions that need a figure or an earlier example),
  42 edited. **The writer's numbers were often wrong** (wrong result, wrong givens, an
  equation number taken for a value), so most worked-example keys were rewritten from the
  book, and missing givens were added to the question.
* **Checking the keys.** Values were read from the PDF text, from the index's transcription
  of the drawn maths (which a spot check of 40 blocks against page pictures found correct),
  and, where neither had them, from the page pictures (pp. 192, 357, 361, 123-124).
  Using the pipeline's own transcription to check keys is a weakness: a transcription error
  could become a wrong key. It is acceptable for development data, not for a test.
* **Unanswerable.** Written by Claude (`build_devset.py`); each topic gets no hit in the
  text or transcription of any page of the book.

`python eval/dev_up1/build_devset.py` rebuilds `questions_dev_up1.json`.

## License

The questions quote short facts from *University Physics Volume 1* by Ling, Sanny and Moebs,
OpenStax, licensed CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
This question set is shared under the same license.
