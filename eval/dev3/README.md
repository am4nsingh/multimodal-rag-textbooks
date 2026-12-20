# Third development set (Vol. 2 and Simple Nature, away from the test pages)

Questions about the two test-set books, written from pages no test question uses. **This is
development data, not a test**: its failures are read and fixed freely. It exists because
the test set showed where the pipeline is weak (worked examples in Volume 2), and the test
itself must not be used to find out why.

| File | Book | Answerable | Unanswerable |
|---|---|---|---|
| `questions_dev3_up2.json` | OpenStax *University Physics Volume 2* | 85 (33 examples, 24 equations, 16 figures/tables, 12 concepts) | 10 |
| `questions_dev3_sn.json` | Crowell, *Simple Nature* | 59 (21 examples, 22 concepts, 14 equations, 2 figures) | 10 |

## How it was made

* **Pages.** `sample_pages.py` draws pages with fixed seeds (Volume 2: 180 pages from 17–710,
  seed 20261222; *Simple Nature*: 140 from 13–1017, seed 20261223). It leaves out every page
  the test set was written from (the first 135 and 74 drawn pages), every page a test
  question names as evidence, and the pages next to them. Only page numbers were read from
  the test files. The draw was committed before any question was written.
* **Writer.** One Claude Sonnet agent per book, with the test set's instructions
  (`eval/testset/writer_prompt.md`) word for word except: called a development set, its own
  output files, and the scorer note updated (numbers match by rounding). Volume 2: 85
  written, 29 pages skipped (draws 1–114). *Simple Nature*: 60 written, 11 skipped (draws
  1–71). Raw output, unchanged: `drafts/`.
* **Checking the keys** (`check_drafts.py`, then `review.json`):
  * every key fact was looked for in the PDF text of its evidence pages, and for Volume 2
    (maths drawn as shapes) also in the index's transcription of those pages;
  * the facts found in neither were checked against the page pictures: by Claude for
    *Simple Nature* (8 facts, all right), by a separate Claude Sonnet agent for Volume 2
    (69 facts in 38 questions, `picture_check_up2.jsonl`): 68 right, one wrong (a dropped
    minus sign, corrected);
  * keys that the question already contains were dropped (11 keys in 9 questions), and one
    question was rejected because it names both possible answers.

  Using the index's own transcription to check keys is a weakness (a transcription error
  could become a wrong key). It is acceptable for development data, not for a test.
* **Unanswerable.** Each writer proposed 15 topics; each topic's name was searched in the
  text of every page. Volume 2 lost two (the photoelectric effect is mentioned; Young's
  fringes are described); the first 10 remaining per book were kept.

`python eval/dev3/build_devset.py` rebuilds the question files from the drafts and
`review.json`.

## License

The questions quote short facts from *University Physics Volume 2* by Ling, Sanny and Moebs,
OpenStax (CC BY-NC-SA 4.0), and *Simple Nature* by Benjamin Crowell (CC BY-SA). This set is
shared under the same licenses.
