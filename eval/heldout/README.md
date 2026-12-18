# Held-out test set (open book)

48 questions about OpenStax *University Physics Volume 1*: 40 the book answers and 8 it does
not. The pipeline was tuned on a different book; this set measures how it does on a book and
on questions it has never seen.

**Frozen on 2026-12-18, before the pipeline read this book.** Checksum of the parsed
question list (so Windows line endings do not change it):

```
41ca2f62d04fe35c7b67c09ef38222402f88ff096ef19b3cc7eb2853ca81cd39
```

Check it with:

```bash
python -c "import json,hashlib;q=json.load(open('eval/heldout/questions_heldout.json',encoding='utf-8'));print(hashlib.sha256(json.dumps(q,sort_keys=True,ensure_ascii=False).encode()).hexdigest())"
```

## Rules

1. The set is run once with the pipeline exactly as it was when the set was frozen ("out of
   the box"), and that number is reported whatever it is.
2. The pipeline may then be adapted to the new book, but only with checks that do not look at
   these questions or their answers (font report, page pictures, how many equations were
   verified). That run is reported separately as "after setting up the book".
3. If a question or key turns out to be wrong, it is fixed in a new commit with the reason,
   and both numbers are shown.

## How the questions were made

* Pages were drawn at random with a fixed seed (`sample_pages.py`, seed 20261218) from the
  chapter pages (17-874; front matter, appendices, answer key and index excluded).
* In draw order, one question was written per page until 40 were done. Skipped pages:
  607, 51, 311, 309, 564 and 558 (lists of homework problems) and 322 (blank). The last page
  used is 753, the 47th drawn.
* Each question records the page it was written from (`drawn_page`) and the pages where the
  required facts are printed (`evidence_pages`; sometimes the next page, where a worked
  example ends).
* The required facts (`key_facts`) are the book's own values or terms, with the spellings a
  correct answer may use.
* The 8 unanswerable questions are about topics close to the book's but absent from it
  (checked by searching the text of all 959 pages): surface tension, vortex shedding, the
  Foucault pendulum, graphene, the 2004 tsunami, the Coanda effect, a torus's moment of
  inertia (the book has the doughnut's centre of mass, page 435, a deliberate near miss) and
  the Lagrangian of a double pendulum.

**Who wrote them, and the weakness that follows.** No second person was available, so the
questions were written by Claude (a larger model than the 4B model that answers), reading
the PDF's text and page pictures directly, not through this pipeline. The same model family
also helped build the pipeline, so its sense of what a question looks like may suit the
system more than a stranger's would. Treat the result as an honest but not independent
test; questions from another person would be stronger.

**Wording.** The questions are phrased like a user would ask, not copied from the book, so
word search gets no free help. About a third give the numbers of a worked example; a small
model could compute some of these without the book, which is noted when results are read.

## License

The questions quote short facts from *University Physics Volume 1* by Ling, Sanny and Moebs,
OpenStax, licensed CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
Download the book for free at https://openstax.org/details/books/university-physics-volume-1.
This question set is shared under the same license.
