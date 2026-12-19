"""Build the frozen test set from Sonnet's drafts and the recorded review.

Answerable questions: every draft the writer (Claude Sonnet) did not skip, in draw order,
with the review's decision applied (``review.json``: keep, edit or reject, with the reason).
The question text is the writer's unless the review edited it; the required facts and
evidence pages come from the review, because they were checked against the page.

Unanswerable questions: the first 10 of the writer's 15 proposals per book whose topic
gets no hit in the text of any page of the book (``UNANSWERABLE`` below; see README.md).

    python eval/testset/build_testset.py    # writes questions_<book>.json, prints checksums
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
BOOKS = {"university-physics-volume-2": "up2", "simple-nature": "sn"}

# Index (0-based) of the writer's proposals in drafts/<book>_sonnet_unanswerable.jsonl: the
# first 10 whose topic is absent from the book. Left out: Vol. 2 #0 (electric eel; "eels"
# occurs in the book) and #6 (lithium-ion, mentioned on p.421); Simple Nature #5 (Meissner
# effect; superconductors are discussed on p.736) and the proposals after the tenth.
UNANSWERABLE = {
    "university-physics-volume-2": [1, 2, 3, 4, 5, 7, 8, 9, 10, 11],
    "simple-nature": [0, 1, 2, 3, 4, 6, 7, 8, 9, 11],
}


def checksum(questions: list) -> str:
    return hashlib.sha256(json.dumps(questions, sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def build(book: str) -> list:
    review = json.loads((HERE / "review.json").read_text(encoding="utf-8"))[book]
    drafts = [json.loads(line) for line in
              (HERE / "drafts" / f"{book}_sonnet.jsonl").read_text(encoding="utf-8").splitlines()]
    questions = []
    for row in sorted(drafts, key=lambda r: r["draw_order"]):
        if row["draft"].get("skip"):
            continue
        r = review[str(row["drawn_page"])]
        if r["decision"] == "reject":
            continue
        questions.append({"type": row["draft"]["type"], "drawn_page": row["drawn_page"],
                          "question": r["question"] or row["draft"]["question"],
                          "key_facts": r["key_facts"], "evidence_pages": r["evidence_pages"],
                          "review": "edited" if r["question"] else "kept"})
    proposals = [json.loads(line) for line in
                 (HERE / "drafts" / f"{book}_sonnet_unanswerable.jsonl")
                 .read_text(encoding="utf-8").splitlines()]
    for index in UNANSWERABLE[book]:
        questions.append({"type": "unanswerable", "question": proposals[index]["question"],
                          "key_facts": [], "evidence_pages": [], "unanswerable": True,
                          "review": "kept"})
    return questions


if __name__ == "__main__":
    for book, short in BOOKS.items():
        qs = build(book)
        out = HERE / f"questions_{short}.json"
        out.write_text("[\n" + ",\n".join(" " + json.dumps(q, ensure_ascii=False) for q in qs)
                       + "\n]\n", encoding="utf-8")
        answerable = sum(not q.get("unanswerable") for q in qs)
        print(f"{out.name}: {answerable} answerable + {len(qs) - answerable} unanswerable")
        print(f"  sha256 {checksum(qs)}")
