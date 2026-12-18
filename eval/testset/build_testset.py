"""Build the frozen test set from the writer's drafts and the recorded review.

Answerable questions: every draft the writer did not skip, in draw order, with the review's
decision applied (``review.json``: keep, edit or reject, with the reason). The question text
is the writer's unless the review edited it; the required facts and evidence pages come from
the review, because they were checked against the page.

Unanswerable questions: the writer's proposals listed in ``UNANSWERABLE`` below (the others
were answered by the book, or vague; see README.md).

    python eval/testset/build_testset.py    # writes questions_<book>.json, prints checksums
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
BOOKS = {"university-physics-volume-2": "up2", "simple-nature": "sn"}

# Index of the writer's proposal in drafts/<book>_unanswerable.jsonl -> edited text or None.
UNANSWERABLE = {
    "university-physics-volume-2": {3: None, 4: None, 9: None, 13: None, 17: None, 19: None,
                                    22: None, 26: None, 31: None},
    "simple-nature": {0: None, 1: None, 3: None, 7: "What is the precise numerical value of "
                      "the fine-structure constant?", 8: None, 9: None,
                      19: "What is the specific time constant (in seconds) for the decay of "
                      "cesium-137?", 26: None, 29: None},
}


def checksum(questions: list) -> str:
    return hashlib.sha256(json.dumps(questions, sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def build(book: str) -> list:
    review = json.loads((HERE / "review.json").read_text(encoding="utf-8"))[book]
    drafts = [json.loads(line) for line in
              (HERE / "drafts" / f"{book}.jsonl").read_text(encoding="utf-8").splitlines()]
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
    proposals = [json.loads(line) for line in (HERE / "drafts" / f"{book}_unanswerable.jsonl")
                 .read_text(encoding="utf-8").splitlines()]
    for index, edited in UNANSWERABLE[book].items():
        questions.append({"type": "unanswerable",
                          "question": edited or proposals[index]["draft"]["question"],
                          "key_facts": [], "evidence_pages": [], "unanswerable": True,
                          "review": "edited" if edited else "kept"})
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
