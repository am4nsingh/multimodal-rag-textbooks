"""Build the second development set from the writer's drafts and the recorded review.

Same procedure as eval/testset/build_testset.py: drafts in draw order, with the review's
decision (keep, edit or reject, and why) from review.json. The unanswerable questions below
were written by Claude; their topics get no hit in the text of any page of the book (checked
on the PDF text and the index's transcription of drawn maths).

    python eval/dev_up1/build_devset.py    # writes questions_dev_up1.json
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
BOOK = "university-physics-volume-1"

UNANSWERABLE = [
    "What is the half-life of carbon-14?",
    "What is the work function of sodium in electron-volts?",
    "What is the refractive index of crown glass?",
    "What is the coefficient of linear thermal expansion of steel?",
    "What does Snell's law of refraction state?",
    "What is the maximum efficiency of a Carnot engine working between 500 K and 300 K?",
    "According to Lenz's law, in what direction does an induced current flow?",
    "What is Brewster's angle for light reflecting off water?",
    "What is the current value of the Hubble constant?",
    "What do Kirchhoff's rules state about the currents at a junction of a circuit?",
]


def build() -> list:
    review = json.loads((HERE / "review.json").read_text(encoding="utf-8"))
    drafts = [json.loads(line) for line in
              (HERE / "drafts" / f"{BOOK}.jsonl").read_text(encoding="utf-8").splitlines()]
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
    questions += [{"type": "unanswerable", "question": q, "key_facts": [],
                   "evidence_pages": [], "unanswerable": True, "review": "written by Claude"}
                  for q in UNANSWERABLE]
    return questions


if __name__ == "__main__":
    qs = build()
    (HERE / "questions_dev_up1.json").write_text(
        json.dumps(qs, ensure_ascii=False, indent=1), encoding="utf-8")
    real = [q for q in qs if not q.get("unanswerable")]
    by_type = {}
    for q in real:
        by_type[q["type"]] = by_type.get(q["type"], 0) + 1
    print(len(real), "answerable", by_type, "+", len(qs) - len(real), "unanswerable;",
          sum(q["review"] == "edited" for q in real), "edited")
