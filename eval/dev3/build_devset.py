"""Build the third development set from the writers' drafts and the recorded review.

Drafts in draw order, with the review's decisions from review.json (rejected questions,
keys dropped, added or given more accepted spellings, and why); unanswerable questions from the writers' proposals whose
topic the book does not cover.

    python eval/dev3/build_devset.py    # writes questions_dev3_up2.json, questions_dev3_sn.json
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
BOOKS = {"university-physics-volume-2": "up2", "simple-nature": "sn"}

if __name__ == "__main__":
    review = json.loads((HERE / "review.json").read_text(encoding="utf-8"))
    for book, short in BOOKS.items():
        r = review[book]
        out = []
        for line in (HERE / "drafts" / f"{book}_sonnet.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            q, n = d["draft"], str(d["draw_order"])
            if q.get("skip"):
                continue
            if n in r["reject"]:
                continue
            facts = [list(f) for f in q["key_facts"]]
            notes = []
            if n in r.get("widen_keys", {}):  # more spellings for a key; draft indices
                w = r["widen_keys"][n]
                facts[w["index"]] += [x for x in w["add"] if x not in facts[w["index"]]]
                notes.append("widened key: " + w["reason"])
            if n in r.get("drop_keys", {}):
                drop = r["drop_keys"][n]["index"]
                drop = drop if isinstance(drop, list) else [drop]
                facts = [f for i, f in enumerate(facts) if i not in drop]
                notes.append("dropped key: " + r["drop_keys"][n]["reason"])
            if n in r.get("add_keys", {}):
                facts.append(r["add_keys"][n]["fact"])
                notes.append("added key: " + r["add_keys"][n]["reason"])
            out.append({"type": q["type"], "drawn_page": d["drawn_page"], "question": q["question"],
                        "key_facts": facts, "evidence_pages": q["evidence_pages"],
                        "review": "; ".join(notes) or "kept"})
        lines = (HERE / "drafts" / f"{book}_sonnet_unanswerable.jsonl").read_text(
            encoding="utf-8").splitlines()
        props = [json.loads(x) for x in lines if x.strip()]
        for i in r["unanswerable"]["keep"]:
            out.append({"type": "unanswerable", "question": props[i - 1]["question"],
                        "key_facts": [], "evidence_pages": [], "unanswerable": True,
                        "review": "kept"})
        path = HERE / f"questions_dev3_{short}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(path.name, sum(not q.get("unanswerable") for q in out), "+",
              sum(bool(q.get("unanswerable")) for q in out))
