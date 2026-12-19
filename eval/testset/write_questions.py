"""Draft questions with a local model (gemma4:e4b).

Used for the second development set (eval/dev_up1). It also wrote the first version of the
test set, which was replaced by one written by Claude Sonnet before it was run (see
README.md); that version's drafts are in the git history.

For each drawn page, in draw order, the writer sees a picture of the page and its extracted
text and writes one question that the page answers, with the required facts copied from the
page. Its raw output is saved unchanged in ``drafts/<book>.jsonl``; the checks that follow
(``check_drafts.py`` and a reading by Claude) are recorded separately, so every change to the
writer's work can be seen.

    python eval/testset/write_questions.py university-physics-volume-2 --want 100
    python eval/testset/write_questions.py simple-nature --want 60
"""

import argparse
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import pypdf
import pypdfium2 as pdfium

HERE = Path(__file__).parent
WRITER = "gemma4:e4b"
OLLAMA = "http://127.0.0.1:11434/api/chat"
THINK = True

PROMPT = """You are writing questions for a test of a question-answering system about a \
physics textbook. Below is one page of the book: a picture of it, and the text extracted \
from it (the extracted text may miss or garble equations and symbols; trust the picture).

Write ONE question that this page answers. Rules:
1. Pick the most useful kind of question the page supports, in this order of preference:
   - "example": the page shows a worked example; ask for its final result (give the \
numbers the question needs, so it can be understood without the book).
   - "equation": ask for a formula or relationship the page states or derives.
   - "figure": ask about a value or fact shown in a figure, its caption or a table.
   - "concept": ask about a definition, explanation or fact stated in the text.
2. Someone who has NOT seen the page must understand the question. Never say "this page", \
"the figure above" or "the passage". You may say "in the book's example about ...".
3. Paraphrase; do not copy a sentence of the book into the question.
4. No yes/no questions. Never ask about end-of-chapter material: numbered homework \
problems, "Conceptual Questions", "Problems", "Additional Problems", "Challenge Problems", \
"Check Your Understanding" or exercises. Those are questions for students and the book does \
not print their answers there. A worked example has a heading such as "Example" and is \
followed by its solution on the page.
5. "key_facts": 1 to 3 short strings that a correct ANSWER must contain and that the \
question itself does not already contain: the result number (as printed, e.g. "0.13" or \
"2.5 × 10^4"), a term of 1-4 words, or for a formula its right-hand side written in plain \
text without LaTeX (e.g. "q^2/2C" or "-L dI/dt"). Every key fact must be printed on the page.
6. "evidence": copy the sentence or equation from the page that contains the answer.
7. If the page is only a list of homework problems or exercises, a full-page picture, or \
has nothing a reader would ask about, set "skip" to true and say why.

Reply with JSON only:
{"skip": false, "skip_reason": "", "type": "example|equation|figure|concept",
 "question": "...", "answer": "...", "key_facts": ["..."], "evidence": "..."}

EXTRACTED TEXT OF THE PAGE:
"""


def page_png(pdf: pdfium.PdfDocument, page: int, width: int = 1100) -> str:
    p = pdf[page - 1]
    image = p.render(scale=width / p.get_width()).to_pil()
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ask(prompt: str, image_b64: str) -> dict:
    body = {"model": WRITER, "stream": False, "format": "json", "think": THINK,
            "options": {"temperature": 0.3, "num_ctx": 8192},
            "messages": [{"role": "user", "content": prompt, "images": [image_b64]}]}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.loads(r.read())["message"]["content"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("--want", type=int, required=True, help="questions to write")
    ap.add_argument("--limit", type=int, help="stop after this many pages (for a trial)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    pages = json.loads((HERE / "pages.json").read_text(encoding="utf-8"))[args.book]["pages"]
    pdf_path = Path("books") / f"{args.book}.pdf"
    reader, pdf = pypdf.PdfReader(str(pdf_path)), pdfium.PdfDocument(str(pdf_path))
    out = HERE / "drafts" / f"{args.book}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["drawn_page"]] = row
    written = sum(not r["draft"].get("skip") for r in done.values())

    for n, page in enumerate(pages[:args.limit], 1):
        if written >= args.want:
            break
        if page in done:
            continue
        text = reader.pages[page - 1].extract_text() or ""
        start = time.time()
        try:
            draft = ask(PROMPT + text[:6000], page_png(pdf, page))
        except Exception as e:  # keep going; the page is retried on the next run
            print(f"page {page}: writer failed ({e})")
            continue
        row = {"book": args.book, "draw_order": n, "drawn_page": page, "writer": WRITER,
               "draft": draft}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += not draft.get("skip")
        what = f"skip ({draft.get('skip_reason')})" if draft.get("skip") else \
            f"{draft.get('type')}: {draft.get('question')}"
        print(f"[{written}/{args.want}] p{page} {time.time() - start:.0f}s {what}", flush=True)


if __name__ == "__main__":
    main()
