"""Book profile: the few conventions that differ from one textbook to the next.

Everything else in the pipeline is general. These settings say how *this* book marks a
worked example, where its homework is, and how it prints mathematics. The defaults fit the
development book; another book gets its own file ``configs/books/<pdf file name>.yaml``
(see ``configs/books/README.md``), which is merged over the ``book`` section of the config.

  example_title        regex for the first line of a worked example; group 1 is its number
  example_end          regex for the paragraph that ends an example ("(Ans)", "Significance")
  example_title_before the example's name is printed on its own line *before* the line that
                       matches example_title ("The speed of sound" / "example 3")
  problem_titles       regex for bookmark titles whose pages are homework
  problem_headings     regex for printed headings that start homework *inside* a section
                       (e.g. "Conceptual Questions" inside "Chapter Review"); homework then
                       runs to the end of that section
  unchecked_equations  keep the vision model's LaTeX for an equation that has no printed
                       characters to check it against (the book draws its maths as lines)
  drawn_math           find text blocks whose maths is drawn as lines, and let the vision
                       model transcribe them; the transcription must contain the printed
                       words in order, so made-up sentences are rejected

A profile that differs from the defaults gets its own parse folder and index fingerprint,
so changing it never mixes old and new results.
"""

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

PROFILE_DIR = Path(__file__).resolve().parents[2] / "configs" / "books"


@dataclass(frozen=True)
class BookProfile:
    example_title: str = r"^EXAMPLE\s+((?:[A-Z]|\d{1,2})\.\d{1,3})\b"
    example_end: str = r"\(\s*Ans\s*\)|^COMMENTS?\b"
    problem_titles: str = r"^((review |lab )?problems|exercises|answers)\b"
    problem_headings: str = ""
    unchecked_equations: bool = False
    drawn_math: bool = False
    example_title_before: bool = False

    def is_default(self) -> bool:
        return self == BookProfile()

    def key(self) -> str:
        """Short id of the settings ('' for the defaults, so existing caches stay valid)."""
        if self.is_default():
            return ""
        settings = asdict(self)
        if not self.example_title_before:  # added later: keeps the earlier profiles' ids
            del settings["example_title_before"]
        raw = json.dumps(settings, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:8]

    def compiled(self, name: str, flags: int = 0) -> Optional["re.Pattern[str]"]:
        value = getattr(self, name)
        return re.compile(value, flags) if value else None


def load_profile(pdf_path: Optional[str], config: Optional[Dict[str, Any]] = None
                 ) -> BookProfile:
    """Defaults, then the config's ``book`` section, then ``configs/books/<name>.yaml``."""
    values: Dict[str, Any] = dict((config or {}).get("book") or {})
    if pdf_path:
        path = PROFILE_DIR / f"{Path(pdf_path).stem}.yaml"
        if path.exists():
            values.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
            logger.info("Book profile: %s", path.name)
    known = {f.name for f in fields(BookProfile)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown book profile settings: {sorted(unknown)}")
    return BookProfile(**values)
