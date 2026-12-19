"""Factory for the Ollama-backed LLMs used across the pipeline."""

import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"


def make_llm(config: dict, role: str = "text"):
    """Build an ``OllamaLLM`` for one of the pipeline roles.

    Roles:
      - ``text``:   answer generation, query rewriting, table summaries
      - ``vision``: image summaries and answers that include images
      - ``grader``: short JSON-mode judgements (relevance grading)
      - ``answer`` / ``answer_vision``: writing answers (``models.answer_llm`` if set)

    ``reasoning=False`` disables "thinking" output on hybrid-reasoning models
    (Qwen3.x, Gemma 4) so responses contain only the answer.
    """
    from langchain_ollama.llms import OllamaLLM

    models = config["models"]
    gen = config.get("generation", {})
    model = {
        "text": models["text_llm"],
        "vision": models["vision_llm"],
        "grader": models.get("grader_llm", models["text_llm"]),
        # The model that writes answers; empty means the text/vision models. Separate so
        # a different answer model can be tried without rebuilding the index.
        "answer": models.get("answer_llm") or models["text_llm"],
        "answer_vision": models.get("answer_llm") or models["vision_llm"],
    }[role]

    kwargs: dict = dict(
        model=model,
        base_url=config.get("ollama_base_url", DEFAULT_OLLAMA_URL),
        timeout=gen.get("timeout", 120),
        temperature=0.0 if role == "grader" else gen.get("temperature", 0.1),
        num_predict=64 if role == "grader" else gen.get("max_tokens", 768),
        num_ctx=gen.get("num_ctx", 8192),
        reasoning=False,
    )
    if role == "grader":
        kwargs["format"] = "json"
    return OllamaLLM(**kwargs)


def parse_json_object(text: Any) -> Optional[dict]:
    """Best-effort extraction of the first JSON object in a model response."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def parse_bool_verdict(text: Any, key: str = "relevant") -> Optional[bool]:
    """Parse a yes/no relevance verdict. Returns ``None`` when unparseable."""
    obj = parse_json_object(text)
    if obj is not None and key in obj:
        val = obj[key]
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "relevant"):
                return True
            if low in ("false", "no", "irrelevant", "not relevant"):
                return False
        if isinstance(val, (int, float)):
            return float(val) >= 0.5
    if isinstance(text, str):
        first = text.strip().lower().split()[:1]
        if first and first[0].strip(".,:!") in ("yes", "true"):
            return True
        if first and first[0].strip(".,:!") in ("no", "false"):
            return False
    return None
