"""
VLM-native answer generation over document page images.

Backends:
- ``ollama``: local vision models (Qwen3.5-VL, Gemma 3, ...)
- ``openai``: any OpenAI-compatible vision endpoint
- ``transformers``: local Qwen2.5-VL style models
"""

import base64
import logging
import re
from io import BytesIO
from typing import List, Optional, Sequence

from PIL import Image

from src.llm import parse_bool_verdict

logger = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find this in the document."


class VLMGenerator:
    """Generates answers from document page images using a vision-language model."""

    def __init__(self, backend: str = "ollama", model_name: Optional[str] = None,
                 max_image_side: int = 1400, **kwargs):
        self.backend = backend
        self.model_name = model_name
        self.max_image_side = max_image_side
        self.kwargs = kwargs
        self._model = None
        self._grader = None
        self._processor = None

        if backend == "transformers":
            self._init_transformers(model_name or "Qwen/Qwen2.5-VL-3B-Instruct")
        elif backend == "openai":
            self._init_openai(model_name or "gpt-4o-mini")
        elif backend == "ollama":
            self._init_ollama(model_name or "qwen3.5:4b")
        else:
            raise ValueError(f"Unknown backend: {backend}")

    # ---------------- backends ----------------

    def _init_transformers(self, model_name: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_name = model_name
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto",
        ).eval()
        self._processor = AutoProcessor.from_pretrained(model_name)

    def _init_openai(self, model_name: str):
        from openai import OpenAI

        self._model = OpenAI(**{k: v for k, v in self.kwargs.items()
                                if k in ("api_key", "base_url", "timeout")})
        self.model_name = model_name

    def _init_ollama(self, model_name: str):
        from langchain_ollama.llms import OllamaLLM

        self.model_name = model_name
        common = dict(
            model=model_name,
            base_url=self.kwargs.get("base_url", "http://localhost:11434"),
            timeout=self.kwargs.get("timeout", 120),
            num_ctx=self.kwargs.get("num_ctx", 8192),
            reasoning=False,
        )
        self._model = OllamaLLM(
            **common,
            temperature=self.kwargs.get("temperature", 0.1),
            num_predict=self.kwargs.get("max_tokens", 768),
        )
        self._grader = OllamaLLM(**common, temperature=0.0, num_predict=64, format="json")

    # ---------------- helpers ----------------

    def _fit(self, img: Image.Image) -> Image.Image:
        if max(img.size) <= self.max_image_side:
            return img
        img = img.copy()
        img.thumbnail((self.max_image_side, self.max_image_side))
        return img

    def _image_to_base64(self, img: Image.Image) -> str:
        buf = BytesIO()
        self._fit(img).convert("RGB").save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def _format_chat_context(chat_history: Optional[list]) -> str:
        if not chat_history:
            return ""
        lines = []
        for msg in chat_history[-6:]:
            role = getattr(msg, "type", "unknown")
            content = getattr(msg, "content", str(msg))
            if role == "human":
                lines.append(f"User: {content}")
            elif role == "ai":
                lines.append(f"Assistant: {content}")
        return ("Previous conversation:\n" + "\n".join(lines) + "\n\n") if lines else ""

    def _chat(self, prompt: str, images: Sequence[Image.Image], grader: bool = False) -> str:
        if self.backend == "ollama":
            llm = self._grader if grader else self._model
            b64 = [self._image_to_base64(i) for i in images]
            return str(llm.bind(images=b64).invoke(prompt) if b64 else llm.invoke(prompt))
        if self.backend == "openai":
            content = [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{self._image_to_base64(i)}"}}
                for i in images
            ] + [{"type": "text", "text": prompt}]
            extra = {"response_format": {"type": "json_object"}} if grader else {}
            resp = self._model.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": content}],
                max_tokens=64 if grader else 768,
                **extra,
            )
            return resp.choices[0].message.content or ""
        # transformers
        messages = [{"role": "user", "content": [
            *[{"type": "image", "image": self._fit(i)} for i in images],
            {"type": "text", "text": prompt},
        ]}]
        inputs = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self._model.device)
        out = self._model.generate(**inputs, max_new_tokens=64 if grader else 768)
        return self._processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]

    # ---------------- public API ----------------

    def generate(
        self,
        question: str,
        page_images: List[Image.Image],
        chat_history: Optional[list] = None,
        page_numbers: Optional[List[int]] = None,
    ) -> str:
        if not page_images:
            return NOT_FOUND
        labels = page_numbers or list(range(1, len(page_images) + 1))
        prompt = (
            f"{self._format_chat_context(chat_history)}"
            f"You are given {len(page_images)} document page image(s), numbered 1 to "
            f"{len(page_images)} in the order attached. Answer the question using ONLY these "
            "images. Cite the image you used with its number in square brackets, e.g. [1] or "
            "[2]. Do not mention page numbers printed on the images. If the images do not "
            f'contain the answer, reply exactly: "{NOT_FOUND}"\n\n'
            f"Question: {question}"
        )
        return self.cite_pages(self._chat(prompt, page_images).strip(), labels)

    @staticmethod
    def cite_pages(answer: str, page_numbers: List[int]) -> str:
        """Rewrite image-position citations ([1], [image 2], (image 3)) to real pages.

        Small VLMs copy the page numbers printed on the scan instead of the labels
        they are given, so the model cites positions and the mapping is done here.
        """
        def page_for(n: str) -> Optional[int]:
            i = int(n) - 1
            return page_numbers[i] if 0 <= i < len(page_numbers) else None

        def repl(m):
            p = page_for(m.group(1))
            return f"[p. {p}]" if p is not None else m.group(0)

        answer = re.sub(r"\[(?:image|img)?\s*(\d{1,2})\]", repl, answer, flags=re.I)
        return re.sub(r"\((?:image|img)\s*(\d{1,2})\)", repl, answer, flags=re.I)

    def grade_page(self, question: str, page_image: Image.Image) -> Optional[bool]:
        """Return True/False relevance, or None if the model call or parse failed."""
        prompt = (
            "Does this document page contain information that helps answer the question? "
            'Reply with JSON only: {"relevant": true} or {"relevant": false}.\n\n'
            f"Question: {question}"
        )
        try:
            return parse_bool_verdict(self._chat(prompt, [page_image], grader=True))
        except Exception as e:
            logger.warning("Page grading failed: %s", e)
            return None

    def score_relevance(self, question: str, page_image: Image.Image) -> Optional[float]:
        """Relevance as 1.0 / 0.0, or None when the grade could not be obtained."""
        verdict = self.grade_page(question, page_image)
        return None if verdict is None else float(verdict)
