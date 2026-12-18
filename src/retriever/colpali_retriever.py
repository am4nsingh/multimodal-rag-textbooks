"""
ColPali/ColQwen vision-native document retriever.

Embeds document pages directly as images using a vision-language model,
producing patch-level embeddings scored with late interaction (MaxSim).
Embeddings and rendered pages are persisted per (model, PDF hash), so
re-opening the same document does not re-embed it.
"""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image

logger = logging.getLogger(__name__)


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ColPaliRetriever:
    def __init__(
        self,
        model_name: str = "vidore/colpali-v1.2",
        device: Optional[str] = None,
        store_dir: str = "./data/colpali",
    ):
        self.page_embeddings: List[torch.Tensor] = []
        self._pages_dir: Optional[Path] = None
        self._num_pages = 0
        self.model_name = model_name
        self.store_root = Path(store_dir) / re.sub(r"[^A-Za-z0-9]+", "_", model_name).lower()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        name = model_name.lower()
        # device_map instead of .to(): newer transformers loads large models with
        # meta tensors, and .to() fails on those.
        if "colqwen2.5" in name or "colqwen2_5" in name:
            from colpali_engine.models import ColQwen2_5 as Model, ColQwen2_5_Processor as Proc
        elif "colqwen2" in name:
            from colpali_engine.models import ColQwen2 as Model, ColQwen2Processor as Proc
        else:
            from colpali_engine.models import ColPali as Model, ColPaliProcessor as Proc
        self.model = Model.from_pretrained(model_name, torch_dtype=dtype, device_map=self.device).eval()
        self.processor = Proc.from_pretrained(model_name)
        if Model.__name__ == "ColPali":
            self._reload_lora_adapter(model_name)

    def _reload_lora_adapter(self, model_name: str):
        """Load ColPali LoRA weights whose keys transformers 5.x fails to remap.

        Adapter checkpoints like vidore/colpali-v1.2 store keys as
        ``base_model.model.model.language_model.model.layers.N...lora_A.weight``,
        while the model built by colpali-engine on transformers 5.x expects
        ``model.model.language_model.layers.N...lora_A.default.weight``. The
        built-in conversion mapping does not cover adapter keys, so the LoRA
        layers are left randomly initialized and retrieval degrades to noise.
        """
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        try:
            adapter_file = hf_hub_download(model_name, "adapter_model.safetensors")
        except Exception:
            return  # Not an adapter checkpoint; weights were loaded in full.

        replacements = [
            ("model.language_model.model.", "model.model.language_model."),
            ("model.vision_tower.", "model.model.vision_tower."),
            ("model.multi_modal_projector.", "model.model.multi_modal_projector."),
        ]
        model_keys = set(self.model.state_dict().keys())
        remapped = {}
        for key, tensor in load_file(adapter_file).items():
            new_key = key.removeprefix("base_model.model.")
            for old, new in replacements:
                if new_key.startswith(old):
                    new_key = new + new_key[len(old):]
                    break
            new_key = new_key.replace(".lora_A.weight", ".lora_A.default.weight")
            new_key = new_key.replace(".lora_B.weight", ".lora_B.default.weight")
            remapped[new_key] = tensor

        unmatched = [k for k in remapped if k not in model_keys]
        if unmatched:
            raise RuntimeError(
                f"{len(unmatched)} ColPali adapter weights could not be mapped onto the "
                f"model (e.g. {unmatched[0]!r}); check colpali-engine/transformers versions."
            )
        dtype = next(self.model.parameters()).dtype
        self.model.load_state_dict({k: v.to(dtype) for k, v in remapped.items()}, strict=False)
        logger.info("Reloaded %d ColPali LoRA adapter tensors", len(remapped))

    # ---------------- indexing ----------------

    def index_pdf(self, pdf_path: str, dpi: int = 100, batch_size: int = 1,
                  render_chunk: int = 16, force: bool = False) -> int:
        """Render and embed every page, or load a previously saved index."""
        from pdf2image import convert_from_path, pdfinfo_from_path

        source_id = _file_sha256(pdf_path)[:16]
        out_dir = self.store_root / source_id
        pages_dir = out_dir / "pages"
        emb_path = out_dir / "embeddings.pt"
        meta_path = out_dir / "meta.json"

        if not force and emb_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("dpi") == dpi:
                self.page_embeddings = torch.load(emb_path, weights_only=True)
                self._pages_dir = pages_dir
                self._num_pages = len(self.page_embeddings)
                logger.info("Loaded ColPali index for %s (%d pages)", pdf_path, self._num_pages)
                return self._num_pages

        pages_dir.mkdir(parents=True, exist_ok=True)
        total = int(pdfinfo_from_path(pdf_path)["Pages"])
        embeddings: List[torch.Tensor] = []
        for start in range(1, total + 1, render_chunk):
            end = min(total, start + render_chunk - 1)
            images = [im.convert("RGB") for im in
                      convert_from_path(pdf_path, dpi=dpi, first_page=start, last_page=end)]
            for offset, img in enumerate(images):
                img.save(pages_dir / f"page_{start + offset:04d}.jpg", quality=90)
            for i in range(0, len(images), batch_size):
                batch = images[i:i + batch_size]
                with torch.no_grad():
                    inputs = self.processor.process_images(batch).to(self.model.device)
                    out = self.model(**inputs)
                # Keep only real (unpadded) positions: pages can differ in patch count.
                mask = inputs.get("attention_mask")
                for j in range(out.shape[0]):
                    emb = out[j]
                    if mask is not None:
                        emb = emb[mask[j].bool()]
                    embeddings.append(emb.to("cpu", torch.float16))
            logger.info("ColPali: embedded pages %d-%d of %d", start, end, total)

        torch.save(embeddings, emb_path)
        meta_path.write_text(
            json.dumps({"source": Path(pdf_path).name, "pages": total, "dpi": dpi,
                        "model": self.model_name}),
            encoding="utf-8",
        )
        self.page_embeddings = embeddings
        self._pages_dir = pages_dir
        self._num_pages = total
        return total

    # ---------------- retrieval ----------------

    def _encode_query(self, query: str):
        with torch.no_grad():
            q_inputs = self.processor.process_queries([query]).to(self.model.device)
            return q_inputs, self.model(**q_inputs)[0]

    def offload_to_cpu(self):
        """Move the model to CPU (bfloat16) to free GPU memory; queries stay correct, just slower."""
        self.model.to("cpu", dtype=torch.bfloat16)
        self.device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release(self):
        """Drop the model entirely (embeddings and saved pages are kept)."""
        del self.model
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_page(self, page_number: int) -> Image.Image:
        with Image.open(self._pages_dir / f"page_{page_number:04d}.jpg") as im:
            return im.convert("RGB")

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, float, Image.Image]]:
        """Return ``(page_number (1-based), score, page_image)`` for the top-k pages."""
        if not self.page_embeddings:
            raise RuntimeError("No pages indexed. Call index_pdf() first.")

        try:
            q_inputs, q_emb = self._encode_query(query)
        except RuntimeError as e:  # torch.OutOfMemoryError / AcceleratorError subclass this
            if self.model.device.type != "cuda" or "out of memory" not in str(e).lower():
                raise
            # Typical on 8 GB GPUs once the answering VLM is loaded alongside ColPali.
            logger.warning("ColPali query ran out of GPU memory; moving ColPali to CPU")
            self.offload_to_cpu()
            q_inputs, q_emb = self._encode_query(query)
        mask = q_inputs.get("attention_mask")
        if mask is not None:
            q_emb = q_emb[mask[0].bool()]

        scores = self.processor.score_multi_vector(
            [q_emb.float().cpu()], [p.float() for p in self.page_embeddings],
            device=self.model.device,
        )[0]
        top = scores.topk(k=min(k, self._num_pages)).indices.tolist()
        return [(i + 1, float(scores[i]), self._load_page(i + 1)) for i in top]

    def retrieve_images(self, query: str, k: int = 3) -> List[Image.Image]:
        return [img for _, _, img in self.retrieve(query, k=k)]
