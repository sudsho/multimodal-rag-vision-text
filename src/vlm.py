"""vision-language model wrapper. defaults to llava-1.5-7b via huggingface."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import Config


@dataclass
class VLMResponse:
    text: str
    used_images: list[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ExtractiveVLM:
    """CPU replacement for LLaVA. No generation: it returns the top grounded
    context passage verbatim plus the images it was given. Same .answer()
    surface as LlavaVLM so the API can swap it in when there is no GPU."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def answer(
        self,
        question: str,
        context: str,
        images: Optional[list[Path]] = None,
        max_new_tokens: int = 256,
    ) -> VLMResponse:
        images = images or []
        # context is "\n---\n".join of "[doc p] text"; take the first passage
        first = next((ln for ln in context.split("\n---\n") if ln.strip()), "").strip()
        if not first or first.startswith("(no textual context"):
            text = "not in the documents"
        else:
            cite = f" (see figure: {images[0].name})" if images else ""
            text = f"{first}{cite}"
        return VLMResponse(
            text=text,
            used_images=[str(p) for p in images],
            prompt_tokens=len(context.split()),
            completion_tokens=len(text.split()),
        )


class LlavaVLM:
    """wraps an LLaVA-style processor + model. lazy load to keep startup snappy."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(self.cfg.vlm_model)
        dtype = torch.float16 if self.cfg.device != "cpu" else torch.float32
        self._model = LlavaForConditionalGeneration.from_pretrained(
            self.cfg.vlm_model, torch_dtype=dtype
        ).to(self.cfg.device)
        self._model.eval()

    def answer(
        self,
        question: str,
        context: str,
        images: Optional[list[Path]] = None,
        max_new_tokens: int = 256,
    ) -> VLMResponse:
        self._load()
        import torch
        from PIL import Image

        ims = [Image.open(p).convert("RGB") for p in (images or [])]
        prompt = (
            "USER: "
            + ("<image>\n" * len(ims))
            + f"Context:\n{context}\n\nQuestion: {question}\n"
            + "Answer using ONLY the context. cite figure numbers when relevant.\nASSISTANT:"
        )
        inputs = self._processor(text=prompt, images=ims or None, return_tensors="pt").to(
            self.cfg.device
        )
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self._processor.batch_decode(out, skip_special_tokens=True)[0]
        if "ASSISTANT:" in text:
            text = text.split("ASSISTANT:", 1)[1].strip()
        return VLMResponse(
            text=text,
            used_images=[str(p) for p in (images or [])],
            prompt_tokens=int(inputs["input_ids"].shape[-1]),
            completion_tokens=int(out.shape[-1] - inputs["input_ids"].shape[-1]),
        )
