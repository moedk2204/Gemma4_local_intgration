"""The one multimodal engine: Gemma 4 hears the voice note and writes the answer.

Built directly from the validated probe in ``../stt-tts/audio_probe.py`` — same
load arguments, same ``{"type": "audio", "audio": <np.ndarray>}`` message shape,
same greedy decode. Audio, PDF text and page images are just different content
blocks in the same chat message, which is why there is no separate STT stage and
no per-language routing: one model covers ~140 languages in both directions.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

from config import config

log = logging.getLogger("gemma.engine")


@dataclass
class Answer:
    text: str
    language: str
    n_tokens: int
    seconds: float
    # Generation stopped at the ceiling rather than finishing its sentence.
    truncated: bool = False

    @property
    def tokens_per_second(self) -> float:
        return self.n_tokens / self.seconds if self.seconds else 0.0

    def as_dict(self) -> dict:
        return {
            "answer": self.text,
            "language": self.language,
            "tokens": self.n_tokens,
            "seconds": round(self.seconds, 1),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "truncated": self.truncated,
        }


# Enough to label the reply in the UI. Script first (Arabic is unambiguous),
# then a few function words that are common and mutually exclusive enough.
_LANG_HINTS = {
    "fr": (" le ", " la ", " les ", " est ", " une ", " vous ", " pour ", " qui ", " dans "),
    "es": (" el ", " los ", " las ", " es ", " una ", " usted ", " para ", " que ", " con "),
    "en": (" the ", " is ", " are ", " you ", " for ", " with ", " that ", " and "),
}


def guess_language(text: str) -> str:
    """Best-effort label for the answer's language (display only, never routing)."""
    if not text:
        return "unknown"
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    padded = f" {text.lower()} "
    scores = {
        lang: sum(padded.count(word) for word in words)
        for lang, words in _LANG_HINTS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] else "unknown"


class GemmaMultimodal:
    """Loads Gemma 4 once and answers multimodal prompts.

    Generation is serialised behind a lock: on CPU two concurrent generates only
    fight over the same cores, and the processor/model are not reentrant.
    """

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id or config.GEMMA_MODEL_ID
        self.revision = revision or config.GEMMA_REVISION
        self.device = device or config.DEVICE
        self.dtype = getattr(torch, dtype or config.DTYPE)
        self.processor = None
        self.model = None
        self.load_seconds = 0.0
        self._supports_system_role = True
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Pull the weights into RAM. ~30–90 s, and the first run downloads ~10 GB."""
        if self.ready:
            return
        log.info(
            "loading %s%s on %s/%s ...",
            self.model_id,
            f"@{self.revision[:8]}" if self.revision else "",
            self.device,
            self.dtype,
        )
        t0 = time.time()
        # Same kwargs for both: an unpinned revision would re-download ~10 GB
        # whenever the upstream repo is re-uploaded.
        source = {"pretrained_model_name_or_path": self.model_id}
        if self.revision:
            source["revision"] = self.revision

        self.processor = AutoProcessor.from_pretrained(**source, padding_side="left")
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            **source,
            dtype=self.dtype,
            device_map=self.device,
            low_cpu_mem_usage=True,
            attn_implementation=config.ATTN_IMPLEMENTATION,
        )
        self.load_seconds = time.time() - t0
        self._supports_system_role = self._probe_system_role()
        log.info("model ready in %.0fs", self.load_seconds)

    def _probe_system_role(self) -> bool:
        """Render a throwaway prompt to see if this chat template accepts a system turn.

        Cheaper and clearer than exception handling around every real request:
        templates that reject the role fail on a two-line render, not mid-generate.
        """
        probe = [
            {"role": "system", "content": [{"type": "text", "text": "test"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ]
        try:
            self.processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
            return True
        except Exception as exc:  # noqa: BLE001 — any template error means "inline it"
            log.info("chat template rejects a system role (%s); inlining it", exc)
            return False

    # -- prompting ---------------------------------------------------------
    @staticmethod
    def _system_prompt(
        audio: np.ndarray | None, images: list | None, pdf_text: str | None
    ) -> str:
        """Describe only the inputs this request actually carries.

        A text-only question used to be answered with "please provide the voice
        note", because the system turn always announced one. Forbidding the
        question outright did not help — the fix is to not mention audio at all
        when there is none.
        """
        if config.SYSTEM_PROMPT:
            return config.SYSTEM_PROMPT
        parts = [config.SYSTEM_PROMPT_BASE]
        if audio is not None:
            parts.append(config.SYSTEM_CLAUSE_AUDIO)
        elif not images:
            # Typed, and nothing expensive attached: this is the long-answer path.
            parts.append(config.SYSTEM_CLAUSE_TEXT)
        if images:
            parts.append(config.SYSTEM_CLAUSE_IMAGE)
        if pdf_text:
            parts.append(config.SYSTEM_CLAUSE_DOC)
        return " ".join(parts)

    def _build_messages(
        self,
        audio: np.ndarray | None,
        images: list | None,
        pdf_text: str | None,
        prompt: str,
        history: list[dict] | None = None,
    ) -> list[dict]:
        # Past turns are replayed as plain text only. Re-sending the original
        # audio or page images would make every follow-up re-encode them, and
        # audio alone is ~25 tokens per second of speech; the assistant's own
        # previous answer is what a "tell me more" actually needs.
        past = [
            {"role": turn["role"], "content": [{"type": "text", "text": turn["text"]}]}
            for turn in history or []
            if turn.get("text")
        ]

        content: list[dict] = []
        if audio is not None:
            content.append({"type": "audio", "audio": audio})
        for image in images or []:
            content.append({"type": "image", "image": image})
        if pdf_text:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Here is the attached document. Use it to answer:\n\n"
                        f"{pdf_text}"
                    ),
                }
            )
        system = self._system_prompt(audio, images, pdf_text)
        if self._supports_system_role:
            content.append({"type": "text", "text": prompt})
            return [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                *past,
                {"role": "user", "content": content},
            ]

        # No system turn available: fold the instructions into the user message.
        content.append({"type": "text", "text": f"{system}\n\n{prompt}"})
        return [*past, {"role": "user", "content": content}]

    def _encode(self, messages: list[dict]):
        return self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            # Tells the feature extractor the arrays are already at 16 kHz.
            processor_kwargs={"sampling_rate": config.SAMPLE_RATE},
        ).to(self.model.device)

    # -- inference ---------------------------------------------------------
    def ask_sync(
        self,
        audio: np.ndarray | None = None,
        images: list | None = None,
        pdf_text: str | None = None,
        prompt: str | None = None,
        max_new_tokens: int | None = None,
        history: list[dict] | None = None,
    ) -> Answer:
        """Blocking generate. Use :meth:`ask` from async code."""
        if not self.ready:
            self.load()
        if audio is None and not images and not pdf_text and not prompt:
            raise ValueError("nothing to ask about: no audio, document or prompt")

        # With no audio the default prompt must not refer to "this voice note".
        if not prompt:
            prompt = (
                config.DEFAULT_PROMPT
                if audio is not None
                else config.DEFAULT_ATTACHMENT_PROMPT
            )
        if max_new_tokens is None:
            # Match the ceiling to the clause chosen above: a typed question gets
            # room for a paragraph, audio and image turns stay short.
            max_new_tokens = (
                config.MAX_NEW_TOKENS
                if audio is not None or images
                else config.MAX_NEW_TOKENS_TEXT
            )
        messages = self._build_messages(audio, images, pdf_text, prompt, history)

        with self._lock:
            inputs = self._encode(messages)
            input_len = inputs["input_ids"].shape[-1]
            log.info("generating (%d input tokens, CPU is a few tok/s) ...", input_len)
            t0 = time.time()
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
            seconds = time.time() - t0
            # Decode only what was newly generated, never the prompt.
            text = self.processor.decode(
                out[0][input_len:], skip_special_tokens=True
            ).strip()

        n_tokens = int(out.shape[-1] - input_len)
        answer = Answer(
            text,
            guess_language(text),
            n_tokens,
            seconds,
            truncated=n_tokens >= max_new_tokens,
        )
        log.info(
            "answered in %.0fs (%d tokens, %.2f tok/s, lang=%s)%s",
            seconds,
            n_tokens,
            answer.tokens_per_second,
            answer.language,
            " [hit the token ceiling]" if answer.truncated else "",
        )
        return answer

    async def ask(self, **kwargs: Any) -> Answer:
        """Same as :meth:`ask_sync`, off the event loop so the server stays live."""
        return await asyncio.to_thread(self.ask_sync, **kwargs)
