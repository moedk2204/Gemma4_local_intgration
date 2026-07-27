"""Single source of environment configuration.

Nothing else in the codebase reads ``os.environ`` — everything imports ``config``
from here. One env var per swappable choice, so changing the model (or the
answer length, or the port) never means touching code.

``ENV`` selects which ``.env.<ENV>`` file is loaded (default ``local``). Real
environment variables always win over the file.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

ENV = os.getenv("ENV", "local")
_env_file = BASE_DIR / f".env.{ENV}"
if _env_file.exists():
    load_dotenv(_env_file, override=False)


def _get(name: str, default: str | None = None) -> str | None:
    val = os.getenv(name, default)
    if val is not None:
        val = val.strip()
    return val or default


def _get_bool(name: str, default: bool = False) -> bool:
    return _get(name, str(default)).lower() in ("1", "true", "yes", "on")


# The audio encoder is fixed at 16 kHz mono; this is not a tunable.
SAMPLE_RATE = 16000


class Config:
    ENV = ENV

    # ---- Server ----
    HOST = _get("HOST", "127.0.0.1")
    PORT = int(_get("PORT", "8000"))

    # ---- Model ----
    # google/gemma-4-E4B-it (quality) | google/gemma-4-E2B-it (fast fallback)
    GEMMA_MODEL_ID = _get("GEMMA_MODEL_ID", "google/gemma-4-E4B-it")
    # Pin a commit so an upstream re-upload does not silently trigger a fresh
    # ~10 GB download of weights you already have. Empty = whatever main points at.
    GEMMA_REVISION = _get("GEMMA_REVISION")
    # Never touch the network: use the HF cache only (fails loudly if it misses).
    OFFLINE = _get_bool("OFFLINE", False)
    DEVICE = _get("DEVICE", "cpu")
    # bfloat16 is what the CPU probe validated; float32 doubles RAM.
    DTYPE = _get("DTYPE", "bfloat16")
    ATTN_IMPLEMENTATION = _get("ATTN_IMPLEMENTATION", "sdpa")
    # Load the weights at import/startup, or lazily on the first request.
    PRELOAD_MODEL = _get_bool("PRELOAD_MODEL", True)

    # ---- Generation ----
    # CPU does a few tok/s: every token here is real wall-clock time.
    MAX_NEW_TOKENS = int(_get("MAX_NEW_TOKENS", "256"))
    # Ceiling for a typed question with no audio or image — the one path fast
    # enough (~1.5-2.3 tok/s) to spend tokens on a full explanation. It is a cap,
    # not a target: generation still stops when the answer is finished.
    MAX_NEW_TOKENS_TEXT = int(_get("MAX_NEW_TOKENS_TEXT", "384"))
    # Set SYSTEM_PROMPT to take full manual control; it is then used verbatim.
    # Left unset, the engine composes the system turn from the modalities the
    # request actually contains (see GemmaMultimodal._system_prompt).
    SYSTEM_PROMPT = _get("SYSTEM_PROMPT")

    # Prompt pieces, not env knobs — edit here, or override SYSTEM_PROMPT above.
    # Naming a modality that was not sent is what made text-only questions get
    # answered with "please provide the voice note", and telling the model never
    # to ask for audio did NOT suppress it: on a model this small a negative
    # instruction primes the very thing it forbids. So the mention itself has to
    # be absent, which is why these are separate clauses.
    # Answer length is set per modality rather than globally, because length is
    # wall-clock time here: the same 300-token answer is ~2 min of typed chat but
    # 10+ min once the vision encoder is involved.
    SYSTEM_PROMPT_BASE = (
        "You are a helpful offline assistant. Answer the question directly and "
        "accurately. Reply in the same language as the question. Do not mention "
        "that you are an AI model."
    )
    # Spoken exchanges stay short: brevity suits a voice note, and audio input is
    # slow enough already without a long answer stacked on top.
    SYSTEM_CLAUSE_AUDIO = (
        "The question arrives as a short voice note: answer what was asked in "
        "the language it was spoken, keep it to one to three sentences, and do "
        "not transcribe it back unless asked."
    )
    # A typed question is the cheapest path on this CPU, so it is the one that
    # can afford a developed answer.
    SYSTEM_CLAUSE_TEXT = (
        "The user is typing, so answer at length: one or two full paragraphs "
        "that explain the how and the why, with a concrete example where it "
        "helps. Do not reply with a single short sentence."
    )
    SYSTEM_CLAUSE_IMAGE = (
        "An image is attached; use what you can see in it. Keep the answer to a "
        "few sentences."
    )
    SYSTEM_CLAUSE_DOC = "A document is attached; base the answer on its text."
    # Appended to the audio block when the caller sends no explicit prompt.
    DEFAULT_PROMPT = _get(
        "DEFAULT_PROMPT",
        "Answer the question in this voice note, in the language it was spoken.",
    )
    # Used instead when there is no audio at all (image and/or PDF only), where
    # DEFAULT_PROMPT's "this voice note" would point at nothing.
    DEFAULT_ATTACHMENT_PROMPT = _get(
        "DEFAULT_ATTACHMENT_PROMPT",
        "Describe what the attached document or image contains, concisely.",
    )

    # ---- Conversation ----
    # How many past exchanges (one user + one assistant message each) to replay
    # as context. There is no KV cache across HTTP requests, so every follow-up
    # re-encodes the whole history from scratch — this is a direct CPU cost per
    # turn, which is why it is capped and why only text is kept. 0 disables it.
    MAX_HISTORY_TURNS = int(_get("MAX_HISTORY_TURNS", "4"))

    # ---- Audio ----
    SAMPLE_RATE = SAMPLE_RATE
    # Gemma 4 encodes ~25 audio tokens/sec and tops out near 30 s of audio.
    MAX_AUDIO_SECONDS = float(_get("MAX_AUDIO_SECONDS", "30"))
    # cli.py default recording length.
    RECORD_SECONDS = float(_get("RECORD_SECONDS", "6"))

    # ---- Image ----
    # Long-edge cap applied before the processor sees the image. A phone photo is
    # several thousand pixels wide and every one of them is CPU time in the
    # vision encoder; the processor would downscale it anyway.
    IMAGE_MAX_DIM = int(_get("IMAGE_MAX_DIM", "1024"))

    # ---- PDF (phase 2) ----
    # Trim extracted text so a long PDF cannot stall CPU generation for minutes.
    PDF_MAX_CHARS = int(_get("PDF_MAX_CHARS", "12000"))
    # A page yielding less than this many characters is treated as scanned, and
    # rendered to an image for the vision path instead.
    PDF_MIN_CHARS_PER_PAGE = int(_get("PDF_MIN_CHARS_PER_PAGE", "80"))
    PDF_IMAGE_DPI = int(_get("PDF_IMAGE_DPI", "120"))
    # Hard cap on page images sent to the model — each one is expensive on CPU.
    PDF_MAX_IMAGE_PAGES = int(_get("PDF_MAX_IMAGE_PAGES", "2"))

    def summary(self) -> str:
        rev = f"@{self.GEMMA_REVISION[:8]}" if self.GEMMA_REVISION else ""
        offline = " | offline" if self.OFFLINE else ""
        return (
            f"ENV={self.ENV} | model={self.GEMMA_MODEL_ID}{rev} | device={self.DEVICE}"
            f"/{self.DTYPE} | max_new_tokens={self.MAX_NEW_TOKENS}{offline}"
        )


config = Config()

# huggingface_hub reads this at import time, so it has to be set before any
# transformers call — doing it here keeps env handling in this one file.
if config.OFFLINE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
