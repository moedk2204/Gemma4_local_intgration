"""Turn uploaded bytes into what Gemma 4 expects: 16 kHz mono audio, PDF text,
or page images.

Audio is the phase-1 path and is deliberately forgiving about containers: the
browser hands us whatever ``MediaRecorder`` produced (usually WebM/Opus) while
``cli.py`` hands us a clean WAV. Both end up as mono float32 at 16 kHz.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from config import config

log = logging.getLogger("gemma.media")

SAMPLE_RATE = config.SAMPLE_RATE


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
def _as_stream(source: Any):
    """Normalise str | Path | bytes | file-like into something readable."""
    if isinstance(source, (str, Path)):
        return str(source), None
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        return io.BytesIO(data), data
    data = source.read()
    return io.BytesIO(data), data


def _decode_with_av(data: bytes) -> np.ndarray:
    """Fallback decoder for containers libsndfile cannot read (WebM/Opus, MP4).

    PyAV ships its own ffmpeg libraries, so this stays fully offline with no
    external binary on PATH.
    """
    import av  # imported lazily: only browser uploads need it

    with av.open(io.BytesIO(data)) as container:
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=SAMPLE_RATE
        )
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("no audio frames could be decoded")
    return np.concatenate(chunks).astype(np.float32)


def load_audio_16k(source: Any, max_seconds: float | None = None) -> np.ndarray:
    """Any audio source -> mono float32 @ 16 kHz (what the audio encoder wants).

    Longer clips are trimmed: Gemma 4 spends ~25 audio tokens per second and
    degrades past ~30 s, and on CPU every extra token is wall-clock time.
    """
    stream, raw = _as_stream(source)
    try:
        wav, _ = librosa.load(stream, sr=SAMPLE_RATE, mono=True)
    except Exception as exc:  # noqa: BLE001 — any decode failure gets the fallback
        if raw is None:
            raise
        log.info("libsndfile could not read the upload (%s); trying PyAV", exc)
        wav = _decode_with_av(raw)

    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise ValueError("decoded audio is empty")

    limit = config.MAX_AUDIO_SECONDS if max_seconds is None else max_seconds
    max_samples = int(limit * SAMPLE_RATE)
    if limit and wav.size > max_samples:
        log.warning(
            "audio is %.1fs, trimming to %.0fs", wav.size / SAMPLE_RATE, limit
        )
        wav = wav[:max_samples]
    return wav


def save_wav(path: str | Path, wav: np.ndarray) -> None:
    """Write a mono float32 array as a 16 kHz WAV (used by cli.py)."""
    sf.write(str(path), np.asarray(wav, dtype=np.float32), SAMPLE_RATE)


def audio_duration(wav: np.ndarray) -> float:
    return len(wav) / SAMPLE_RATE


# --------------------------------------------------------------------------
# Image
# --------------------------------------------------------------------------
def load_image(source: Any, max_dim: int | None = None):
    """Any image source -> RGB ``PIL.Image``, rotated upright and size-capped.

    Two things matter for a photo taken on a phone: portrait shots are often
    landscape pixels plus an EXIF orientation tag, so without ``exif_transpose``
    the model is handed a sideways picture; and the raw resolution is far more
    than the vision encoder needs, which on CPU is paid in seconds.
    """
    from PIL import Image, ImageOps  # imported lazily, like the PDF helpers

    max_dim = config.IMAGE_MAX_DIM if max_dim is None else max_dim
    stream, _ = _as_stream(source)
    image = ImageOps.exif_transpose(Image.open(stream)).convert("RGB")

    if max_dim and max(image.size) > max_dim:
        before = image.size
        image.thumbnail((max_dim, max_dim), Image.LANCZOS)
        log.info("image %dx%d -> %dx%d", *before, *image.size)
    return image


# --------------------------------------------------------------------------
# PDF (phase 2)
# --------------------------------------------------------------------------
@dataclass
class PdfContent:
    """What we managed to pull out of a PDF, and how."""

    mode: str = "empty"  # "text" (PyMuPDF) | "images" (scanned fallback) | "empty"
    text: str = ""
    images: list = field(default_factory=list)  # PIL.Image, only when mode == "images"
    n_pages: int = 0
    n_text_pages: int = 0
    truncated: bool = False

    def describe(self) -> str:
        if self.mode == "text":
            note = " (trimmed)" if self.truncated else ""
            return f"{self.n_pages} page(s), text extracted{note}"
        if self.mode == "images":
            return f"{self.n_pages} page(s), scanned — sent {len(self.images)} page image(s)"
        return f"{self.n_pages} page(s), no readable content"


def _open_pdf(source: Any):
    import fitz  # PyMuPDF, imported lazily so phase 1 never needs it

    if isinstance(source, (str, Path)):
        return fitz.open(str(source))
    if isinstance(source, (bytes, bytearray, memoryview)):
        return fitz.open(stream=bytes(source), filetype="pdf")
    return fitz.open(stream=source.read(), filetype="pdf")


def pdf_to_text(source: Any, max_chars: int | None = None) -> PdfContent:
    """Cheap path: PyMuPDF text extraction, page by page."""
    max_chars = config.PDF_MAX_CHARS if max_chars is None else max_chars
    parts: list[str] = []
    n_text_pages = 0

    with _open_pdf(source) as doc:
        n_pages = doc.page_count
        for i, page in enumerate(doc, start=1):
            text = (page.get_text() or "").strip()
            if len(text) >= config.PDF_MIN_CHARS_PER_PAGE:
                n_text_pages += 1
            if text:
                parts.append(f"--- page {i} ---\n{text}")

    joined = "\n\n".join(parts)
    truncated = len(joined) > max_chars
    if truncated:
        joined = joined[:max_chars] + "\n\n[... document trimmed ...]"

    return PdfContent(
        mode="text" if joined else "empty",
        text=joined,
        n_pages=n_pages,
        n_text_pages=n_text_pages,
        truncated=truncated,
    )


def pdf_to_images(source: Any, dpi: int | None = None, max_pages: int | None = None) -> list:
    """Scanned-PDF path: render pages to PIL images for Gemma's vision input."""
    from PIL import Image

    dpi = config.PDF_IMAGE_DPI if dpi is None else dpi
    max_pages = config.PDF_MAX_IMAGE_PAGES if max_pages is None else max_pages

    images = []
    with _open_pdf(source) as doc:
        for page in doc:
            if len(images) >= max_pages:
                break
            pix = page.get_pixmap(dpi=dpi)
            images.append(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    return images


def extract_pdf(source: Any) -> PdfContent:
    """Text extraction by default; page images when the PDF looks scanned.

    ``source`` is read twice, so bytes are required for the image fallback —
    callers pass the uploaded bytes, not a consumed stream.
    """
    content = pdf_to_text(source)
    scanned = content.mode == "empty" or content.n_text_pages == 0
    if not scanned:
        return content

    log.info("PDF has no extractable text — falling back to page images")
    images = pdf_to_images(source)
    if not images:
        return content
    return PdfContent(
        mode="images",
        images=images,
        n_pages=content.n_pages,
        n_text_pages=0,
    )
