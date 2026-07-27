"""FastAPI entry point: record a voice note, get a text answer — offline, on CPU.

    GET  /        one-button recording page
    GET  /health  model id + whether the weights are loaded
    POST /ask     multipart(audio[, image][, pdf][, prompt]) -> {"answer", ...}

The model is loaded once in ``lifespan`` and kept warm on ``app.state``; each
request offloads ``model.generate`` to a thread so the server stays responsive
while the CPU grinds through a few tokens per second.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import config
from core.engine import GemmaMultimodal
from core.media import audio_duration, extract_pdf, load_audio_16k, load_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gemma")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Config: %s", config.summary())
    app.state.engine = GemmaMultimodal()
    # One conversation for one local user; POST /reset starts a fresh one.
    app.state.history = []
    if config.PRELOAD_MODEL:
        log.info("Loading the model now (first run downloads ~10 GB) ...")
        app.state.engine.load()
    else:
        log.info("PRELOAD_MODEL=false — the first request will pay the load cost")
    log.info("Ready. Open http://%s:%s", config.HOST, config.PORT)
    yield


app = FastAPI(title="Gemma 4 Voice-Note Chat", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health():
    engine: GemmaMultimodal = app.state.engine
    return {
        "status": "ok",
        "model": engine.model_id,
        "ready": engine.ready,
        "load_seconds": round(engine.load_seconds, 1),
        "turns": len(app.state.history) // 2,
        "config": config.summary(),
    }


@app.post("/reset")
async def reset():
    """Forget the conversation so far — the next question starts clean."""
    app.state.history.clear()
    log.info("history cleared")
    return {"status": "ok", "turns": 0}


def _describe_inputs(wav, images, pdf_text) -> str:
    """Stand-in text for a turn that carried no words of its own.

    A voice note is never transcribed, so there is nothing verbatim to keep; the
    assistant's answer is what a follow-up question actually needs.
    """
    parts = []
    if wav is not None:
        parts.append("a voice note")
    if images:
        parts.append("an image")
    if pdf_text:
        parts.append("a document")
    return f"(sent {' and '.join(parts)})" if parts else "(no question)"


@app.post("/ask")
async def ask(
    audio: UploadFile | None = File(default=None),
    pdf: UploadFile | None = File(default=None),
    image: UploadFile | None = File(default=None),
    prompt: str | None = Form(default=None),
    max_new_tokens: int | None = Form(default=None),
):
    engine: GemmaMultimodal = app.state.engine

    wav = None
    if audio is not None:
        raw = await audio.read()
        if not raw:
            raise HTTPException(400, "the uploaded audio file is empty")
        try:
            wav = load_audio_16k(raw)
        except Exception as exc:  # noqa: BLE001 — surface decode errors to the UI
            log.exception("could not decode the uploaded audio")
            raise HTTPException(400, f"could not decode the audio: {exc}") from exc
        log.info("audio: %.1fs from %s", audio_duration(wav), audio.filename or "upload")

    # One list for every picture the model will see: an uploaded image first,
    # then any page images a scanned PDF had to fall back to.
    images: list = []
    if image is not None:
        raw_image = await image.read()
        if not raw_image:
            raise HTTPException(400, "the uploaded image is empty")
        try:
            images.append(load_image(raw_image))
        except Exception as exc:  # noqa: BLE001 — surface decode errors to the UI
            log.exception("could not decode the uploaded image")
            raise HTTPException(400, f"could not read the image: {exc}") from exc
        log.info("image: %s -> %dx%d", image.filename or "upload", *images[0].size)

    pdf_text, pdf_note = None, None
    if pdf is not None:
        raw_pdf = await pdf.read()
        if not raw_pdf:
            raise HTTPException(400, "the uploaded PDF is empty")
        try:
            content = extract_pdf(raw_pdf)
        except Exception as exc:  # noqa: BLE001
            log.exception("could not read the uploaded PDF")
            raise HTTPException(400, f"could not read the PDF: {exc}") from exc
        pdf_text = content.text or None
        images.extend(content.images)
        pdf_note = content.describe()
        log.info("pdf: %s — %s", pdf.filename or "upload", pdf_note)

    if wav is None and not pdf_text and not images and not (prompt or "").strip():
        raise HTTPException(
            400, "send an audio recording, an image, a PDF, or a text prompt"
        )

    history = app.state.history
    try:
        answer = await engine.ask(
            audio=wav,
            images=images or None,
            pdf_text=pdf_text,
            prompt=(prompt or "").strip() or None,
            max_new_tokens=max_new_tokens,
            # A copy: the live list must not shift under a running generate.
            history=list(history) if config.MAX_HISTORY_TURNS else None,
        )
    except Exception as exc:  # noqa: BLE001 — never leak a bare 500 to the page
        log.exception("generation failed")
        raise HTTPException(500, f"generation failed: {exc}") from exc

    if config.MAX_HISTORY_TURNS:
        history.append(
            {
                "role": "user",
                "text": (prompt or "").strip() or _describe_inputs(wav, images, pdf_text),
            }
        )
        history.append({"role": "assistant", "text": answer.text})
        # Keep only the most recent exchanges: every one of them is re-encoded
        # on the next request.
        del history[: max(0, len(history) - 2 * config.MAX_HISTORY_TURNS)]

    payload = answer.as_dict()
    payload["turns"] = len(history) // 2
    if pdf_note:
        payload["pdf"] = pdf_note
    return payload


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=False)
