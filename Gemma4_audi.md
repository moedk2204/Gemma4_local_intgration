# Plan — `gemma4-E4b`: Offline Voice-Note Chat with Gemma 4 E4B (CPU)

## Context
A new project at `C:\Users\MoEdBouk\Desktop\AI ENGENEER PATH\gemma4-E4b`, in the spirit of the
sibling `stt-tts` service but with a different core idea:

- **Record a voice note → get a text answer**, fully **offline on CPU**.
- Use **Gemma 4 E4B's native audio understanding** (no Whisper) — already validated in
  `stt-tts/audio_probe.py`, which feeds a raw WAV straight into `Gemma4ForConditionalGeneration`
  and gets a text reply.
- **Later: read PDFs** and answer questions about them, still offline on CPU.
- Languages: **EN / FR / AR (+ ES)** — Gemma 4 is trained on ~140 languages, so **one model
  understands the spoken input AND replies in the matching language**. No separate STT and no
  per-language TTS routing needed (big simplification vs. the stt-tts multilingual roadmap, which
  needed Whisper `small` + Azure for Arabic).

Interaction is **record-then-answer, text reply only**. No streaming WebSocket loop, no clause
tokenizer, no TTS — a simple request/response is the right shape. We keep `stt-tts`'s good habits:
a single `config.py` for all env, a thin engine module with a swappable model id, and UTF-8 I/O so
Arabic transcripts never crash logging.

### Honest performance caveat (drives the design)
Gemma 4 **E4B is ~10–11 GB** and runs in `transformers` on **CPU in bf16**. `audio_probe.py` notes
E2B generates "a few tok/s" on this CPU; **E4B will be slower** (expect a ~256-token answer to take
tens of seconds up to a couple of minutes, plus a one-time ~30–90 s model load). The UI and prompts
are designed around this: short-answer system prompt, modest `max_new_tokens`, clear "thinking…"
states, model loaded once at startup and kept warm. We expose **E2B as a fast fallback** via one env
var, so you can iterate on E2B and switch to E4B for quality with a single change.

> llama.cpp and Ollama do **not** wire up Gemma 4's audio encoder yet (only text + image), so native
> audio must go through HF `transformers`. That is exactly what `audio_probe.py` already does.

---

## Architecture

```
mic (record N sec)  ──►  16 kHz mono WAV  ──►  Gemma 4 E4B (transformers, CPU)  ──►  text answer
                                                     ▲
PDF (later) ──► text extract / page images ──────────┘   (added to the same chat message)
```

One multimodal engine, one message builder. Audio, and later PDF text/images, are just different
content blocks in the same Gemma chat message (`{"type":"audio"|"image"|"text", ...}`).

### Directory layout (mirrors `stt-tts` conventions, trimmed to what's needed)
```
gemma4-E4b\
├── main.py                 # FastAPI: GET / (UI), POST /ask (audio [+pdf]) -> {answer, language?}
├── config.py               # single source of env parsing (mirror stt-tts/config.py pattern)
├── requirements.txt
├── core\
│   ├── __init__.py
│   ├── engine.py           # GemmaMultimodal: load model once, build messages, generate text
│   └── media.py            # audio load (librosa 16k mono) + PDF -> text/images helpers
├── static\
│   └── index.html          # record button -> POST audio -> show answer (PDF upload added in phase 2)
├── cli.py                  # terminal path: record N sec (sounddevice) -> ask -> print
├── .env.example            # documents every var (committed)
├── .env.local              # active config (gitignored)
├── .gitignore              # .venv, .env.local, model cache, *.wav
├── README.md               # run guide (mirror stt-tts README)
├── CLAUDE.md               # project brief for a fresh chat (already written)
└── Gemma4_audi.md          # this plan
```

### Why not the full factory pattern?
`stt-tts` needs factories because each stage (STT/LLM/TTS) has genuinely different providers. Here
there is **one engine**. To keep the "swap via one env var" convention without ceremony, `engine.py`
selects the model id from `GEMMA_MODEL_ID` (default `google/gemma-4-E4B-it`, fallback
`google/gemma-4-E2B-it`). If a second backend (e.g. Ollama text) is ever needed, promote `engine.py`
to a `base.py` + `factory.py` trio then — not now.

---

## Components to build

### `core/engine.py` — `GemmaMultimodal`  (built directly from `stt-tts/audio_probe.py`)
- Load **once** at startup: `AutoProcessor.from_pretrained(MODEL_ID, padding_side="left")` and
  `Gemma4ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cpu",
  low_cpu_mem_usage=True, attn_implementation="sdpa")` — identical to the probe.
- `ask(audio=None, images=None, pdf_text=None, prompt=..., max_new_tokens=...)`:
  build one chat message whose `content` is a list of blocks —
  `{"type":"audio","audio": wav_array}` (the proven form), optional `{"type":"image","image": img}`
  for PDF pages, `{"type":"text","text": ...}` — then
  `processor.apply_chat_template(..., add_generation_prompt=True, return_tensors="pt",
  sampling_rate=16000)`, `model.generate(..., do_sample=False)`, decode the new tokens only.
- Run `model.generate` off the event loop with `asyncio.to_thread` (same trick `stt-tts` uses).
- A **short-answer, reply-in-same-language** system prompt (Gemma auto-detects the spoken language;
  we just nudge it to answer concisely in that language).

### `core/media.py`
- `load_audio_16k(path_or_bytes)` — `librosa.load(..., sr=16000, mono=True)` (verbatim from the probe).
- Phase 2 PDF helpers: `pdf_to_text(path)` via **PyMuPDF** (`fitz`, `page.get_text()`) — cheap on CPU,
  the default; `pdf_to_images(path, dpi)` via PyMuPDF pixmaps for **scanned/image PDFs**, fed as Gemma
  vision blocks.

### `main.py` — FastAPI
- `GET /` serves `static/index.html`; `GET /health` returns model id + ready state.
- `POST /ask` (multipart: `audio` file, optional `pdf` file, optional `prompt`) → runs the engine,
  returns `{"answer": ..., "language": ...}`. Uses `python-multipart`.
- Model built once in FastAPI `lifespan`, stored on `app.state` (same as `stt-tts/main.py`).
- Run with `PYTHONUTF8=1`, single uvicorn worker.

### `static/index.html`  (simplified from `stt-tts/static/index.html`)
- One **Record** button using `MediaRecorder` — **no VAD/streaming**. On stop, POST the blob to
  `/ask`, show a "thinking…" state, render the returned text answer.
- Phase 2: add a PDF file picker. Single-file, no build step, dark theme.

### `cli.py`  (reuse `stt-tts/record.py` almost verbatim)
- Record N seconds via `sounddevice` → 16 kHz mono WAV → call the engine → print the answer.

---

## Build phases

**Phase 1 — Voice note → text answer (the core ask)**
1. Scaffold folder, `.venv` (Python 3.10, matching `stt-tts`), `requirements.txt`.
2. `config.py`, `core/media.py::load_audio_16k`, `core/engine.py::GemmaMultimodal` (from the probe).
3. `cli.py` smoke test on E2B first (fast), then E4B.
4. `main.py` + `static/index.html` record-then-answer UI.
5. Validate EN/FR/AR/ES voice notes; confirm replies come back in the matching language.

**Phase 2 — PDF question answering (offline, CPU)**
6. `core/media.py` PDF helpers (PyMuPDF text extraction default; page-image vision fallback).
7. `POST /ask` accepts a PDF; UI gets a file picker. Prompt = spoken question + PDF text.
8. Guard context length (Gemma 4 = 128K, but CPU is slow on long inputs) — chunk/trim long PDFs.

---

## Dependencies (`requirements.txt`)
Core: `torch` (CPU build), `transformers>=5.12`, `accelerate`, `soundfile`, `librosa`,
`huggingface_hub`, `fastapi`, `uvicorn`, `python-multipart`, `python-dotenv`, `numpy`.
CLI: `sounddevice`. Phase 2: `PyMuPDF`. (Pin versions once installed, like `stt-tts/requirements.txt`.)

## User actions required (one-time)
- **Gated model access:** accept the license at `https://huggingface.co/google/gemma-4-E4B-it`
  (and `-E2B-it` for the fast fallback), then `hf auth login` with a token. First run downloads
  ~10–11 GB to the HF cache (offline afterward).
- Confirm enough RAM for E4B in bf16 on CPU (comfortably ~12–16 GB free recommended).

---

## Verification
- **CLI:** `python cli.py 6 clip_ar.wav` (record 6 s of Arabic) → coherent Arabic answer; repeat for
  EN/FR/ES. Check the tok/s printout to set expectations.
- **Web:** `python main.py` → open `http://127.0.0.1:8000`, record a question, get a text answer;
  verify "thinking…" state and that the answer language matches the spoken language.
- **Phase 2:** upload a text PDF, ask (by voice) "summarize page 1" → correct summary; test a scanned
  PDF to confirm the vision fallback path.
- **Offline check:** disable network after the model is cached; the whole flow still works.

---

## Sources / open-source repos used
Voice-note (native audio) pipeline is based on the working `stt-tts/audio_probe.py` +
`stt-tts/record.py`. External references:

- **Gemma 4 E4B on Ollama (specs, multimodal note):** https://ollama.com/library/gemma4:e4b
- **Gemma 4 how-to-run (Unsloth docs):** https://unsloth.ai/docs/models/gemma-4
- **Gemma audio understanding (official Google docs):** https://ai.google.dev/gemma/docs/capabilities/audio
- **Gemma 3n on-device multimodal (background):** https://unsloth.ai/docs/models/gemma-3-how-to-run-and-fine-tune/gemma-3n-how-to-run-and-fine-tune
- **Running Gemma 4 locally — Ollama/llama.cpp/MLX (overview):** https://pyimagesearch.com/2026/07/20/running-gemma-4-locally-ollama-llama-cpp-mlx-and-more/
- **Gemma 4 E4B GGUF weights (reference / future llama.cpp):** https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF
- **llama.cpp Gemma 4 audio status (why transformers, not llama.cpp, for audio):**
  https://github.com/ggml-org/llama.cpp/discussions/21334 and https://github.com/ggml-org/llama.cpp/issues/21325
- **faster-whisper (the STT alternative NOT used here, for reference):** https://github.com/SYSTRAN/faster-whisper
- **PyMuPDF (Phase 2 PDF text/image extraction):** https://github.com/pymupdf/PyMuPDF
- **Gemma with llama.cpp (official):** https://ai.google.dev/gemma/docs/integrations/llamacpp

> The model IDs `google/gemma-4-E4B-it` / `-E2B-it` are gated Hugging Face repos; the probe already
> run uses the E2B one, so the E4B repo path is the direct analogue.
