# gemma4-E4b — offline voice-note chat

Record a voice note, get a text answer back. **Fully offline, on CPU**, using
**Gemma 4's native audio understanding** — no Whisper, no cloud, no API key.
One model hears the question *and* writes the answer, in ~140 languages
(EN / FR / AR / ES all work). It also reads attached PDFs and images, and you can
skip the microphone entirely and just type.

```
mic (record) ──► 16 kHz mono ─────┐
image upload ──► upright RGB ─────┤──► Gemma 4 (transformers, CPU) ──► text answer
PDF ──► text or page images ──────┤
typed question ───────────────────┘
```

> **Building something like this yourself?** `mechanism.md` explains how it works, where every
> file's code came from (with links), why each decision was made, and the traps that cost real
> time. `Gemma4_audi.md` is the original plan.

## What you need first

| | |
| --- | --- |
| **Python** | 3.10 (matches the pinned wheels in `requirements.txt`) |
| **Disk** | **~10 GB per model** in the HF cache — the cached E2B measures 9.7 GB; E4B is another ~10–11 GB on top |
| **RAM** | the weights sit in RAM in bf16, so **16 GB is a comfortable floor**; `DTYPE=float32` doubles that and is not recommended |
| **Accounts** | a Hugging Face account, because the weights are gated (see below) |
| **GPU** | none. This is CPU-only by design — `DEVICE=cpu`, and speed is the tradeoff you accept |
| **Network** | only for the first download. After that `OFFLINE=true` runs with the cable out |

## Setup

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env.local     # then edit if you want
```

**One-time, required:** the weights are gated on Hugging Face.

1. Accept the license at <https://huggingface.co/google/gemma-4-E4B-it>
   (and <https://huggingface.co/google/gemma-4-E2B-it> for the fast fallback).
2. `.venv\Scripts\hf auth login` and paste a token.

The first run downloads ~10–11 GB into the HF cache; after that you can pull the
network cable and everything still works — set `OFFLINE=true` to make that
explicit (the HF cache is then the only source, and a miss fails loudly).

> **Pin the revision.** Google re-uploads these repos, and when `main` moves,
> transformers re-downloads the full ~10 GB even though the old weights are
> still on disk. `GEMMA_REVISION` pins a commit; `.env.local` already pins the
> E2B revision that is cached locally. To find the one you have:
> `ls ~/.cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots`

## Run

**Terminal** — record 6 s and answer:

```powershell
$env:PYTHONUTF8=1
.venv\Scripts\python cli.py
.venv\Scripts\python cli.py 10                        # record 10 s
.venv\Scripts\python cli.py --file clip_ar.wav        # use an existing clip
.venv\Scripts\python cli.py --file q.wav --pdf report.pdf
.venv\Scripts\python cli.py --no-audio --prompt "Say hello in French"
```

**Web UI** — one Record button:

```powershell
$env:PYTHONUTF8=1
.venv\Scripts\python main.py      # then open http://127.0.0.1:8000
```

Press **Record**, ask out loud, press **Stop & ask**. The **Attach** row offers
two explicit slots — 📄 a document (PDF) and 🖼️ an image (PNG/JPG) — and either can
be combined with a recording, a typed instruction, or both. With something
attached or typed, **Ask without recording** sends it with no microphone at all —
that is also how you chat by text. Each recording appears as a replayable voice
note above the answer, and **New chat** wipes the conversation memory.

| Endpoint | What it does |
| --- | --- |
| `GET /` | the recording page |
| `GET /health` | model id, whether the weights are loaded, load time, turns held |
| `POST /reset` | forget the conversation so far |
| `POST /ask` | multipart `audio`, `image`, `pdf`, `prompt`, `max_new_tokens` — **any one of them is enough** → `{answer, language, tokens, seconds, tokens_per_second, truncated, turns}` (plus `pdf` describing what was extracted) |

`truncated: true` means generation stopped at the token ceiling mid-sentence
rather than finishing — raise `MAX_NEW_TOKENS_TEXT` if you see it often.

## Conversation memory

Follow-ups work: ask something, then "can you explain more" and the model has the
previous exchange. The last `MAX_HISTORY_TURNS` (4) exchanges are replayed as
context, **text only** — past audio and images are dropped once answered, because
re-sending them would re-encode them on every subsequent turn and a voice note is
~25 tokens per second of speech. A turn whose question was spoken is recorded as
`(sent a voice note)` plus the answer that was given; the words themselves are
never transcribed, so they cannot be kept.

There is no KV cache across HTTP requests, so **each follow-up re-encodes the
whole history** — the cap is a CPU dial, not a preference. **New chat** in the UI
(or `POST /reset`) clears it; `MAX_HISTORY_TURNS=0` restores the old stateless
behaviour.

## Speed — read this before judging the model

This is a ~8B multimodal model running in bf16 on a CPU:

- **Answer length is set per input**, because length *is* wall-clock time. A typed
  question gets a developed one-or-two-paragraph answer (`MAX_NEW_TOKENS_TEXT`,
  384) since text runs at ~1.5–2.3 tok/s. Voice notes and images stay short
  (`MAX_NEW_TOKENS`, 256) — the same 300-token answer costs ~2 minutes typed and
  10+ minutes once the vision encoder is in play. Pass `max_new_tokens` on a
  request to override either.
- **Model load:** ~30–90 s, once, at startup (kept warm afterwards).
- **Answers:** a few tokens/second, so a 256-token reply is tens of seconds to a
  couple of minutes. `MAX_NEW_TOKENS` is the main dial.
- **E2B vs E4B:** `.env.local` ships with `google/gemma-4-E2B-it` because it is
  roughly twice as quick — switch `GEMMA_MODEL_ID` to `google/gemma-4-E4B-it`
  when you want the better answers.
- Audio costs ~25 tokens per second of speech and clips are trimmed at
  `MAX_AUDIO_SECONDS` (30 s), which is also where Gemma's audio quality drops off.

## Configuration

Every knob is an environment variable, parsed in exactly one place (`config.py`)
and documented in `.env.example`. `.env.local` holds your active settings and is
gitignored.

## Layout

```
main.py            FastAPI app: GET / , GET /health , POST /ask , POST /reset
cli.py             record N seconds -> answer, printed in the terminal
config.py          all env parsing lives here; also the system-prompt clauses
core/engine.py     GemmaMultimodal: load once, build the chat message, generate
core/media.py      audio -> 16 kHz mono; image -> upright RGB; PDF -> text or page images
static/index.html  the whole UI: record, attach, chat, playback (no build step)
requirements.txt   pinned, CPU-only wheels
.env.example       every environment variable, documented
.env.local         your active settings (gitignored)

mechanism.md       how it works, where each file's code came from, and why
Gemma4_audi.md     the original plan
CLAUDE.md          decisions that should not be re-litigated
```

## Troubleshooting

Every one of these was hit for real while building this.

**"Failed to fetch" in the browser, and the server log shows no request at all.**
You opened `static/index.html` as a file (`file:///…/static/index.html`), probably
via an editor's "open in browser" or Live Preview. On a `file://` origin the
page's relative `fetch("/health")` resolves to `file:///health` and dies
instantly. The page renders perfectly and can talk to nothing. **Open
<http://127.0.0.1:8000> instead** — uvicorn has to serve the page. Diagnostic: if
the browser reached the server, uvicorn logs an access line for it. No line means
it never arrived.

**`[Errno 10048] only one usage of each socket address…`** — a previous server is
still holding port 8000. Stop it, or start this one elsewhere with `PORT=8001`.

**Nothing you changed took effect.** Editing `static/index.html` needs only a
browser refresh (it is read from disk per request), but **any change to a `.py`
file needs the server restarted** — the model and all the code are loaded once at
startup. Quick check that a restart took: `GET /health` reflects the current code.

**The first ~10 seconds after launch refuse connections.** With
`PRELOAD_MODEL=true` the port is not bound until the weights are in RAM. Wait for
`Uvicorn running on …` before loading the page.

**It re-downloads ~10 GB you already have.** `GEMMA_REVISION` is empty and
upstream moved `main`. Pin the commit you have — see the note under Setup.

**It replies "please provide the voice note" to a typed question.** The system
prompt named a modality the request did not contain. Do not do that: on a model
this small, even "never ask for audio" primes it to ask. `config.py` composes the
system turn from the inputs actually present, and that is why.

**Arabic output crashes the console.** Run with `PYTHONUTF8=1`.

## Notes / gotchas

- **Audio needs HF `transformers`.** llama.cpp and Ollama do not wire up Gemma 4's
  audio encoder yet (text + image only), which is why this runs on transformers.
- **Run with `PYTHONUTF8=1`** so Arabic answers never crash the Windows console.
- `torchvision` is not optional: `Gemma4Processor` imports
  `torchvision.transforms.v2`, so the processor will not even load without it.
- The browser resamples its own recording to 16 kHz mono WAV before uploading;
  if that fails the server falls back to decoding WebM/Opus with PyAV.
- Scanned PDFs (no extractable text) fall back to rendering pages as images for
  Gemma's vision input — capped at `PDF_MAX_IMAGE_PAGES` because it is slow.
- Uploaded images are rotated by their EXIF tag (phone photos are otherwise
  sideways) and capped at `IMAGE_MAX_DIM` on the long edge. **The vision path is
  the slowest input** — expect noticeably longer than an audio-only answer.

## Reference

Everything this project was built from. `mechanism.md` says which file each one
actually influenced.

**The model**

- Gemma 4 E4B (gated) — <https://huggingface.co/google/gemma-4-E4B-it>
- Gemma 4 E2B, the fast fallback (gated) — <https://huggingface.co/google/gemma-4-E2B-it>
- **Gemma audio capabilities — the 16 kHz / ~25 tokens-per-second / ~30 s facts**
  the whole audio path is built on — <https://ai.google.dev/gemma/docs/capabilities/audio>
- Gemma 4 E4B specs (size, context, params) — <https://ollama.com/library/gemma4:e4b>
- Unsloth's Gemma 4 notes — <https://unsloth.ai/docs/models/gemma-4>
- Unsloth's Gemma 3n run/fine-tune guide, the closest predecessor —
  <https://unsloth.ai/docs/models/gemma-3-how-to-run-and-fine-tune/gemma-3n-how-to-run-and-fine-tune>

**Why `transformers` and not llama.cpp** — the single most important decision here

- llama.cpp Gemma 4 audio status (text + image only, no audio encoder) —
  <https://github.com/ggml-org/llama.cpp/discussions/21334> and
  <https://github.com/ggml-org/llama.cpp/issues/21325>
- Gemma with llama.cpp, official — <https://ai.google.dev/gemma/docs/integrations/llamacpp>
- Running Gemma 4 locally, Ollama / llama.cpp / MLX overview —
  <https://pyimagesearch.com/2026/07/20/running-gemma-4-locally-ollama-llama-cpp-mlx-and-more/>
- GGUF weights, useful the day llama.cpp lands audio —
  <https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF>
- faster-whisper — the conventional STT→LLM pipeline this project deliberately
  does *not* use — <https://github.com/SYSTRAN/faster-whisper>

**Runtime dependencies**

- transformers — <https://github.com/huggingface/transformers>
- PyTorch — <https://github.com/pytorch/pytorch> · CPU wheels: <https://download.pytorch.org/whl/cpu>
- torchvision (mandatory — `Gemma4Processor` imports it) — <https://github.com/pytorch/vision>
- librosa — <https://github.com/librosa/librosa>
- soundfile — <https://github.com/bastibe/python-soundfile>
- PyAV (decodes the browser's WebM/Opus, offline) — <https://github.com/PyAV-Org/PyAV>
- sounddevice (CLI recording) — <https://github.com/spatialaudio/python-sounddevice>
- PyMuPDF (PDF text and page rendering) — <https://github.com/pymupdf/PyMuPDF>
- FastAPI — <https://github.com/fastapi/fastapi> · uvicorn — <https://github.com/encode/uvicorn>
