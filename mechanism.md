# mechanism.md — how this project actually works, and where every piece came from

A build log for other AI engineers. It explains **the one idea that makes this project small**,
**where each file's code came from**, **why each decision was made**, and **the four traps that cost
real time**. If you want to rebuild it from scratch, section 8 is the order to do it in.

Read `Gemma4_audi.md` for the original plan and `README.md` for how to run it. This file is the
*why* and the *provenance*.

---

## 1. The idea in one line

**Record a voice note → get a text answer, fully offline on a CPU, using one model for everything.**

The whole project is ~700 lines of Python and one HTML file. It is small because of a single
architectural bet, which is worth stating before any code:

> Gemma 4 has a **native audio encoder**. It does not need a speech-to-text stage in front of it.
> You hand it a raw waveform and a question, and it answers — in the language it heard.

That bet deletes an entire pipeline. Compare the conventional design to this one:

```
Conventional:   mic → Whisper (STT) → LLM → answer
                       ↑ per-language model choice, ~1 GB extra, its own failure modes

This project:   mic → Gemma 4 → answer
```

Gemma 4 is trained on ~140 languages, so EN / FR / AR / ES all work **in both directions with one
model**. No language detection stage, no per-language model routing, no separate transcription
artefact to keep in sync with the answer. The sibling `stt-tts` project needed Whisper `small` plus
a cloud service for Arabic; this needs neither.

---

## 2. The constraint that shaped everything: it runs at ~1 token/second

This is a ~8B-parameter multimodal model running in bfloat16 **on a CPU**. Measured on this machine:

| What | Measured |
|---|---|
| Model load (warm OS cache, E2B) | **~6 s** |
| Answer with 6 s of audio | 45 tokens in 42–60 s → **0.7–1.1 tok/s** |
| Answer from a PDF + text prompt | 28 tokens in 27.5 s → **1.0 tok/s** |
| Answer from a short text prompt only | 32 tokens in 18 s → **1.7 tok/s** |
| E2B weights on disk | 9.6 GB (E4B ≈ 10–11 GB) |

Two things follow from that table, and they explain most of the design:

**Audio is not free.** Gemma spends **~25 tokens per second of speech**, so a 6-second clip is ~150
input tokens before the question is even read. That is why the text-only run was ~60% faster than
the identical-length audio run. It is also why `MAX_AUDIO_SECONDS=30` exists — that cap is both
Gemma's quality limit and a hard stop on prompt cost.

**Every generated token is a second of the user staring at a screen.** So: a short-answer system
prompt, a modest `MAX_NEW_TOKENS`, the model loaded **once** at startup and kept warm, and a UI that
shows a live "thinking… 34s" counter instead of pretending it will be instant.

This is the honest framing to give anyone rebuilding it: **the model is the bottleneck, and the
architecture's job is to never waste a token.**

---

## 3. Provenance — where every file's code came from

Two sources dominate. Being precise about which is which matters, because one is *adapted code* and
the other is *API usage from documentation*.

### 3a. Code adapted from the sibling `stt-tts` project (local, same machine)

The single most valuable input to this project was **an experiment that already worked**:
`../stt-tts/audio_probe.py`. Before writing a line here, that script had already proven that a raw
WAV goes into `Gemma4ForConditionalGeneration` on CPU and a sensible text reply comes out. Every
model-side decision in this project is inherited from it rather than rediscovered.

| This project | Adapted from | What was taken |
|---|---|---|
| `core/engine.py` | `../stt-tts/audio_probe.py` | The entire load + prompt + generate flow: the exact `from_pretrained` kwargs, the `{"type": "audio", "audio": <np.ndarray>}` message block, `apply_chat_template(...)`, `do_sample=False`, and decoding **only the new tokens** |
| `core/media.py::load_audio_16k` | `../stt-tts/audio_probe.py` | `librosa.load(path, sr=16000, mono=True)` — verbatim |
| `cli.py::record` | `../stt-tts/record.py` | The `sounddevice` capture loop: `sd.rec(int(seconds*SR), samplerate=SR, channels=1, dtype="float32")` + countdown |
| `static/index.html` | `../stt-tts/static/index.html` | `MediaRecorder` setup, the codec-picking helper, and the `AnalyserNode` RMS level meter. **Stripped out:** the VAD loop, the WebSocket, and the streaming audio playback scheduler |
| `config.py` | `../stt-tts/config.py` | The whole pattern: `ENV` selects `.env.<ENV>`, `_get`/`_get_bool` helpers, one `Config` class, a `summary()` for logs |
| `main.py` | `../stt-tts/main.py` | FastAPI `lifespan` builds the heavy object once and parks it on `app.state`; `GET /health` returns `config.summary()` |

**The lesson worth copying:** the fastest way to build this was to find the smallest thing that
already worked (a 94-line probe script) and grow it into a service, rather than starting from an
architecture diagram. The probe's `from_pretrained` kwargs were never re-derived or "improved" —
they were known-good, so they were treated as fixed.

### 3b. Library APIs used from their official documentation

No code was copied from these repos; their documented APIs were called directly.

| Where | Library | Repo / docs |
|---|---|---|
| `core/engine.py` | `transformers` — `AutoProcessor`, `Gemma4ForConditionalGeneration`, `apply_chat_template` | <https://github.com/huggingface/transformers> |
| `core/media.py` | `librosa` — decode + resample to 16 kHz mono | <https://github.com/librosa/librosa> |
| `core/media.py` | **PyAV** — `AudioResampler` fallback for WebM/Opus | <https://github.com/PyAV-Org/PyAV> |
| `core/media.py` | **PyMuPDF** — `page.get_text()`, `page.get_pixmap(dpi=…)` | <https://github.com/pymupdf/PyMuPDF> |
| `cli.py` | `sounddevice` — mic capture | <https://github.com/spatialaudio/python-sounddevice> |
| `cli.py`, `core/media.py` | `soundfile` — WAV write | <https://github.com/bastibe/python-soundfile> |
| `main.py` | FastAPI `UploadFile` / `Form` multipart | <https://github.com/fastapi/fastapi> |
| `main.py` | `uvicorn` | <https://github.com/encode/uvicorn> |
| everywhere | PyTorch CPU wheels | <https://github.com/pytorch/pytorch> · <https://github.com/pytorch/vision> |

### 3c. Research that decided the architecture (read, not copied)

These are the sources that made the "no Whisper, use `transformers` not Ollama" call. They are the
links to read **first** if you are rebuilding this, because they are what rule the alternatives out:

- **Gemma audio understanding — the official spec.** 16 kHz mono, ~25 tokens/sec, ~30 s clips.
  Every audio constant in `config.py` traces to this page.
  <https://ai.google.dev/gemma/docs/capabilities/audio>
- **llama.cpp has not wired up Gemma 4's audio encoder** (text + image only). This is *the* reason
  the project runs on HF `transformers` instead of the faster llama.cpp/Ollama path.
  <https://github.com/ggml-org/llama.cpp/discussions/21334> ·
  <https://github.com/ggml-org/llama.cpp/issues/21325>
- **Gemma 4 E4B specs** (~8B params / 4.5B effective, 128K context, size on disk) —
  <https://ollama.com/library/gemma4:e4b>
- **Unsloth's Gemma 4 how-to-run** (dtype and memory guidance) — <https://unsloth.ai/docs/models/gemma-4>
- **The gated model repos** (accept the license, then `hf auth login`) —
  <https://huggingface.co/google/gemma-4-E4B-it> · <https://huggingface.co/google/gemma-4-E2B-it>
- **Running Gemma 4 locally — Ollama / llama.cpp / MLX overview** —
  <https://pyimagesearch.com/2026/07/20/running-gemma-4-locally-ollama-llama-cpp-mlx-and-more/>
- **GGUF weights** — useful the day llama.cpp lands audio support —
  <https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF>
- **faster-whisper — the road NOT taken.** Listed deliberately: this is what you would use if you
  built the conventional STT→LLM pipeline instead. <https://github.com/SYSTRAN/faster-whisper>

> These links were compiled during the planning phase and are carried over from `Gemma4_audi.md`;
> they were not re-fetched while writing this document.

---

## 4. How the dots connect — the actual data flow

Everything, in every mode, converges on **one chat message with a list of content blocks**. That is
the trick that keeps the codebase small: audio, an uploaded image, PDF text and rendered page images
are not four pipelines, they are four kinds of block in the same list.

```
mic / upload ──► 16 kHz mono float32 ─┐
image upload ──► upright RGB, capped ─┤──► [ {audio}, {image}…, {text} ] ──► Gemma 4 ──► answer
PDF ──► text  ────────────────────────┤          one chat message
    └─► page images (if scanned) ─────┘
```

### Step 1 — get audio into the one shape the encoder accepts

Gemma's audio encoder wants **mono float32 at 16 kHz**. There are two producers, and they are
handled differently on purpose:

- **`cli.py`** records with `sounddevice` *directly at 16 kHz mono*, so there is nothing to convert.
- **The browser** produces WebM/Opus at 48 kHz via `MediaRecorder`, which libsndfile cannot read.

The browser problem has two possible fixes, and this project uses **both**, in that order:

```js
// static/index.html — convert in the browser, so the server never has to transcode
const decoded = await ctx.decodeAudioData(raw);
const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
// …render, then hand-write a 44-byte RIFF/WAV header around the samples
```

and if that throws, the raw blob is uploaded and the server falls back to PyAV:

```python
# core/media.py
resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
```

Why both? Browser-side conversion means the common path uploads ~6× less data and the server needs
no codec work at all. But `decodeAudioData` support varies, so PyAV is the safety net — and PyAV
**bundles its own ffmpeg**, so this stays fully offline with no binary on `PATH`. Verified: a real
Opus clip decodes back to exactly 6.0 s @ 16 kHz.

### Step 2 — build the message

```python
# core/engine.py
content = []
if audio is not None:
    content.append({"type": "audio", "audio": audio})     # ← the whole "no Whisper" idea
for image in images or []:
    content.append({"type": "image", "image": image})     # ← scanned PDF pages
if pdf_text:
    content.append({"type": "text", "text": f"Here is the attached document…\n\n{pdf_text}"})
content.append({"type": "text", "text": prompt})

messages = [
    {"role": "system", "content": [{"type": "text", "text": config.SYSTEM_PROMPT}]},
    {"role": "user", "content": content},
]
```

The system prompt is the *entire* multilingual mechanism. There is no language-detection code in the
request path — this text is the whole feature:

> *"Detect the language the speaker used and always reply in that same language. Answer the question
> directly and concisely — usually one to three sentences."*

Order matters: audio and document blocks come **before** the instruction, so the model reads the
material and then the question.

### Step 3 — encode and generate

```python
inputs = self.processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
    processor_kwargs={"sampling_rate": config.SAMPLE_RATE},
).to(self.model.device)

input_len = inputs["input_ids"].shape[-1]
with torch.inference_mode():
    out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

text = self.processor.decode(out[0][input_len:], skip_special_tokens=True).strip()
#                                      ^^^^^^^^^^ slice off the prompt — decode only new tokens
```

Three details that are easy to get wrong:

- **`do_sample=False`** — greedy. Deterministic, and no sampling overhead on a CPU that has none to spare.
- **`out[0][input_len:]`** — decode *only* what was generated. Skip this and you print the prompt back.
- **`torch.inference_mode()`** — no autograd graph.

### Step 4 — keep the server responsive

The model is loaded once in FastAPI's `lifespan` and parked on `app.state`, so the 6-second load
never happens on a request. Generation is blocking C++/BLAS work, so it is pushed off the event loop:

```python
# core/engine.py
async def ask(self, **kwargs):
    return await asyncio.to_thread(self.ask_sync, **kwargs)
```

And because two concurrent generations on a CPU only fight over the same cores, `ask_sync` holds a
`threading.Lock` — requests queue instead of thrashing.

---

## 5. The decision log

Each of these was a real fork in the road. The reasoning matters more than the outcome.

**Record-then-answer, not streaming.** No WebSocket, no VAD, no partial results. At ~1 tok/s,
streaming buys nothing — there is no fast first token to stream. A plain `POST /ask` request/response
deleted the WebSocket handler, the VAD loop, the clause tokenizer and the audio playback scheduler
that the sibling project needs. **When the backend is slow, streaming is complexity with no payoff.**

**Text reply only, no TTS.** The output is read, not heard. Adding TTS would have meant per-language
voice routing — exactly the complexity that using Gemma's native audio was meant to avoid.

**One engine class, no factory pattern.** The sibling project uses factories because STT, LLM and TTS
each have genuinely different providers. Here there is *one* model. The "swap via one env var"
convention is kept (`GEMMA_MODEL_ID`) without the ceremony. Promote to `base.py` + `factory.py` the
day a second backend actually exists — not before.

**E2B for development, E4B for quality.** One env var. E2B is roughly twice as fast, which turns a
5-minute test cycle into a 2-minute one. `.env.local` ships pointing at E2B.

**PDF: text extraction first, images as fallback.** PyMuPDF's `get_text()` is nearly free; feeding
page images through a vision encoder on a CPU is very much not. So text is the default and images
are the fallback for scanned PDFs only, capped at `PDF_MAX_IMAGE_PAGES=2`. The policy lives in one
function, `extract_pdf()`, which decides based on how many pages yielded real text.

**All env parsing in `config.py`.** Nothing else in the codebase reads `os.environ`. This is the
sibling project's convention and it is worth keeping: every knob is discoverable in one file and
documented in `.env.example`.

---

## 6. The four traps (this is the section that saves you time)

Everything below was discovered by hitting it. None of it is in the plan document.

### Trap 1 — `torchvision` is a hard requirement, and the error doesn't say so

```
ModuleNotFoundError: Could not import module 'Gemma4Processor'.
  ...transformers/models/gemma4/image_processing_gemma4.py, line 17
     from torchvision.transforms.v2 import functional as tvF
```

`Gemma4Processor` imports `torchvision`, so the **processor** fails to load even if you only ever
send audio and never touch an image. It is not listed as a transformers dependency. Install it from
the CPU index so you don't drag in CUDA:

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu torchvision
```

### Trap 2 — pin the model revision, or re-download 10 GB for nothing

Google **re-uploads** these repos. When `main` moves, `from_pretrained` fetches the new commit's
weights even though a perfectly good 9.6 GB copy is already in your cache. This cost 19 minutes of
downloading at ~1.2 MB/s before it was spotted — the tell was a Python process sitting at ~0% CPU
and 0.76 GB RAM while `blobs/` filled with a `.incomplete` file.

The fix is `GEMMA_REVISION`, passed to **both** `from_pretrained` calls:

```python
source = {"pretrained_model_name_or_path": self.model_id}
if self.revision:
    source["revision"] = self.revision
```

Find the revision you already have on disk:

```
ls ~/.cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots
```

Two directories means two revisions; the one holding `model.safetensors` is the one you want.
Leave `GEMMA_REVISION` empty for a genuine first download, then pin whatever landed.

### Trap 3 — `sampling_rate` moved into `processor_kwargs`

The probe passed `sampling_rate=16000` straight to `apply_chat_template`. On transformers 5.14 that
logs:

> `Kwargs passed to processor.__call__ have to be in processor_kwargs dict, not in **kwargs`

It still worked, but a silently-ignored sample rate is a nasty class of bug. The current signature
wants `processor_kwargs={"sampling_rate": 16000}`. **Check the signature rather than trusting a
working example** — `inspect.signature(ProcessorMixin.apply_chat_template)` settles it in seconds.

### Trap 4 — probe the chat template once, don't guess

Not every chat template accepts a `system` role. Rather than wrapping every request in a try/except,
the engine renders one throwaway prompt at load time and caches the answer:

```python
def _probe_system_role(self) -> bool:
    probe = [{"role": "system", ...}, {"role": "user", ...}]
    try:
        self.processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
        return True
    except Exception:
        return False   # fold the system prompt into the user message instead
```

Gemma 4 does support it — verified output: `'<bos><|turn>system\nSYSPROMPT <turn|>\n<|turn>user\n…'`
— but the fallback costs five lines and removes the assumption. **Exception handling belongs at
startup, not in the hot path.**

---

## 7. How it was verified

Claims about a model you cannot see are worthless, so each path was exercised against the real
weights. Reproduce with `test_clip.wav` (a 6 s English clip asking how to create a folder in Linux)
and `test_doc.pdf` (a two-page synthetic report):

| Path | Command | Result |
|---|---|---|
| CLI + audio | `python cli.py --file test_clip.wav` | *"To create a new folder in Linux, you use the `mkdir` command…"* — 45 tok / 60 s |
| HTTP + audio | `curl -F "audio=@test_clip.wav" …/ask` | same answer, 1.07 tok/s |
| HTTP + PDF | `curl -F "pdf=@test_doc.pdf" -F "prompt=What was the revenue…" …/ask` | *"4.2 million euros… headcount grew from 84 to 97"* — both facts correct |
| HTTP + image | `curl -F "image=@circle.png" -F "prompt=What shape and what colour…"` | *"The image contains a red circle on a white background."* — 12 tok / 60 s |
| HTTP + image, no prompt | same call without `prompt` | `DEFAULT_ATTACHMENT_PROMPT` kicks in; describes the circle — 18 tok / 51 s |
| HTTP + audio + image | both files in one request | answered the spoken `mkdir` question *and* read the image — 40 tok / 72 s |
| HTTP + image + PDF | both files in one request | *"a red circle… revenue for Q3 was 4.2 million euros"* — both correct |
| Text only, no audio | `curl -F "prompt=capital of Morocco?"` | *"The capital of Morocco is Rabat."* — 8 tok / 7.5 s, the fastest path |
| Follow-up ("explain more") | 3 text turns in a row | turn 2 continued the topic, turn 3 named it — *"Database interaction."* |
| Long typed answer | `curl -F "prompt=…database in an e-commerce site?"` | two full paragraphs, 384 tok / 155 s (2.48 tok/s) — and hit the ceiling |
| Spoken answer stays short | same server, `test_clip.wav` | 3 sentences, 66 tok / 74 s — the audio clause still applies |
| Modality clauses | `_system_prompt()` over 4 input combinations | "voice note" appears only when audio is present; caps 384 text / 256 audio+image |
| Truncation flag | `max_new_tokens=5`, then a finished answer | `truncated: true`, then `false` |
| `POST /reset` | reset, then re-ask the same question | *"We have not been discussing a specific topic yet."* |
| History cap | 7 exchanges with `MAX_HISTORY_TURNS=4` | oldest trimmed, last 4 exchanges kept |
| Bad request | `curl -X POST …/ask` | 400, readable message |
| Bad image | empty file, then non-image bytes | 400 *"the uploaded image is empty"* / *"could not read the image"* |
| Image loader | path / bytes / EXIF-rotated / oversized | 2400×1600 → 1024×683, orientation 6 → upright, garbage → `UnidentifiedImageError` |
| WebM fallback | transcode WAV→Opus with PyAV, decode it back | 6.0 s @ 16 kHz recovered |
| Scanned PDF | `pdf_to_images()` | 992×1404 page images (renderer only — see below) |
| Offline | `OFFLINE=true python cli.py …` | zero network calls |
| Multilingual | French prompt in | French answer out, tagged `fr` |

**The vision path is real but slow.** Uploaded images now go through the encoder for real, not just
the renderer: the four image rows above are actual generates against E2B. Two things to expect. It
reads simple graphics correctly — asked to describe a red circle on white *and* answer a spoken
question in the same request, it did both, and volunteered that the circle "displays the flag of
Japan", which is a fair reading rather than a hallucination. But it is **the slowest input**: ~50–70 s
for 12–40 tokens, i.e. 0.2–0.55 tok/s versus ~1.07 for audio alone. `IMAGE_MAX_DIM` (1024) is the
dial; raising it buys detail and costs seconds.

**Not verified, and you should assume nothing:** E4B itself has never been run here (only E2B is
cached), and no *non-English audio clip* was ever tested — the French check was a text prompt. The
first thing to do on a fresh machine is record six seconds of Arabic. The **scanned-PDF** fallback is
still renderer-only: `pdf_to_images()` produces correct pixmaps, but no scanned document has been
generated against end to end — though the uploaded-image rows now cover the same encoder path.

---

## 8. Rebuild order

Do it in this order; each step is testable before the next one exists.

1. **Get access.** Accept the license on the gated HF repos, `hf auth login`. Budget ~10 GB.
2. **Prove the model works before building anything around it.** Write the 90-line probe: load a
   WAV with librosa, one chat message, `generate`, print. If this doesn't work, nothing else matters.
   Start with **E2B**, not E4B.
3. **`config.py`** — every env var in one place, from the start. Retrofitting this is miserable.
4. **`core/media.py::load_audio_16k`** then **`core/engine.py`** — lift the probe into a class that
   loads once and can be called many times.
5. **`cli.py`** — the smoke test. No browser, no server, no CORS: just mic → answer. Get the
   tok/s number here and set your expectations before writing any UI.
6. **`main.py`** — FastAPI, model in `lifespan`, `asyncio.to_thread` around generate.
7. **`static/index.html`** — one Record button. Do the 16 kHz WAV conversion in the browser.
8. **Phase 2: PDF** — PyMuPDF text into the same message. Image fallback last; it is the slow path
   and the least likely to be needed.

**Timing note for planning:** the code took under an hour. Dependency installation, a 10 GB model
download, and ~1 minute per inference test dominated everything. Test on the small model and cache
aggressively.

---

## 9. Link index

**Decides the architecture**
- Gemma audio capabilities (16 kHz, 25 tok/s, 30 s) — <https://ai.google.dev/gemma/docs/capabilities/audio>
- llama.cpp Gemma 4 audio status — <https://github.com/ggml-org/llama.cpp/discussions/21334> · <https://github.com/ggml-org/llama.cpp/issues/21325>
- Gemma 4 E4B specs — <https://ollama.com/library/gemma4:e4b>
- Unsloth Gemma 4 guide — <https://unsloth.ai/docs/models/gemma-4>
- Running Gemma 4 locally (overview) — <https://pyimagesearch.com/2026/07/20/running-gemma-4-locally-ollama-llama-cpp-mlx-and-more/>
- Gemma + llama.cpp (official) — <https://ai.google.dev/gemma/docs/integrations/llamacpp>

**Weights**
- <https://huggingface.co/google/gemma-4-E4B-it> · <https://huggingface.co/google/gemma-4-E2B-it> (both gated)
- GGUF, for the future llama.cpp path — <https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF>

**Libraries**
- transformers — <https://github.com/huggingface/transformers>
- PyTorch — <https://github.com/pytorch/pytorch> · torchvision — <https://github.com/pytorch/vision>
- librosa — <https://github.com/librosa/librosa>
- PyAV — <https://github.com/PyAV-Org/PyAV>
- python-soundfile — <https://github.com/bastibe/python-soundfile>
- python-sounddevice — <https://github.com/spatialaudio/python-sounddevice>
- PyMuPDF — <https://github.com/pymupdf/PyMuPDF>
- FastAPI — <https://github.com/fastapi/fastapi> · uvicorn — <https://github.com/encode/uvicorn>

**The alternative this project rejected**
- faster-whisper — <https://github.com/SYSTRAN/faster-whisper>

**Local (this machine, not public)**
- `../stt-tts/audio_probe.py` — the experiment everything grew from
- `../stt-tts/record.py`, `../stt-tts/config.py`, `../stt-tts/main.py`, `../stt-tts/static/index.html`
