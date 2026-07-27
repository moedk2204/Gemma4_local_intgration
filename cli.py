"""Terminal path: record a voice note, print Gemma's answer. No server needed.

    .venv\\Scripts\\python cli.py                       # record 6 s, then answer
    .venv\\Scripts\\python cli.py 10                    # record 10 s
    .venv\\Scripts\\python cli.py --file clip_ar.wav    # use an existing clip
    .venv\\Scripts\\python cli.py --file q.wav --pdf report.pdf

Run with ``PYTHONUTF8=1`` so Arabic answers never crash the Windows console.
"""
from __future__ import annotations

import argparse
import sys
import time

from config import config
from core.engine import GemmaMultimodal
from core.media import audio_duration, extract_pdf, load_audio_16k, save_wav

# Arabic/French output on a legacy Windows codepage would raise otherwise.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def record(seconds: float, outfile: str | None):
    """Capture the mic straight into the 16 kHz mono float array Gemma wants."""
    import sounddevice as sd

    sr = config.SAMPLE_RATE
    print(f"[rec] recording {seconds:.0f}s @ {sr} Hz mono ...")
    for i in (3, 2, 1):
        print(f"[rec] starting in {i} ...")
        time.sleep(1)
    print("[rec] SPEAK NOW")

    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio = audio.reshape(-1)
    print("[rec] done")

    if outfile:
        save_wav(outfile, audio)
        print(f"[rec] saved -> {outfile}")
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice note -> text answer, offline on CPU.")
    parser.add_argument(
        "seconds",
        nargs="?",
        type=float,
        default=config.RECORD_SECONDS,
        help=f"how long to record (default {config.RECORD_SECONDS:.0f}s)",
    )
    parser.add_argument("--file", help="answer this audio file instead of recording")
    parser.add_argument("--save", help="save the recording to this WAV path")
    parser.add_argument("--pdf", help="attach a PDF to the question")
    parser.add_argument("--prompt", help="text instruction to send with the audio")
    parser.add_argument(
        "--no-audio", action="store_true", help="skip the mic and ask with --prompt/--pdf only"
    )
    parser.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--model", default=config.GEMMA_MODEL_ID, help="override GEMMA_MODEL_ID")
    parser.add_argument("--revision", default=config.GEMMA_REVISION, help="override GEMMA_REVISION")
    args = parser.parse_args()

    audio = None
    if args.file:
        audio = load_audio_16k(args.file)
        print(f"[load] {args.file} -> {audio_duration(audio):.1f}s @16kHz")
    elif not args.no_audio:
        audio = record(args.seconds, args.save)

    pdf_text, images = None, None
    if args.pdf:
        content = extract_pdf(args.pdf)
        pdf_text, images = content.text or None, content.images or None
        print(f"[pdf ] {args.pdf} -> {content.describe()}")

    engine = GemmaMultimodal(model_id=args.model, revision=args.revision)
    print(f"[load] model : {engine.model_id} (CPU, slow the first time) ...")
    engine.load()
    print(f"[load] model ready in {engine.load_seconds:.0f}s")

    print("[gen ] generating (CPU ~ a few tok/s) ...")
    answer = engine.ask_sync(
        audio=audio,
        images=images,
        pdf_text=pdf_text,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
    )

    print("\n" + "=" * 60)
    print("ANSWER :", answer.text)
    print("=" * 60)
    print(
        f"[gen ] {answer.n_tokens} tokens in {answer.seconds:.0f}s "
        f"({answer.tokens_per_second:.2f} tok/s) | language={answer.language}"
    )


if __name__ == "__main__":
    main()
