#!/usr/bin/env python3
"""Offline ASR refinement pass (faster-whisper large-v3).

Reads a 16 kHz mono WAV recorded during the session and prints the same JSONL
ASR shape used by the live helper. The server merges these words with the
final diarization snapshot, so the offline path reuses speaker attribution.

Run with the faster-whisper venv:
  ~/.local/share/meetily-fw-venv/bin/python tools/diar-web/offline_refine.py \
      --audio /path/session.wav --language vi
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions

HALLUCINATIONS = (
    "đăng ký kênh",
    "đăng kí kênh",
    "đăng ký cho kênh",
    "đăng kí cho kênh",
    "ủng hộ kênh",
    "bấm chuông",
    "nhấn chuông",
    "video hấp dẫn",
    "lalaschool",
    "thanks for watching",
    "thank you for watching",
    "subscribe",
    "phụ đề",
    "ghiền mì gõ",
    "đây là bản ghi cuộc họp",
    "bản ghi cuộc họp tiếng việt",
    "cảm ơn các bạn đã theo dõi",
    "cảm ơn các bạn đã xem",
    "hẹn gặp lại",
)


def is_bad_text(text: str) -> bool:
    cleaned = text.lower().strip()
    if not cleaned:
        return True
    if any(phrase in cleaned for phrase in HALLUCINATIONS):
        return True
    words = cleaned.split()
    if len(words) >= 3 and len(set(words)) == 1:
        return True
    if len(words) >= 5 and len(set(words)) / len(words) < 0.25:
        return True
    return False


def emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def transcribe_file(
    model,
    audio_path: str,
    language: str = "vi",
    prompt: str = "",
    hotwords: str = "",
) -> list[dict]:
    """Transcribe one file (or numpy array) and return the ASR entries."""
    segments, _ = model.transcribe(
        audio_path,
        language=None if language in ("", "auto") else language,
        vad_filter=True,
        vad_parameters=VadOptions(
            threshold=0.55,
            min_speech_duration_ms=300,
            min_silence_duration_ms=700,
            speech_pad_ms=350,
            max_speech_duration_s=30,
        ),
        beam_size=5,
        initial_prompt=prompt or None,
        hotwords=hotwords or None,
        condition_on_previous_text=False,
        word_timestamps=True,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        temperature=[0.0, 0.2, 0.4],
    )

    entries: list[dict] = []
    next_id = 0
    for segment in segments:
        text = segment.text.strip()
        if not text or is_bad_text(text):
            continue
        next_id += 1
        words = []
        for word in getattr(segment, "words", None) or []:
            word_text = str(getattr(word, "word", "")).strip()
            if not word_text:
                continue
            words.append(
                {
                    "word": getattr(word, "word", ""),
                    "start": float(getattr(word, "start", segment.start)),
                    "end": float(getattr(word, "end", segment.end)),
                    "probability": float(getattr(word, "probability", 0.0)),
                }
            )
        probabilities = [word["probability"] for word in words]
        word_confidence = sum(probabilities) / len(probabilities) if probabilities else None
        duration = max(0.05, float(segment.end) - float(segment.start))
        low_confidence = (
            float(getattr(segment, "no_speech_prob", 0.0)) > 0.6
            or float(getattr(segment, "avg_logprob", 0.0)) < -1.0
            or float(getattr(segment, "compression_ratio", 0.0)) > 2.4
            or (duration < 0.6 and len(text.split()) >= 6)
            or (len(text) / duration) > 25.0
        )
        entries.append(
            {
                "type": "asr",
                "id": next_id,
                "start": float(segment.start),
                "end": float(segment.end),
                "text": text,
                "words": words,
                "avg_logprob": float(getattr(segment, "avg_logprob", 0.0)),
                "no_speech_prob": float(getattr(segment, "no_speech_prob", 0.0)),
                "compression_ratio": float(getattr(segment, "compression_ratio", 0.0)),
                "word_confidence": word_confidence,
                "low_confidence": low_confidence,
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--language", default="vi")
    parser.add_argument("--model", default=os.environ.get("OFFLINE_MODEL", "Systran/faster-whisper-large-v3"))
    parser.add_argument("--device", default=os.environ.get("OFFLINE_DEVICE", "cuda"))
    parser.add_argument("--compute", default=os.environ.get("OFFLINE_COMPUTE", "float16"))
    parser.add_argument("--prompt", default="")
    parser.add_argument("--hotwords", default="")
    args = parser.parse_args()

    started = time.time()
    emit({"type": "status", "stage": "loading", "model": args.model})
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute)
    emit({"type": "ready", "model": args.model, "load_ms": int((time.time() - started) * 1000)})

    entries = transcribe_file(
        model, args.audio, args.language, args.prompt, args.hotwords
    )
    for entry in entries:
        emit(entry)
    count = len(entries)

    emit({"type": "done", "segments": count, "elapsed_s": round(time.time() - started, 2)})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        emit({"type": "error", "message": str(error)})
        sys.exit(1)
