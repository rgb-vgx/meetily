#!/usr/bin/env python3
"""faster-whisper sidecar with the same JSONL protocol as whisper-helper.

stdin:  raw float32 little-endian mono 16 kHz PCM
stdout: {"type":"ready"...} and {"type":"asr","id","start","end","text"}

Uses PhoWhisper (Vietnamese fine-tune of Whisper) by default. The Rust helper
remains the fallback; this process is selected with WHISPER_BIN.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
FRAME = 1600  # 100 ms
PRE_ROLL = 2
END_SILENCE = 7  # 700 ms
MAX_SEGMENT = SAMPLE_RATE * 15
MIN_SEGMENT = SAMPLE_RATE // 2
MODEL_ID = os.environ.get("FW_MODEL", "kiendt/PhoWhisper-large-ct2")
DEVICE = os.environ.get("FW_DEVICE", "cuda")
COMPUTE = os.environ.get("FW_COMPUTE", "float16")


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def parse_args():
    language = "vi"
    args = sys.argv[1:]
    for index, arg in enumerate(args):
        if arg == "--language" and index + 1 < len(args):
            language = args[index + 1]
    return None if language in ("", "auto") else language


def rms(frame):
    if not len(frame):
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


def main():
    language = parse_args()
    started = time.time()
    emit({"type": "status", "stage": "loading", "model": MODEL_ID})
    model = WhisperModel(MODEL_ID, device=DEVICE, compute_type=COMPUTE)
    emit({"type": "ready", "model": MODEL_ID, "load_ms": int((time.time() - started) * 1000)})

    pending = np.zeros(0, dtype=np.float32)
    buffer = np.zeros(0, dtype=np.float32)
    pre_roll = []
    in_speech = False
    silence_frames = 0
    trigger_frames = 0
    noise_floor = 0.0
    processed = 0
    segment_start = 0
    next_id = 0

    def transcribe(samples, start_sample):
        nonlocal next_id
        if len(samples) < SAMPLE_RATE:
            samples = np.pad(samples, (0, SAMPLE_RATE - len(samples)))
        try:
            segments, _ = model.transcribe(
                samples,
                language=language,
                vad_filter=False,
                beam_size=5,
                condition_on_previous_text=False,
            )
        except Exception as error:  # noqa: BLE001
            emit({"type": "error", "message": f"whisper failed: {error}"})
            return
        base = start_sample / SAMPLE_RATE
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            next_id += 1
            emit(
                {
                    "type": "asr",
                    "id": next_id,
                    "start": base + float(segment.start),
                    "end": base + float(segment.end),
                    "text": text,
                }
            )

    stdin = sys.stdin.buffer
    while True:
        chunk = stdin.read(FRAME * 4)
        if not chunk:
            break
        usable = len(chunk) // 4 * 4
        if usable:
            pending = np.concatenate(
                [pending, np.frombuffer(chunk[:usable], dtype="<f4").astype(np.float32)]
            )
        while len(pending) >= FRAME:
            frame = pending[:FRAME]
            pending = pending[FRAME:]
            level = rms(frame)
            threshold = max(0.006, noise_floor * 3.0)
            loud = level > threshold

            if not in_speech:
                if noise_floor == 0.0:
                    noise_floor = max(level, 0.001)
                elif not loud:
                    noise_floor = 0.98 * noise_floor + 0.02 * level
                pre_roll.append(frame.copy())
                if len(pre_roll) > PRE_ROLL:
                    pre_roll.pop(0)
                trigger_frames = trigger_frames + 1 if loud else 0
                if trigger_frames >= 2:
                    in_speech = True
                    silence_frames = 0
                    trigger_frames = 0
                    buffer = np.concatenate(pre_roll) if pre_roll else frame.copy()
                    pre_roll = []
                    segment_start = max(0, processed - (len(buffer) - FRAME))
            else:
                buffer = np.concatenate([buffer, frame])
                silence_frames = 0 if loud else silence_frames + 1
                ended = silence_frames >= END_SILENCE or len(buffer) >= MAX_SEGMENT
                if ended:
                    trim = silence_frames * FRAME if silence_frames >= END_SILENCE else 0
                    usable_samples = buffer[: max(0, len(buffer) - trim)]
                    if len(usable_samples) >= MIN_SEGMENT:
                        transcribe(usable_samples, segment_start)
                    in_speech = False
                    silence_frames = 0
                    trigger_frames = 0
                    buffer = np.zeros(0, dtype=np.float32)
                    pre_roll = []
            processed += FRAME

    if in_speech and len(buffer) >= MIN_SEGMENT:
        transcribe(buffer, segment_start)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        emit({"type": "error", "message": str(error)})
        raise
