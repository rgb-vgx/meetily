#!/usr/bin/env python3
"""faster-whisper + Silero VAD sidecar (same JSONL protocol as whisper-helper).

stdin:  float32 little-endian mono 16 kHz PCM
stdout: {"type":"ready"...}, {"type":"asr","id","start","end","text"}

Silero VAD finalizes utterances on a rolling buffer, then PhoWhisper transcribes
each finalized utterance. This matches faster-whisper's file-level VAD quality
while still streaming.
"""

import json
import os
import re
import sys
import time
from collections import deque

import numpy as np

from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

SR = 16000
VAD_INTERVAL = int(0.8 * SR)  # run VAD every 0.8 s of new audio
FINALIZE_MARGIN = int(0.8 * SR)  # wait 0.8 s after speech before finalizing
MAX_BUFFER = 45 * SR
# Whisper needs context; transcribing isolated VAD utterances produces short,
# hallucinated fragments. Group nearby speech into windows like the desktop app.
WINDOW_MAX = int(float(os.environ.get("FW_WINDOW_SECONDS", "20")) * SR)
WINDOW_GAP = int(float(os.environ.get("FW_WINDOW_GAP_SECONDS", "1.2")) * SR)
# Fixed-window mode: transcribe 15 s windows (desktop-app-like context) instead
# of isolated VAD utterances. Set FW_WINDOW_MODE=0 to use VAD groups.
WINDOW_MODE = os.environ.get("FW_WINDOW_MODE", "1").lower() not in ("0", "false", "no")
# Cut long windows at a real silence instead of blindly at WINDOW_MAX. Off by
# default: on the 48 s reference clip it split one word pair and cost 0.6 pp
# WER, so enable with FW_WINDOW_CUT=1 only after measuring your own data.
WINDOW_CUT = os.environ.get("FW_WINDOW_CUT", "0").lower() not in ("0", "false", "no")
WINDOW_MIN = int(float(os.environ.get("FW_WINDOW_MIN_SECONDS", "8")) * SR)
WINDOW_CUT_SEARCH = int(float(os.environ.get("FW_WINDOW_CUT_SEARCH_SECONDS", "4")) * SR)
WINDOW_CUT_FRAME = int(0.16 * SR)
# Carry the tail of the previous window as a prompt: Whisper keeps cross-window
# context without condition_on_previous_text looping on itself.
CONTEXT_TAIL_CHARS = int(os.environ.get("FW_CONTEXT_TAIL_CHARS", "120"))
# Provisional pass: transcribe the unfinished tail of the buffer so the UI can
# show interim text while the 20 s window is still filling. Finals replace it.
PARTIAL = os.environ.get("FW_PARTIAL", "1").lower() not in ("0", "false", "no")
PARTIAL_INTERVAL = int(float(os.environ.get("FW_PARTIAL_INTERVAL_SECONDS", "3.0")) * SR)
PARTIAL_WINDOW = int(float(os.environ.get("FW_PARTIAL_WINDOW_SECONDS", "4.0")) * SR)
PARTIAL_MIN = int(float(os.environ.get("FW_PARTIAL_MIN_SECONDS", "1.5")) * SR)
PARTIAL_MIN_RMS = float(os.environ.get("FW_PARTIAL_MIN_RMS", "0.004"))
MODEL_ID = os.environ.get("FW_MODEL", "kiendt/PhoWhisper-large-ct2")
# A smaller model for the provisional pass keeps the 20 s final pass cheap.
PARTIAL_MODEL_ID = os.environ.get("FW_PARTIAL_MODEL", "").strip() or MODEL_ID
DEVICE = os.environ.get("FW_DEVICE", "cuda")
COMPUTE = os.environ.get("FW_COMPUTE", "float16")
VAD_OPTIONS = VadOptions(
    threshold=0.55,
    min_speech_duration_ms=300,
    min_silence_duration_ms=700,
    speech_pad_ms=350,
    max_speech_duration_s=30,
)
INITIAL_PROMPT = os.environ.get("FW_PROMPT", "").strip()
# Measured on real meeting audio: faster-whisper echoes this list instead of
# transcribing (2-5 rows survive on a 120 s clip), so the server no longer sets
# it. Keep it only for experiments via FW_HOTWORDS.
HOTWORDS = os.environ.get("FW_HOTWORDS", "").strip()
HOTWORDS_FILE = os.environ.get("FW_HOTWORDS_FILE", "").strip()
if HOTWORDS_FILE:
    try:
        with open(HOTWORDS_FILE, encoding="utf-8") as handle:
            HOTWORDS = " ".join(line.strip() for line in handle if line.strip())
    except OSError as error:
        print(json.dumps({"type": "status", "stage": "warning",
                          "message": f"hotwords file: {error}"}), flush=True)
TARGET_RMS = 0.05
MAX_GAIN = 4.0
# Browser AGC and this server-side lift can stack. Set FW_NORMALIZE_LEVEL=0
# to A/B without the server gain while keeping the browser settings.
NORMALIZE_LEVEL = os.environ.get("FW_NORMALIZE_LEVEL", "1").lower() not in (
    "0",
    "false",
    "no",
)
# Explicit silence gate before Whisper. Silero/faster-whisper VAD already filters
# internally, but a low-energy window can still reach the language model; this
# gate makes the silence/music policy explicit and tunable.
VAD_GATE = os.environ.get("FW_VAD_GATE", "1").lower() not in ("0", "false", "no")
MIN_GATE_RMS = float(os.environ.get("FW_MIN_GATE_RMS", "0.001"))
# Hallucination thresholds. The defaults are the measured ones; override them
# to sweep precision/recall on non-speech clips without editing the file.
NO_SPEECH_THRESHOLD = float(os.environ.get("FW_NO_SPEECH_THRESHOLD", "0.6"))
LOGPROB_FLOOR = float(os.environ.get("FW_LOGPROB_FLOOR", "-1.0"))
COMPRESSION_MAX = float(os.environ.get("FW_COMPRESSION_MAX", "2.4"))
WORD_CONF_FLOOR = float(os.environ.get("FW_WORD_CONF_FLOOR", "0.45"))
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
    # Prompt-echo / silence hallucinations seen with large-v3 on room tone.
    "đây là bản ghi cuộc họp",
    "bản ghi cuộc họp tiếng việt",
    "cảm ơn các bạn đã theo dõi",
    "cảm ơn các bạn đã xem",
    "hẹn gặp lại",
    "like và subscribe",
    "hãy subscribe",
    "like và chia sẻ",
    "chia sẻ video",
)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def is_recent_duplicate(text: str, recent: deque) -> bool:
    key = normalize_text(text)
    if len(key) < 12:
        return False
    return key in recent


def is_bad_text(text: str) -> bool:
    cleaned = text.lower().strip()
    if not cleaned:
        return True
    if any(phrase in cleaned for phrase in HALLUCINATIONS):
        return True
    words = cleaned.split()
    if len(words) == 1 and len(cleaned) <= 2:
        return True
    if len(words) >= 3 and len(set(words)) == 1:
        return True
    if len(words) >= 5 and len(set(words)) / len(words) < 0.25:
        return True
    # Whisper loops on noise, e.g. "Ngoại truyền thông tin" repeated 3×.
    for size in (2, 3, 4):
        span = size * 3
        for index in range(0, len(words) - span + 1):
            first = words[index : index + size]
            if (
                first == words[index + size : index + 2 * size]
                and first == words[index + 2 * size : index + span]
            ):
                return True
    return False


def normalize_level(samples: np.ndarray) -> np.ndarray:
    """Lift quiet speech to a usable level without amplifying room tone."""
    if samples.size == 0:
        return samples
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 0.002 or rms >= TARGET_RMS:
        return samples
    gain = min(TARGET_RMS / rms, MAX_GAIN)
    peak = float(np.max(np.abs(samples)))
    if peak > 0.0:
        gain = min(gain, 0.99 / peak)
    if gain <= 1.0:
        return samples
    return (samples * gain).astype(np.float32)


def find_cut_point(samples: np.ndarray, limit: int) -> int:
    """Pick a window end at a real silence near ``limit``, not mid-word.

    Only move the boundary when the quietest frame is genuinely silent
    relative to the surrounding speech; otherwise keep the fixed window so
    Whisper gets the full 20 s of context.
    """
    if not WINDOW_CUT or limit <= WINDOW_MIN:
        return limit
    search_start = max(WINDOW_MIN, limit - WINDOW_CUT_SEARCH)
    last_start = max(search_start, limit - WINDOW_CUT_FRAME)
    step = max(1, WINDOW_CUT_FRAME // 2)
    best_end = limit
    best_energy = None
    energies = []
    for start in range(search_start, last_start + 1, step):
        frame = samples[start:start + WINDOW_CUT_FRAME]
        if frame.size == 0:
            break
        energy = float(np.mean(np.square(frame, dtype=np.float64)))
        energies.append(energy)
        if best_energy is None or energy < best_energy:
            best_energy = energy
            best_end = start + WINDOW_CUT_FRAME // 2
    if best_energy is None or not energies:
        return limit
    mean_energy = float(np.mean(energies))
    if best_energy > 0.002 or best_energy > 0.2 * mean_energy:
        # No clear silence in the search range; keep the full window.
        return limit
    return min(limit, max(WINDOW_MIN, best_end))


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def parse_language():
    args = sys.argv[1:]
    language = "vi"
    for index, arg in enumerate(args):
        if arg == "--language" and index + 1 < len(args):
            language = args[index + 1]
    return None if language in ("", "auto") else language


def main():
    language = parse_language()
    started = time.time()
    emit({"type": "status", "stage": "loading", "model": MODEL_ID})
    model = WhisperModel(MODEL_ID, device=DEVICE, compute_type=COMPUTE)
    partial_model = model
    if PARTIAL and PARTIAL_MODEL_ID != MODEL_ID:
        emit({"type": "status", "stage": "loading", "model": PARTIAL_MODEL_ID, "component": "partial"})
        partial_model = WhisperModel(PARTIAL_MODEL_ID, device=DEVICE, compute_type=COMPUTE)
    emit({"type": "ready", "model": MODEL_ID, "vad": "silero", "load_ms": int((time.time() - started) * 1000)})

    audio = np.zeros(0, dtype=np.float32)
    buffer_start = 0  # absolute sample index of audio[0]
    processed_end = 0  # absolute sample index already emitted
    since_vad = 0
    next_id = 0
    recent_texts = deque(maxlen=6)
    prev_tail = ""

    def build_prompt():
        parts = [part for part in (INITIAL_PROMPT, prev_tail) if part]
        text = " ".join(parts).strip()
        return text or None

    def transcribe(samples, start_sample):
        nonlocal next_id, prev_tail
        if VAD_GATE and samples.size:
            rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
            if rms < MIN_GATE_RMS:
                return
        if NORMALIZE_LEVEL:
            samples = normalize_level(samples)
        if len(samples) < SR:
            samples = np.pad(samples, (0, SR - len(samples)))
        try:
            segments, _ = model.transcribe(
                samples,
                language=language,
                vad_filter=True,
                beam_size=5,
                initial_prompt=build_prompt(),
                hotwords=HOTWORDS or None,
                condition_on_previous_text=False,
                word_timestamps=True,
                no_speech_threshold=NO_SPEECH_THRESHOLD,
                log_prob_threshold=LOGPROB_FLOOR,
                compression_ratio_threshold=COMPRESSION_MAX,
                temperature=[0.0, 0.2, 0.4],
            )
        except Exception as error:  # noqa: BLE001
            emit({"type": "error", "message": f"whisper failed: {error}"})
            return
        base = start_sample / SR
        accepted_texts = []
        for segment in segments:
            text = segment.text.strip()
            if not text or is_bad_text(text):
                continue
            if is_recent_duplicate(text, recent_texts):
                continue
            no_speech = float(getattr(segment, "no_speech_prob", 0.0))
            avg_logprob = float(getattr(segment, "avg_logprob", 0.0))
            compression = float(getattr(segment, "compression_ratio", 0.0))
            if no_speech > NO_SPEECH_THRESHOLD and avg_logprob < LOGPROB_FLOOR:
                continue
            words = []
            for word in getattr(segment, "words", None) or []:
                word_text = str(getattr(word, "word", "")).strip()
                if not word_text:
                    continue
                words.append(
                    {
                        "word": getattr(word, "word", ""),
                        "start": base + float(getattr(word, "start", segment.start)),
                        "end": base + float(getattr(word, "end", segment.end)),
                        "probability": float(getattr(word, "probability", 0.0)),
                    }
                )
            probabilities = [word["probability"] for word in words]
            word_confidence = sum(probabilities) / len(probabilities) if probabilities else None
            duration = max(0.05, float(segment.end) - float(segment.start))
            words_count = len(text.split())
            chars_per_second = len(text) / duration
            low_confidence = (
                no_speech > NO_SPEECH_THRESHOLD
                or avg_logprob < LOGPROB_FLOOR
                or compression > COMPRESSION_MAX
                or (word_confidence is not None and word_confidence < WORD_CONF_FLOOR)
                # Whisper can turn a 300 ms noise burst into a whole sentence.
                or (duration < 0.6 and words_count >= 6)
                or chars_per_second > 25.0
            )
            recent_texts.append(normalize_text(text))
            next_id += 1
            emit(
                {
                    "type": "asr",
                    "id": next_id,
                    "start": base + float(segment.start),
                    "end": base + float(segment.end),
                    "text": text,
                    "words": words,
                    "avg_logprob": avg_logprob,
                    "no_speech_prob": no_speech,
                    "compression_ratio": compression,
                    "word_confidence": word_confidence,
                    "low_confidence": low_confidence,
                }
            )
            accepted_texts.append(text)
        if accepted_texts:
            prev_tail = " ".join(accepted_texts)[-CONTEXT_TAIL_CHARS:].strip()

    def transcribe_partial(samples, start_sample):
        """Cheap provisional pass over the unfinished tail; no state mutation."""
        if not PARTIAL or len(samples) < PARTIAL_MIN:
            return
        window = samples[-PARTIAL_WINDOW:]
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        if rms < PARTIAL_MIN_RMS:
            return
        if NORMALIZE_LEVEL:
            window = normalize_level(window)
        if len(window) < SR:
            window = np.pad(window, (0, SR - len(window)))
        try:
            segments, _ = partial_model.transcribe(
                window,
                language=language,
                vad_filter=False,
                beam_size=1,
                initial_prompt=build_prompt(),
                hotwords=HOTWORDS or None,
                condition_on_previous_text=False,
                word_timestamps=False,
                no_speech_threshold=NO_SPEECH_THRESHOLD,
                log_prob_threshold=LOGPROB_FLOOR,
                compression_ratio_threshold=COMPRESSION_MAX,
                temperature=0.0,
            )
        except Exception:  # noqa: BLE001 - provisional text is best effort
            return
        texts = []
        for segment in segments:
            text = segment.text.strip()
            if not text or is_bad_text(text):
                continue
            texts.append(text)
        if not texts:
            return
        base = (start_sample + len(samples) - len(window)) / SR
        emit(
            {
                "type": "partial",
                "start": round(base, 2),
                "end": round(base + len(window) / SR, 2),
                "text": " ".join(texts),
            }
        )

    def process(final=False):
        nonlocal processed_end, audio, buffer_start
        if len(audio) < int(0.3 * SR):
            return
        if not WINDOW_MODE:
            return process_vad(final)

        # Fixed windows give Whisper enough context; do not split at every
        # 700 ms silence. VAD still runs inside model.transcribe().
        while len(audio) - FINALIZE_MARGIN >= WINDOW_MAX or (final and len(audio) >= int(0.5 * SR)):
            if len(audio) - FINALIZE_MARGIN >= WINDOW_MAX:
                size = find_cut_point(audio, WINDOW_MAX)
            else:
                size = len(audio)
            transcribe(audio[:size], buffer_start)
            processed_end = buffer_start + size
            audio = audio[size:]
            buffer_start += size
            if final and len(audio) < int(0.5 * SR):
                break
        # Trim ancient audio if the caller keeps pushing after a long silence.
        if buffer_start > processed_end + 10 * SR:
            buffer_start = processed_end

    def process_vad(final=False):
        nonlocal processed_end, audio, buffer_start
        try:
            stamps = get_speech_timestamps(audio, VAD_OPTIONS, sampling_rate=SR)
        except Exception as error:  # noqa: BLE001
            emit({"type": "error", "message": f"vad failed: {error}"})
            return
        groups = []
        current = None
        for stamp in stamps:
            start = int(stamp["start"])
            end = int(stamp["end"])
            if end <= processed_end - buffer_start:
                continue
            if start < processed_end - buffer_start:
                start = processed_end - buffer_start
            if end - start < int(0.15 * SR):
                continue
            if current is None:
                current = [start, end]
            elif start - current[1] <= WINDOW_GAP and end - current[0] <= WINDOW_MAX:
                current[1] = max(current[1], end)
            else:
                groups.append(tuple(current))
                current = [start, end]
        if current is not None:
            groups.append(tuple(current))
        for start, end in groups:
            abs_start = buffer_start + start
            abs_end = buffer_start + end
            if abs_end <= processed_end:
                continue
            if not final and end > len(audio) - FINALIZE_MARGIN:
                continue
            if end - start < int(0.3 * SR):
                continue
            transcribe(audio[start:end], abs_start)
            processed_end = max(processed_end, abs_end)
        drop = processed_end - buffer_start - int(1.0 * SR)
        if drop > 10 * SR and len(audio) > MAX_BUFFER // 2:
            audio = audio[drop:]
            buffer_start += drop


    stdin = sys.stdin.buffer
    since_partial = 0
    while True:
        chunk = stdin.read(int(0.2 * SR) * 4)
        if not chunk:
            break
        usable = len(chunk) // 4 * 4
        if usable:
            audio = np.concatenate([audio, np.frombuffer(chunk[:usable], dtype="<f4").astype(np.float32)])
            since_vad += usable // 4
            since_partial += usable // 4
        if since_vad >= VAD_INTERVAL:
            process(final=False)
            since_vad = 0
        if PARTIAL and since_partial >= PARTIAL_INTERVAL:
            transcribe_partial(audio, buffer_start)
            since_partial = 0
        if len(audio) > MAX_BUFFER:
            process(final=True)

    process(final=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        emit({"type": "error", "message": str(error)})
        raise
