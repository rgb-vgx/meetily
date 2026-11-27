#!/usr/bin/env python3
"""Generate the Vietnamese benchmark with VieNeu-TTS v3 Turbo (5 regional voices)."""

import sys
import wave
from pathlib import Path

import numpy as np
import soxr

sys.path.insert(0, str(Path(__file__).parent))
from generate_vi_benchmark import GAP, LEAD, OUT, SCENARIOS, SR  # noqa: E402

from vieneu import Vieneu  # noqa: E402

VOICE = {
    "PM": "Mai Anh",       # Nữ · Bắc
    "Dev": "Thiện Minh",   # Nam · Bắc
    "QA": "Thùy Dung",     # Nữ · Nam
    "Design": "Quang Sơn", # Nam · Trung
    "Ops": "Ngọc Trân",    # Nữ · Trung
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tts = Vieneu()
    model_rate = getattr(tts, "sample_rate", 48000) or 48000

    for name, scenario in SCENARIOS.items():
        timeline = []
        gt = []
        prev_end = LEAD
        for speaker, text, overlap in scenario["lines"]:
            label = speaker[0]
            audio = np.asarray(tts.infer(text, voice=VOICE[label]), dtype=np.float32)
            if model_rate != SR:
                audio = soxr.resample(audio, model_rate, SR).astype(np.float32)
            duration = len(audio) / SR
            start = prev_end + GAP if overlap == 0 else max(LEAD, prev_end - overlap)
            end = start + duration
            timeline.append((start, audio))
            gt.append((label, start, end))
            prev_end = end

        total = max(end for _, _, end in gt) + 1.0
        audio = np.zeros(int(total * SR), dtype=np.float32)
        for start, samples in timeline:
            offset = int(start * SR)
            audio[offset:offset + len(samples)] += samples

        snr = scenario.get("noise_snr")
        if snr:
            active = np.zeros_like(audio, dtype=bool)
            for _, start, end in gt:
                active[int(start * SR):int(end * SR)] = True
            speech_rms = float(np.sqrt(np.mean(audio[active] ** 2))) if active.any() else 0.05
            noise = np.random.default_rng(7).normal(0, 1, len(audio)).astype(np.float32)
            noise *= speech_rms / (10 ** (snr / 20)) / max(float(np.sqrt(np.mean(noise ** 2))), 1e-9)
            audio += noise

        peak = float(np.max(np.abs(audio))) or 1.0
        if peak > 0.98:
            audio *= 0.98 / peak
        pcm16 = (audio * 32767).astype("<i2")

        with wave.open(str(OUT / f"{name}.wav"), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SR)
            handle.writeframes(pcm16.tobytes())

        with open(OUT / f"{name}.rttm", "w", encoding="utf-8") as handle:
            for label, start, end in gt:
                handle.write(
                    f"SPEAKER {name} 1 {start:.3f} {end-start:.3f} <NA> <NA> {label} <NA> <NA>\n"
                )

        print(
            f"{name}: {total:.1f}s, {len({g[0] for g in gt})} speakers, {len(gt)} turns, snr={snr}",
            flush=True,
        )


if __name__ == "__main__":
    main()
