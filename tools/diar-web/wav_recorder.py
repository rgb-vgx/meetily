"""Incremental 16-bit WAV recorder for optional offline refinement."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


class WavRecorder:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._wave = wave.open(str(self.path), "wb")
        self._wave.setnchannels(1)
        self._wave.setsampwidth(2)
        self._wave.setframerate(SAMPLE_RATE)
        self.samples = 0

    def append(self, samples: np.ndarray) -> None:
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        if array.size == 0:
            return
        clipped = np.clip(array, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype("<i2")
        self._wave.writeframes(pcm.tobytes())
        self.samples += int(pcm.size)

    def close(self) -> None:
        try:
            self._wave.close()
        except Exception:
            pass
