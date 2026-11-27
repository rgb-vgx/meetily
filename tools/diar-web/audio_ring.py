"""Bounded in-memory audio buffer for speaker embeddings."""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000


class AudioRing:
    def __init__(self, max_seconds: float = 180.0, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.max_samples = int(max_seconds * sample_rate)
        self.chunks: list[tuple[int, np.ndarray]] = []
        self.total = 0

    @property
    def latest_time(self) -> float:
        return self.total / self.sample_rate

    def append(self, samples: np.ndarray) -> None:
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        if array.size == 0:
            return
        self.chunks.append((self.total, array.copy()))
        self.total += int(array.size)
        cutoff = self.total - self.max_samples
        while self.chunks and self.chunks[0][0] + len(self.chunks[0][1]) < cutoff:
            self.chunks.pop(0)

    def slice(self, start: float, end: float) -> np.ndarray | None:
        begin = max(0, int(float(start) * self.sample_rate))
        stop = min(self.total, int(float(end) * self.sample_rate))
        if stop <= begin:
            return None
        parts: list[np.ndarray] = []
        for offset, array in self.chunks:
            left = max(begin, offset)
            right = min(stop, offset + len(array))
            if right > left:
                parts.append(array[left - offset : right - offset])
        if not parts:
            return None
        return np.concatenate(parts)
