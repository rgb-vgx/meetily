"""Persistent speaker enrollment (voiceprints) for the web demo."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np


def _unit(vector) -> Optional[np.ndarray]:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    norm = float(np.linalg.norm(array))
    if norm <= 1e-8:
        return None
    return array / norm


class EnrollmentStore:
    def __init__(self, path: str, max_samples: int = 5) -> None:
        self.path = Path(path)
        self.max_samples = max_samples
        self.speakers: dict[str, list[np.ndarray]] = {}
        self.reload()

    def reload(self) -> None:
        self.speakers = {}
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for name, vectors in (payload.get("speakers") or {}).items():
            cleaned = []
            for vector in vectors or []:
                unit = _unit(vector)
                if unit is not None:
                    cleaned.append(unit)
            if cleaned:
                self.speakers[str(name)] = cleaned[: self.max_samples]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "speakers": {
                name: [vector.tolist() for vector in vectors]
                for name, vectors in self.speakers.items()
            }
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(temporary, self.path)

    def add(self, name: str, embedding) -> bool:
        unit = _unit(embedding)
        name = name.strip()
        if not name or unit is None:
            return False
        vectors = self.speakers.setdefault(name, [])
        vectors.append(unit)
        self.speakers[name] = vectors[-self.max_samples :]
        self.save()
        return True

    def match(
        self, embedding, threshold: float = 0.55, margin: float = 0.0
    ) -> tuple[Optional[str], float]:
        unit = _unit(embedding)
        if unit is None or not self.speakers:
            return None, 0.0
        scores = []
        for name, vectors in self.speakers.items():
            score = max(float(np.dot(unit, vector)) for vector in vectors)
            scores.append((score, name))
        scores.sort(reverse=True)
        best_score, best_name = scores[0]
        if best_score < threshold:
            return None, best_score
        if len(scores) > 1 and best_score - scores[1][0] < margin:
            # Ambiguous between two enrolled voices; do not guess a name.
            return None, best_score
        return best_name, best_score

    def names(self) -> list[str]:
        return sorted(self.speakers)
