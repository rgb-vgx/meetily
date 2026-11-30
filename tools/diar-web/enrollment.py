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
    def __init__(
        self,
        path: str,
        max_samples: int = 5,
        top_k: int = 2,
        asnorm_min_cohort: int = 3,
    ) -> None:
        self.path = Path(path)
        self.max_samples = max_samples
        self.top_k = top_k
        self.asnorm_min_cohort = asnorm_min_cohort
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

    def _score(self, unit: np.ndarray, vectors: list[np.ndarray]) -> float:
        """Multi-sample score: mean of the top-k sample similarities.

        One sample per speaker falls back to that single similarity, so old
        enrollments keep working unchanged.
        """
        similarities = sorted(
            (float(np.dot(unit, vector)) for vector in vectors), reverse=True
        )
        if not similarities:
            return 0.0
        top = similarities[: max(1, min(self.top_k, len(similarities)))]
        return sum(top) / len(top)

    def asnorm_scores(
        self, embedding, cohort: Optional[list] = None
    ) -> list[tuple[float, str]]:
        """AS-Norm style scores using other identities as the cohort.

        The cohort is the session identities plus the other enrolled speakers;
        callers pass it explicitly because the store does not know the session.
        Without a usable cohort (fewer than ``asnorm_min_cohort`` scores or a
        degenerate spread) the raw scores are returned unchanged.
        """
        unit = _unit(embedding)
        if unit is None:
            return []
        raw = [
            (self._score(unit, vectors), name)
            for name, vectors in self.speakers.items()
        ]
        raw.sort(reverse=True)
        impostor = []
        for vector in cohort or []:
            impostor_unit = _unit(vector)
            if impostor_unit is not None:
                impostor.append(float(np.dot(unit, impostor_unit)))
        if len(impostor) >= self.asnorm_min_cohort:
            mean = float(np.mean(impostor))
            deviation = float(np.std(impostor))
            if deviation > 1e-4:
                return [
                    ((score - mean) / deviation, name) for score, name in raw
                ]
        return raw

    def match(
        self,
        embedding,
        threshold: float = 0.55,
        margin: float = 0.0,
        asnorm: bool = False,
        cohort: Optional[list] = None,
        asnorm_threshold: float = 1.0,
    ) -> tuple[Optional[str], float]:
        if asnorm:
            scores = self.asnorm_scores(embedding, cohort)
            threshold = asnorm_threshold
        else:
            unit = _unit(embedding)
            if unit is None or not self.speakers:
                return None, 0.0
            scores = sorted(
                (
                    (self._score(unit, vectors), name)
                    for name, vectors in self.speakers.items()
                ),
                reverse=True,
            )
        if not scores:
            return None, 0.0
        best_score, best_name = scores[0]
        if best_score < threshold:
            return None, best_score
        if len(scores) > 1 and best_score - scores[1][0] < margin:
            # Ambiguous between two enrolled voices; do not guess a name.
            return None, best_score
        return best_name, best_score

    def names(self) -> list[str]:
        return sorted(self.speakers)
