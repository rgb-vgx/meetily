"""Training-free speaker linking for the streaming diarization snapshot.

The diarizer emits a fixed number of slot ids (Nemotron-3: 8).  A slot is a
concurrency lane, not a speaker identity: once a lane is reused, the same id
can describe a different person.  This module relabels the diarization
segments with session-level speaker identities using only:

  * the diarization segments (activity + slot id), and
  * speaker embeddings of the corresponding audio.

It never changes voice activity, so missed speech and false alarms are exactly
those of the diarizer; every change is a reduction in speaker confusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import numpy as np


@dataclass
class LinkerConfig:
    # Cosine threshold for keeping the slot's current identity.
    threshold: float = 0.50
    # Much stricter threshold for moving a segment to an identity that lives
    # on another slot (avoid merging different people with similar voices).
    cross_link: float = 0.75
    # A slot may only leave its current identity when the new one is this much
    # better (the "relink margin" from the paper).
    margin: float = 0.15
    # Do not emit a new identity before this much speech on the slot.
    min_speech_s: float = 1.5
    # A slot must disagree with its current identity for this long before we
    # create a new identity. One noisy/overlapping segment must not invent a
    # phantom speaker. 15 s is the fold-back policy validated on long20:
    # 12 -> 10 identities and purity 80.7 -> 84.8 at ~equal DER.
    new_speaker_s: float = 15.0
    # A long segment that is clearly unlike the slot's current identity can
    # split immediately; waiting is only needed for ambiguous/noisy cases.
    strong_mismatch: float = 0.20
    strong_mismatch_s: float = 2.0
    # When a slot hosts more than one person, split it into sub-clusters.
    split_threshold: float = 0.55
    split_min_speech_s: float = 3.0
    split_min_slot_s: float = 20.0
    split_min_cluster_s: float = 4.0
    split_min_cluster_ratio: float = 0.30
    # While live, retry slot splitting every N seconds once all slots are used.
    split_interval_s: float = 5.0
    # Segments younger than this are still provisional in the diarizer.
    stable_lag_s: float = 1.5
    # Ignore very short fragments for embedding.
    min_segment_s: float = 0.35
    # Two slots active together for this long are two people (cannot-link).
    cannot_link_overlap_s: float = 2.0
    # Embed only the largest non-overlapped span of a segment. A segment that
    # overlaps another speaker contains a voice mixture and poisons the bank.
    # Off by default: on long20 it produced 13 identities / DER 19.9 vs 12 /
    # 19.8 for the full segment, so keep it as an opt-in A/B knob.
    clean_embedding: bool = False
    # Split a long segment when its start/end embeddings look like different
    # speakers. Opt-in until A/B proves it on real meetings.
    change_point_split: bool = False
    change_point_min_s: float = 6.0
    change_point_window_s: float = 1.5
    change_point_threshold: float = 0.40
    # Keep the embedding cache bounded per session.
    cache_limit: int = 4000


def _unit(vector: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    norm = float(np.linalg.norm(array))
    if norm <= 1e-8:
        return None
    return array / norm


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


class SpeakerLinker:
    def __init__(
        self,
        embed: Callable[[np.ndarray], Awaitable[Optional[np.ndarray]]],
        config: Optional[LinkerConfig] = None,
        trust_raw_slots: bool = True,
    ) -> None:
        self.embed = embed
        self.cfg = config or LinkerConfig()
        # HTTP live mode receives per-utterance local tags (always 1..k within
        # one completion), so the tag says nothing about the session-wide
        # speaker. In that mode identities come from the embedding bank only.
        self.trust_raw_slots = trust_raw_slots
        self.bank: dict[int, np.ndarray] = {}
        self.bank_weights: dict[int, float] = {}
        self.slot_identity: dict[int, int] = {}
        self.slot_speech: dict[int, float] = {}
        self.pending_new: dict[int, float] = {}
        self.cache: dict[tuple[float, float, int], np.ndarray] = {}
        self.segment_embeddings: list[tuple[int, float, float, np.ndarray, float]] = []
        self.split_slots: set[int] = set()
        self.slot_subcentroids: dict[int, dict[int, np.ndarray]] = {}
        self.last_split_time = 0.0
        # Raw diarization slots 1..8 are valid provisional identities. New
        # identities for reused slots start above that range. In embedding-only
        # mode the raw tags mean nothing, so identities start from 1.
        self.next_identity = 1 if not self.trust_raw_slots else 9

    def _new_identity(self) -> int:
        identity = self.next_identity
        self.next_identity += 1
        return identity

    def _update_bank(self, identity: int, embedding: np.ndarray, weight: float) -> None:
        weight = max(0.1, float(weight))
        previous = self.bank_weights.get(identity, 0.0)
        if previous <= 0.0 or identity not in self.bank:
            self.bank[identity] = embedding.copy()
            self.bank_weights[identity] = weight
            return
        total = previous + weight
        merged = (self.bank[identity] * previous + embedding * weight) / total
        merged = _unit(merged)
        if merged is not None:
            self.bank[identity] = merged
            self.bank_weights[identity] = total

    def _clean_span(
        self, segment: dict, segments: list[dict]
    ) -> tuple[float, float]:
        """Largest sub-span not overlapped by a different raw slot."""
        if not self.cfg.clean_embedding:
            return float(segment.get("start", 0.0)), float(segment.get("end", 0.0))
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        own_slot = int(segment.get("_slot", -1))
        intervals: list[tuple[float, float]] = []
        for other in segments:
            if other is segment:
                continue
            if int(other.get("_slot", -1)) == own_slot:
                continue
            overlap_start = max(start, float(other.get("start", 0.0)))
            overlap_end = min(end, float(other.get("end", 0.0)))
            if overlap_end > overlap_start:
                intervals.append((overlap_start, overlap_end))
        if not intervals:
            return start, end
        intervals.sort()
        best = None
        cursor = start
        for left, right in intervals:
            if left > cursor:
                candidate = (cursor, min(left, end))
                if best is None or candidate[1] - candidate[0] > best[1] - best[0]:
                    best = candidate
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            candidate = (cursor, end)
            if best is None or candidate[1] - candidate[0] > best[1] - best[0]:
                best = candidate
        if best is None or best[1] - best[0] < self.cfg.min_segment_s:
            return start, end
        return best

    def _overlaps_other_slot(
        self,
        segment: dict,
        candidate: int,
        segments: list[dict],
        own_slot: int,
    ) -> bool:
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        for other in segments:
            if other is segment:
                continue
            if int(other.get("_slot", -1)) == own_slot:
                continue
            if int(other.get("_identity", -1)) != candidate:
                continue
            overlap = min(end, float(other.get("end", 0.0))) - max(
                start, float(other.get("start", 0.0))
            )
            if overlap >= self.cfg.cannot_link_overlap_s:
                return True
        return False

    def _assign(
        self,
        slot: int,
        embedding: np.ndarray,
        segment: dict,
        segments: list[dict],
        duration: float,
    ) -> int:
        # A split slot has per-cluster centroids; route the new segment to its
        # sub-speaker before the normal slot logic.
        if slot in self.slot_subcentroids:
            sub = self.slot_subcentroids[slot]
            sub_best, sub_score = -1, -1.0
            for identity, centroid in sub.items():
                score = _cosine(embedding, centroid)
                if score > sub_score:
                    sub_best, sub_score = identity, score
            if sub_score >= self.cfg.threshold:
                self.slot_identity[slot] = sub_best
                self.pending_new[slot] = 0.0
                return sub_best

        current = self.slot_identity.get(slot)
        scores = {
            identity: _cosine(embedding, centroid)
            for identity, centroid in self.bank.items()
        }

        if not self.trust_raw_slots:
            best_identity, best_score = -1, -1.0
            for identity, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
                if score >= self.cfg.threshold:
                    best_identity, best_score = identity, score
                    break
            if best_identity > 0:
                self.slot_identity[slot] = best_identity
                return best_identity
            if duration < self.cfg.min_speech_s:
                # Too short to justify a new speaker; leave it unknown.
                return None
            new_identity = self._new_identity()
            self.slot_identity[slot] = new_identity
            self.bank[new_identity] = embedding.copy()
            self.bank_weights[new_identity] = max(0.1, duration)
            return new_identity

        current_score = scores.get(current, -1.0) if current is not None else -1.0

        # The best identity from another slot, if it is a very strong match and
        # is not active at the same time.
        best_identity, best_score = -1, -1.0
        for identity, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
            if identity == current:
                continue
            if score < self.cfg.cross_link:
                continue
            if self._overlaps_other_slot(segment, identity, segments, slot):
                continue
            best_identity, best_score = identity, score
            break

        if current is None:
            # First stable segment of a slot: trust the raw slot id. Only use a
            # strict cross-slot match when the same voice appears on a new lane.
            chosen = best_identity if best_identity > 0 else (slot if slot > 0 else self._new_identity())
        elif current_score >= self.cfg.threshold:
            if (
                best_identity > 0
                and best_score >= current_score + self.cfg.margin
            ):
                chosen = best_identity
            else:
                chosen = current
            self.pending_new[slot] = 0.0
        elif best_identity > 0:
            chosen = best_identity
            self.pending_new[slot] = 0.0
        else:
            # Embedding disagreement alone is not enough to invent a speaker:
            # the same voice changes with noise/level and would be split in
            # two. Accumulate disagreement and only fold back a new identity
            # after new_speaker_s seconds of evidence.
            self.pending_new[slot] = self.pending_new.get(slot, 0.0) + duration
            if self.pending_new[slot] >= self.cfg.new_speaker_s:
                new_identity = self._new_identity()
                self.slot_identity[slot] = new_identity
                self.pending_new[slot] = 0.0
                self.bank[new_identity] = embedding.copy()
                self.bank_weights[new_identity] = max(0.1, duration)
                return new_identity
            chosen = current

        self.slot_identity[slot] = chosen
        return chosen

    @staticmethod
    def _kmeans(matrix: np.ndarray, k: int, seed: int = 7):
        rng = np.random.default_rng(seed)
        # k-means++ style seeding: start with one point, then repeatedly add
        # the point least similar to the current centers. This avoids the
        # degenerate "all points in one cluster" case on small synthetic sets.
        first = int(rng.integers(0, len(matrix)))
        chosen = [first]
        while len(chosen) < k:
            distances = 1.0 - np.max(matrix @ matrix[chosen].T, axis=1)
            distances[chosen] = -1.0
            chosen.append(int(np.argmax(distances)))
        centers = matrix[chosen].copy()
        labels = np.full(len(matrix), -1, dtype=int)
        for _ in range(25):
            scores = matrix @ centers.T
            new_labels = np.argmax(scores, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for index in range(k):
                members = matrix[labels == index]
                if len(members):
                    centers[index] = _unit(members.mean(axis=0))
        return labels, centers

    def _split_slots(self, output: list[dict]) -> None:
        """Split a raw slot when its stable embeddings form distinct voices."""
        if not self.segment_embeddings:
            return
        # Only an exhausted slot head needs splitting. Below 8 used slots the
        # diarizer already has enough capacity, so splitting is much more likely
        # to turn one voice into two phantom speakers.
        if len(self.slot_identity) < 8:
            return
        by_slot: dict[int, list[tuple[float, float, np.ndarray, float]]] = {}
        for slot, start, end, embedding, duration in self.segment_embeddings:
            if self.slot_identity.get(slot, slot) != slot:
                continue
            by_slot.setdefault(slot, []).append((start, end, embedding, duration))

        relabel: dict[tuple[float, float, int], int] = {}
        for slot, items in by_slot.items():
            if slot in self.split_slots:
                continue
            if len(items) < 3:
                continue
            matrix = np.stack([item[2] for item in items])
            durations = np.asarray([item[3] for item in items])
            total = float(durations.sum())
            if total < self.cfg.split_min_slot_s:
                continue
            best = None
            for k in range(2, min(4, len(items) - 1) + 1):
                candidate = None
                for seed in range(10):
                    labels, centers = self._kmeans(matrix, k, seed=seed)
                    if len(set(labels)) < 2:
                        continue
                    max_cos = max(
                        _cosine(centers[i], centers[j])
                        for i in range(k)
                        for j in range(i + 1, k)
                    )
                    if max_cos >= self.cfg.split_threshold:
                        continue
                    cluster_durations = [
                        float(durations[labels == i].sum()) for i in range(k)
                    ]
                    if min(cluster_durations) < max(
                        self.cfg.split_min_speech_s,
                        self.cfg.split_min_cluster_s,
                        self.cfg.split_min_cluster_ratio * total,
                    ):
                        continue
                    score = (max_cos, -min(cluster_durations))
                    if candidate is None or score < candidate[0]:
                        candidate = (score, labels, cluster_durations)
                if candidate is not None:
                    best = (k, candidate[1], candidate[2])
                    # Prefer the smallest valid k (2 people in a slot); only
                    # try 3-4 if two clusters cannot explain the slot.
                    break
            if best is None:
                continue
            k, labels, cluster_durations = best
            keep = int(np.argmax(cluster_durations))
            new_ids = {keep: slot}
            for index in range(k):
                if index != keep:
                    new_ids[index] = self._new_identity()

            centroids = {}
            for index in range(k):
                members = matrix[labels == index]
                centroid = _unit(members.mean(axis=0))
                if centroid is None:
                    continue
                identity = new_ids[index]
                centroids[identity] = centroid
                if identity not in self.bank:
                    self.bank[identity] = centroid
                    self.bank_weights[identity] = float(cluster_durations[index])
                else:
                    self._update_bank(identity, centroid, float(cluster_durations[index]))
            if len(centroids) >= 2:
                self.slot_subcentroids[slot] = centroids
                self.split_slots.add(slot)
            for (start, end, _, _), label in zip(items, labels):
                relabel[(round(start, 2), round(end, 2), slot)] = new_ids[int(label)]

        if not relabel:
            return
        for segment in output:
            key = (round(float(segment["start"]), 2), round(float(segment["end"]), 2),
                   int(segment.get("_slot", segment.get("speaker", 0))))
            if key in relabel:
                segment["speaker"] = relabel[key]

    async def _split_change_points(
        self, prepared: list[dict], audio
    ) -> list[dict]:
        """Split a long segment when its endpoints mismatch acoustically."""
        if not self.cfg.change_point_split:
            return prepared
        expanded: list[dict] = []
        for segment in prepared:
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
            duration = end - start
            if duration <= self.cfg.change_point_min_s:
                expanded.append(segment)
                continue
            window = min(self.cfg.change_point_window_s, duration / 3.0)
            if window < 0.5:
                expanded.append(segment)
                continue
            left_samples = audio.slice(start, start + window)
            right_samples = audio.slice(end - window, end)
            if (
                left_samples is None
                or right_samples is None
                or left_samples.size < int(0.2 * 16000)
                or right_samples.size < int(0.2 * 16000)
            ):
                expanded.append(segment)
                continue
            try:
                left = _unit(await self.embed(left_samples))
                right = _unit(await self.embed(right_samples))
            except Exception:  # noqa: BLE001 - keep the segment
                left = right = None
            if (
                left is not None
                and right is not None
                and _cosine(left, right) < self.cfg.change_point_threshold
            ):
                middle = (start + end) / 2.0
                left_segment = dict(segment)
                left_segment["end"] = middle
                right_segment = dict(segment)
                right_segment["start"] = middle
                expanded.extend([left_segment, right_segment])
            else:
                expanded.append(segment)
        return expanded

    async def label(self, segments: list[dict], audio, final: bool = False) -> list[dict]:
        """Return a copy of *segments* with session-level speaker identities."""
        if not segments:
            return segments

        output: list[dict] = []
        latest = float(getattr(audio, "latest_time", 0.0))
        prepared: list[dict] = []
        for raw in segments:
            segment = dict(raw)
            try:
                slot = int(segment.get("speaker", 0))
            except (TypeError, ValueError):
                slot = 0
            segment["_slot"] = slot
            prepared.append(segment)
        prepared.sort(key=lambda item: float(item.get("start", 0.0)))
        prepared = await self._split_change_points(prepared, audio)
        prepared.sort(key=lambda item: float(item.get("start", 0.0)))
        for segment in prepared:
            slot = int(segment["_slot"])
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
            duration = max(0.0, end - start)

            identity = self.slot_identity.get(slot)
            # In HTTP live mode every incoming turn already belongs to a
            # completed utterance: it is stable by definition, and waiting for
            # stable_lag would leave it unlabeled until the next completion.
            stable = final or not self.trust_raw_slots or end <= latest - self.cfg.stable_lag_s
            if duration >= self.cfg.min_segment_s and stable:
                key = (round(start, 2), round(end, 2), slot)
                embedding = self.cache.get(key)
                if embedding is None:
                    clean_start, clean_end = self._clean_span(segment, prepared)
                    samples = audio.slice(clean_start, clean_end)
                    if samples is not None and samples.size >= int(0.20 * 16000):
                        embedding = _unit(await self.embed(samples))
                    if embedding is not None:
                        if len(self.cache) >= self.cfg.cache_limit:
                            self.cache.clear()
                        self.cache[key] = embedding
                        self.segment_embeddings.append(
                            (slot, start, end, embedding, duration)
                        )
                if embedding is not None:
                    identity = self._assign(slot, embedding, segment, output, duration)
                    self.slot_speech[slot] = self.slot_speech.get(slot, 0.0) + duration
                    # Do not let a mismatched/noisy segment poison the bank;
                    # only update when it agrees with the assigned identity.
                    if identity is not None and (
                        identity not in self.bank
                        or _cosine(embedding, self.bank[identity]) >= self.cfg.threshold
                    ):
                        self._update_bank(identity, embedding, duration)

            # Never expose a raw diarization slot as a speaker: slots are
            # concurrency lanes and may be 1..8 even for two people. Until the
            # linker has an identity, show "unknown" instead of inventing one.
            segment["speaker"] = identity
            segment["_identity"] = identity
            output.append(segment)

        if final:
            self._split_slots(output)
        elif (
            len(self.slot_identity) >= 8
            and latest - self.last_split_time >= self.cfg.split_interval_s
        ):
            self.last_split_time = latest
            self._split_slots(output)

        for segment in output:
            segment.pop("_slot", None)
            segment.pop("_identity", None)
        return output
