"""Global speaker re-clustering for the end of a meeting.

The live linker commits speaker identities as audio arrives. On a long
meeting the same voice can end up on several identities (slot reuse, noise,
level changes) and one identity can host more than one person. This module
revisits the whole session after it ends and produces a better global
assignment without changing speech activity.

Two modes:

``merge``
    Start from the live identities and only merge their centroids when the
    embeddings agree. Conservative; suitable for short meetings where the
    linker is already accurate.

``kmeans``
    Re-cluster all segment embeddings globally. K is the user-provided speaker
    count when available, otherwise ``identities + kmeans_extra``. Multiple
    k-means++ restarts are scored by centroid separation, and concurrent
    segments are moved out of the same cluster (cannot-link). This is what
    fixes long-meeting confusion, where merge-only cannot split a mixed
    identity.

``partition`` (TFAF-lite)
    Do not hard-code the speaker count. Sweep k-means over a candidate range,
    score each partition with a cosine silhouette, keep the best k, then merge
    the clusters that co-occur across all candidate partitions (consensus).
    Concurrent segments still cannot share a cluster. Opt-in only: on long20
    the silhouette keeps rising with k, so the sweep still lands at the top of
    its range and DER was worse than ``kmeans`` (20.5 vs 15.8).

``auto`` selects ``kmeans`` only for sessions at least
``kmeans_min_seconds`` long; short sessions use ``merge`` because forcing new
clusters there made short-meeting DER slightly worse in the benchmark.

Dependency-free beyond numpy so the same code runs in the server process and
in offline benchmark scripts.
"""

from __future__ import annotations

import inspect
import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Optional

import numpy as np


@dataclass
class ReclusterConfig:
    """Thresholds and guards for the offline global pass."""

    mode: str = "auto"  # auto | merge | kmeans | partition
    # Cosine similarity of two identity centroids required to merge them.
    merge_threshold: float = 0.68
    # Extra margin when one side has less than ``min_identity_speech_s``.
    short_identity_bonus: float = 0.06
    # Identities below this much speech are merged only with the bonus above.
    min_identity_speech_s: float = 2.0
    # Segments shorter than this are not used for centroid estimation.
    min_segment_s: float = 0.35
    # Two segments overlapping this long are definitely different speakers.
    cannot_link_overlap_s: float = 0.5
    # Optionally assign "unknown" segments to the nearest final identity.
    assign_unknown: bool = False
    assign_threshold: float = 0.72
    # Cap embedding cost for very long diarization turns.
    max_segment_s: float = 30.0
    # Do not run on tiny sessions; there is nothing to resolve and the result
    # is noise.
    min_segments: int = 8
    # K-means mode.
    expected_speakers: Optional[int] = None
    kmeans_extra: int = 2
    kmeans_min_seconds: float = 900.0
    kmeans_restarts: int = 12
    kmeans_max_iterations: int = 50
    kmeans_max_speakers: int = 20
    enforce_cannot_link: bool = True
    # Partition (TFAF-lite) mode: how much of the candidate partitions must
    # co-assign two segments before their clusters are merged.
    partition_consensus: float = 0.6
    # How far above the live identity count the k sweep may go. Measured on
    # long20: cosine silhouette rises monotonically with k, so a wider sweep
    # only over-splits; keep it at the k-means headroom.
    partition_k_extra: int = 2


@dataclass
class SegmentVector:
    index: int
    speaker: Any
    start: float
    end: float
    duration: float
    embedding: np.ndarray


@dataclass
class ReclusterStats:
    applied: bool = False
    mode: str = ""
    reason: str = ""
    k: int = 0
    identities_before: int = 0
    identities_after: int = 0
    segments_total: int = 0
    segments_used: int = 0
    segments_skipped: int = 0
    unknown_assigned: int = 0
    conflicts_resolved: int = 0
    separation: float = 0.0
    inertia: float = 0.0
    silhouette: float = 0.0
    k_candidates: list[dict[str, Any]] = field(default_factory=list)
    consensus_merges: int = 0
    merge_threshold: float = 0.0
    merges: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "mode": self.mode,
            "reason": self.reason,
            "k": self.k,
            "identities_before": self.identities_before,
            "identities_after": self.identities_after,
            "segments_total": self.segments_total,
            "segments_used": self.segments_used,
            "segments_skipped": self.segments_skipped,
            "unknown_assigned": self.unknown_assigned,
            "conflicts_resolved": self.conflicts_resolved,
            "separation": round(self.separation, 4),
            "inertia": round(self.inertia, 2),
            "silhouette": round(self.silhouette, 4),
            "k_candidates": self.k_candidates,
            "consensus_merges": self.consensus_merges,
            "merge_threshold": round(self.merge_threshold, 3),
            "merges": self.merges,
            "duration_s": round(self.duration_s, 3),
        }


@dataclass
class _Cluster:
    key: Any
    members: set[Any]
    centroid: np.ndarray
    weight: float
    count: int


def unit(vector: Optional[np.ndarray]) -> Optional[np.ndarray]:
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


def load_wav_16k(path: str | Path, target_rate: int = 16000) -> np.ndarray:
    """Read a PCM16 WAV as mono float32 at *target_rate*.

    The service records 16 kHz mono PCM16 already; the linear resample is only
    a defensive fallback for manually supplied files.
    """
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    if width != 2:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != target_rate and audio.size:
        ratio = target_rate / float(rate)
        target = max(1, int(round(audio.size * ratio)))
        source_times = np.arange(audio.size, dtype=np.float64) / float(rate)
        target_times = np.arange(target, dtype=np.float64) / float(target_rate)
        audio = np.interp(target_times, source_times, audio).astype(np.float32)
    return audio


def slice_samples(
    audio: np.ndarray,
    start: float,
    end: float,
    sample_rate: int = 16000,
    max_seconds: float = 30.0,
) -> Optional[np.ndarray]:
    start_index = max(0, int(math.floor(start * sample_rate)))
    end_index = min(audio.size, int(math.ceil(end * sample_rate)))
    if end_index - start_index < int(0.2 * sample_rate):
        return None
    cap = int(max_seconds * sample_rate)
    if end_index - start_index > cap:
        end_index = start_index + cap
    return audio[start_index:end_index]


def _group_vectors(vectors: Iterable[SegmentVector]) -> dict[Any, list[SegmentVector]]:
    groups: dict[Any, list[SegmentVector]] = {}
    for vector in vectors:
        if vector.speaker is None:
            continue
        groups.setdefault(vector.speaker, []).append(vector)
    return groups


def _centroid(vectors: list[SegmentVector]) -> tuple[np.ndarray, float, int]:
    weight = sum(vector.duration for vector in vectors)
    if weight <= 0:
        weight = float(len(vectors))
    total = np.zeros_like(vectors[0].embedding, dtype=np.float64)
    for vector in vectors:
        total += vector.embedding.astype(np.float64) * vector.duration
    centroid = unit(total)
    if centroid is None:
        centroid = vectors[0].embedding
    return centroid, float(weight), len(vectors)


def _overlap(left: SegmentVector, right: SegmentVector) -> float:
    return min(left.end, right.end) - max(left.start, right.start)


def _cannot_link_pairs(
    vectors: list[SegmentVector], overlap_s: float
) -> set[frozenset]:
    """Pairs of identities that have concurrent speech and cannot be merged."""
    constraints: set[frozenset] = set()
    for index, left in enumerate(vectors):
        if left.speaker is None:
            continue
        for right in vectors[index + 1 :]:
            if right.speaker is None or right.speaker == left.speaker:
                continue
            if _overlap(left, right) >= overlap_s:
                constraints.add(frozenset((left.speaker, right.speaker)))
    return constraints


def _cluster_conflicts(left: _Cluster, right: _Cluster, constraints: set[frozenset]) -> bool:
    for first in left.members:
        for second in right.members:
            if frozenset((first, second)) in constraints:
                return True
    return False


def _canonical_order(key: Any) -> tuple:
    text = str(key)
    digits = "".join(ch for ch in text if ch.isdigit())
    return (int(digits) if digits else 1 << 30, text)


def merge_identity_vectors(
    vectors: list[SegmentVector], config: Optional[ReclusterConfig] = None
) -> tuple[dict[Any, Any], ReclusterStats]:
    """Merge identity centroids under cannot-link constraints.

    Returns a mapping old identity -> canonical identity and statistics. Every
    input identity appears in the mapping (unmerged identities map to
    themselves).
    """
    cfg = config or ReclusterConfig()
    stats = ReclusterStats(merge_threshold=cfg.merge_threshold)
    groups = _group_vectors(vectors)
    stats.identities_before = len(groups)
    if len(groups) < 2:
        stats.identities_after = len(groups)
        stats.reason = "fewer than two identities"
        return {key: key for key in groups}, stats

    constraints = _cannot_link_pairs(vectors, cfg.cannot_link_overlap_s)
    clusters: dict[Any, _Cluster] = {}
    for key, members in groups.items():
        centroid, weight, count = _centroid(members)
        clusters[key] = _Cluster(
            key=key,
            members={key},
            centroid=centroid,
            weight=weight,
            count=count,
        )

    while True:
        keys = sorted(clusters, key=_canonical_order)
        best: Optional[tuple[float, Any, Any]] = None
        for index, left_key in enumerate(keys):
            left = clusters[left_key]
            for right_key in keys[index + 1 :]:
                right = clusters[right_key]
                if _cluster_conflicts(left, right, constraints):
                    continue
                threshold = cfg.merge_threshold
                if min(left.weight, right.weight) < cfg.min_identity_speech_s:
                    threshold += cfg.short_identity_bonus
                similarity = _cosine(left.centroid, right.centroid)
                if similarity < threshold:
                    continue
                if best is None or similarity > best[0]:
                    best = (similarity, left_key, right_key)
        if best is None:
            break

        similarity, left_key, right_key = best
        left = clusters[left_key]
        right = clusters[right_key]
        # Keep the identity with more evidence so UI colours remain stable for
        # the dominant speaker; break ties by the lower numeric id.
        if right.weight > left.weight or (
            right.weight == left.weight
            and _canonical_order(right.key) < _canonical_order(left.key)
        ):
            keep, drop = right, left
        else:
            keep, drop = left, right
        total = keep.weight + drop.weight
        merged_vector = (
            keep.centroid.astype(np.float64) * keep.weight
            + drop.centroid.astype(np.float64) * drop.weight
        )
        centroid = unit(merged_vector)
        if centroid is None:
            centroid = keep.centroid
        clusters[keep.key] = _Cluster(
            key=keep.key,
            members=keep.members | drop.members,
            centroid=centroid,
            weight=total,
            count=keep.count + drop.count,
        )
        del clusters[drop.key]
        stats.merges.append(
            {
                "from": str(drop.key),
                "into": str(keep.key),
                "similarity": round(similarity, 3),
                "from_speech_s": round(drop.weight, 1),
                "into_speech_s": round(keep.weight, 1),
            }
        )

    mapping: dict[Any, Any] = {}
    for cluster in clusters.values():
        for member in cluster.members:
            mapping[member] = cluster.key
    for group_key in groups:
        mapping.setdefault(group_key, group_key)
    stats.identities_after = len(set(mapping.values()))
    stats.applied = stats.identities_after < stats.identities_before
    stats.reason = (
        "merged" if stats.identities_after < stats.identities_before else "no merge"
    )
    return mapping, stats


def _kmeans(
    matrix: np.ndarray, k: int, seed: int, max_iterations: int
) -> tuple[np.ndarray, np.ndarray]:
    """Standard k-means++ (Euclidean) on unit vectors.

    Euclidean k-means was substantially better than spherical k-means on long
    meetings: normalized centroids produced imbalanced clusters (one 74-segment
    cluster) while the standard mean/variance objective produced the balanced
    ~30-segment clusters the benchmark expects.
    """
    rng = np.random.default_rng(seed)
    count = len(matrix)
    # Greedy k-means++ (as in sklearn): sample several candidates per step and
    # keep the one that reduces the remaining potential the most. The naive
    # single-candidate variant landed in poor local optima on long meetings.
    first = int(rng.integers(0, count))
    chosen = [first]
    closest = np.sum((matrix - matrix[first]) ** 2, axis=1)
    potential = float(closest.sum())
    local_trials = 2 + int(math.log(max(k, 2)))
    while len(chosen) < k:
        random_values = rng.random(local_trials) * potential
        candidates = np.searchsorted(np.cumsum(closest), random_values)
        candidates = np.clip(candidates, 0, count - 1).astype(int)
        candidate_points = matrix[candidates]
        distances = np.sum(
            (matrix[:, None, :] - candidate_points[None, :, :]) ** 2, axis=2
        )
        distances = np.minimum(closest[:, None], distances)
        potentials = distances.sum(axis=0)
        best = int(np.argmin(potentials))
        chosen.append(int(candidates[best]))
        closest = distances[:, best]
        potential = float(potentials[best])
    centers = np.stack([matrix[index] for index in chosen]).astype(np.float64)
    labels = np.full(count, -1, dtype=int)
    for _ in range(max_iterations):
        # ||x-c||^2 = ||x||^2 - 2<x,c> + ||c||^2; ||x||^2 is constant.
        scores = 2.0 * (matrix @ centers.T) - np.sum(centers**2, axis=1)[None, :]
        new_labels = np.argmax(scores, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cluster in range(k):
            members = matrix[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
            else:
                # Re-seed an empty cluster with the worst-represented point.
                distances = np.sum(
                    (matrix - centers[labels]) ** 2, axis=1
                )
                centers[cluster] = matrix[int(np.argmax(distances))]
    scores = 2.0 * (matrix @ centers.T) - np.sum(centers**2, axis=1)[None, :]
    return np.argmax(scores, axis=1), centers


def _unit_centers(centers: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-8, 1.0, norms)
    return centers / norms


def _separation_score(
    matrix: np.ndarray, labels: np.ndarray, centers: np.ndarray
) -> float:
    similarity = matrix @ _unit_centers(centers).T
    own = similarity[np.arange(len(matrix)), labels]
    other = similarity.copy()
    other[np.arange(len(matrix)), labels] = -np.inf
    best_other = other.max(axis=1)
    return float(np.mean(own - best_other))


def _cluster_kmeans(
    vectors: list[SegmentVector], k: int, config: ReclusterConfig
) -> tuple[np.ndarray, np.ndarray, float, float]:
    matrix = np.stack([vector.embedding for vector in vectors])
    best = None
    for seed in range(max(1, config.kmeans_restarts)):
        labels, centers = _kmeans(
            matrix, k, seed=seed, max_iterations=config.kmeans_max_iterations
        )
        if len(set(int(label) for label in labels)) < 2:
            continue
        inertia = float(np.sum((matrix - centers[labels]) ** 2))
        if best is None or inertia < best[0]:
            score = _separation_score(matrix, labels, centers)
            best = (inertia, labels, centers, score)
    if best is None:
        labels, centers = _kmeans(
            matrix, k, seed=0, max_iterations=config.kmeans_max_iterations
        )
        return labels, centers, 0.0, 0.0
    return best[1], best[2], best[3], best[0]


def _cosine_distance_matrix(matrix: np.ndarray) -> np.ndarray:
    similarity = np.clip(matrix @ matrix.T, -1.0, 1.0)
    return 1.0 - similarity


def _silhouette(labels: np.ndarray, distances: np.ndarray) -> float:
    """Mean cosine silhouette; -1 when the partition has < 2 clusters."""
    unique = sorted({int(label) for label in labels})
    if len(unique) < 2:
        return -1.0
    onehot = np.zeros((len(labels), len(unique)), dtype=np.float64)
    for column, cluster in enumerate(unique):
        onehot[:, column] = labels == cluster
    sizes = onehot.sum(axis=0)
    sums = distances @ onehot
    own = np.array([unique.index(int(label)) for label in labels])
    rows = np.arange(len(labels))
    own_sums = sums[rows, own]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(sizes[own] > 1, own_sums / (sizes[own] - 1), 0.0)
    other = sums / np.maximum(sizes, 1)[None, :]
    other[rows, own] = np.inf
    b = other.min(axis=1)
    denominator = np.maximum(np.maximum(a, b), 1e-9)
    s = (b - a) / denominator
    s = np.where(np.isfinite(s), s, 0.0)
    return float(np.mean(s))


def _coassociation(partitions: list[np.ndarray], size: int) -> np.ndarray:
    """Fraction of partitions that put each segment pair in one cluster."""
    co = np.zeros((size, size), dtype=np.float64)
    for labels in partitions:
        co += (labels[:, None] == labels[None, :]).astype(np.float64)
    return co / max(1, len(partitions))


def _overlap_index_pairs(
    vectors: list[SegmentVector], min_overlap: float
) -> set[tuple[int, int]]:
    """Pairs of segment positions that overlap too much to share a speaker."""
    pairs: set[tuple[int, int]] = set()
    for i, left in enumerate(vectors):
        for j in range(i + 1, len(vectors)):
            right = vectors[j]
            overlap = min(left.end, right.end) - max(left.start, right.start)
            if overlap > min_overlap:
                pairs.add((i, j))
    return pairs


def _partition_consensus_merge(
    labels: np.ndarray,
    co: np.ndarray,
    pairs: set[tuple[int, int]],
    threshold: float,
) -> tuple[np.ndarray, int]:
    """Greedily merge clusters whose segments co-occur across partitions."""
    clusters: dict[int, list[int]] = {}
    for cluster in sorted({int(label) for label in labels}):
        clusters[cluster] = list(np.where(labels == cluster)[0])
    conflicts: set[frozenset[int]] = {frozenset(pair) for pair in pairs}
    merges = 0
    while True:
        keys = sorted(clusters)
        best = None
        for i, left_key in enumerate(keys):
            for right_key in keys[i + 1:]:
                left = clusters[left_key]
                right = clusters[right_key]
                score = float(co[np.ix_(left, right)].mean())
                if score < threshold:
                    continue
                if any(
                    frozenset((a, b)) in conflicts for a in left for b in right
                ):
                    continue
                if best is None or score > best[0]:
                    best = (score, left_key, right_key)
        if best is None:
            break
        _, left_key, right_key = best
        clusters[left_key].extend(clusters.pop(right_key))
        merges += 1
    out = np.empty(len(labels), dtype=int)
    for new_id, key in enumerate(sorted(clusters)):
        out[clusters[key]] = new_id
    return out, merges


def _cluster_partition(
    vectors: list[SegmentVector], config: ReclusterConfig
) -> dict[str, Any]:
    """TFAF-lite: silhouette-selected k plus cross-partition consensus merge."""
    matrix = np.stack([vector.embedding for vector in vectors])
    available = len(vectors)
    identities = len({vector.speaker for vector in vectors})
    expected = config.expected_speakers
    if expected is not None and 2 <= int(expected) <= config.kmeans_max_speakers:
        low = max(2, int(expected) - 1)
        high = min(config.kmeans_max_speakers, int(expected) + 1)
    else:
        # The live linker can over-split heavily, so allow the sweep to go
        # below the live identity count instead of only above it.
        low = max(2, identities // 2)
        extra = max(config.kmeans_extra, config.partition_k_extra)
        high = min(config.kmeans_max_speakers, identities + extra)
    high = max(low, min(high, available))
    distances = _cosine_distance_matrix(matrix)
    partitions: list[np.ndarray] = []
    candidates: list[dict[str, Any]] = []
    best = None
    for k in range(low, high + 1):
        labels, centers, separation, inertia = _cluster_kmeans(vectors, k, config)
        labels = labels.astype(int)
        score = _silhouette(labels, distances)
        partitions.append(labels)
        candidates.append(
            {
                "k": int(k),
                "silhouette": round(score, 4),
                "separation": round(separation, 4),
            }
        )
        if best is None or score > best["score"] + 1e-9:
            best = {
                "score": score,
                "labels": labels,
                "centers": centers,
                "inertia": inertia,
                "k": int(k),
            }
    if best is None:  # extremely defensive: no candidate ran
        labels, centers, separation, inertia = _cluster_kmeans(
            vectors, low, config
        )
        best = {
            "score": 0.0,
            "labels": labels.astype(int),
            "centers": centers,
            "inertia": inertia,
            "k": int(low),
        }
        partitions = [best["labels"]]
        candidates = [{"k": int(low), "silhouette": 0.0, "separation": separation}]
    labels = best["labels"]
    merges = 0
    if config.enforce_cannot_link and len(partitions) > 1:
        co = _coassociation(partitions, len(vectors))
        pairs = _overlap_index_pairs(vectors, config.cannot_link_overlap_s)
        labels, merges = _partition_consensus_merge(
            labels, co, pairs, config.partition_consensus
        )
    return {
        "labels": labels,
        "centers": best["centers"],
        "silhouette": best["score"],
        "inertia": best["inertia"],
        "k": best["k"],
        "candidates": candidates,
        "consensus_merges": merges,
    }


def _resolve_conflicts(
    vectors: list[SegmentVector],
    labels: np.ndarray,
    centers: np.ndarray,
    overlap_s: float,
    max_passes: int = 10,
) -> tuple[np.ndarray, int]:
    """Move a segment out of a cluster that contains a concurrent speaker."""
    matrix = np.stack([vector.embedding for vector in vectors])
    labels = labels.copy()
    resolved = 0
    for _ in range(max_passes):
        changed = False
        members: dict[int, list[int]] = {}
        for index, label in enumerate(labels):
            members.setdefault(int(label), []).append(index)
        for label in list(members):
            group = members[label]
            pair = None
            for first_index in range(len(group)):
                for second_index in range(first_index + 1, len(group)):
                    first = group[first_index]
                    second = group[second_index]
                    if _overlap(vectors[first], vectors[second]) >= overlap_s:
                        pair = (first, second)
                        break
                if pair:
                    break
            if pair is None:
                continue
            first, second = pair
            move = (
                first
                if vectors[first].duration <= vectors[second].duration
                else second
            )
            scores = matrix[move] @ _unit_centers(centers).T
            for candidate in np.argsort(-scores):
                candidate = int(candidate)
                if candidate == label:
                    continue
                if all(
                    _overlap(vectors[move], vectors[other]) < overlap_s
                    for other in members.get(candidate, [])
                ):
                    labels[move] = candidate
                    resolved += 1
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return labels, resolved


def _next_identity(used: set[Any]) -> int:
    numeric = [int(key) for key in used if isinstance(key, (int, np.integer))]
    candidate = max(numeric, default=0) + 1
    while candidate in used:
        candidate += 1
    return candidate


def _map_cluster_ids(
    vectors: list[SegmentVector], labels: np.ndarray
) -> dict[int, Any]:
    """Give each new cluster the dominant old identity, new ids for split-off parts."""
    by_cluster: dict[int, dict[Any, float]] = {}
    all_clusters = sorted({int(label) for label in labels})
    for index, vector in enumerate(vectors):
        if vector.speaker is None:
            continue
        cluster = int(labels[index])
        by_cluster.setdefault(cluster, {})
        by_cluster[cluster][vector.speaker] = (
            by_cluster[cluster].get(vector.speaker, 0.0) + vector.duration
        )
    used: set[Any] = set()
    mapping: dict[int, Any] = {}
    order = sorted(
        all_clusters,
        key=lambda cluster: -sum(by_cluster.get(cluster, {}).values()),
    )
    for cluster in order:
        counts = by_cluster.get(cluster, {})
        dominant = (
            max(counts.items(), key=lambda item: (item[1], -_canonical_order(item[0])[0]))[0]
            if counts
            else None
        )
        if dominant is not None and dominant not in used:
            mapping[cluster] = dominant
            used.add(dominant)
        else:
            new_id = _next_identity(used)
            mapping[cluster] = new_id
            used.add(new_id)
    return mapping


def _resolved_mode(config: ReclusterConfig, duration: float) -> str:
    mode = (config.mode or "auto").strip().lower()
    if mode in ("merge", "kmeans", "partition"):
        return mode
    return "kmeans" if duration >= config.kmeans_min_seconds else "merge"


def _use_kmeans(config: ReclusterConfig, duration: float) -> bool:
    return _resolved_mode(config, duration) != "merge"


def _choose_k(
    config: ReclusterConfig, identities: int, available: int
) -> int:
    expected = config.expected_speakers
    if expected is not None and 2 <= int(expected) <= config.kmeans_max_speakers:
        k = int(expected)
    else:
        k = max(2, identities + max(0, config.kmeans_extra))
    return max(2, min(int(k), config.kmeans_max_speakers, available))


def recluster_vectors(
    vectors: list[SegmentVector],
    config: Optional[ReclusterConfig] = None,
    duration: float = 0.0,
) -> tuple[dict[int, Any], ReclusterStats]:
    """Assign every embedded segment a global identity.

    Returns ``{segment_index: speaker}``. Merge mode maps through the old
    identity mapping; k-means mode assigns cluster ids, preserving the dominant
    old id of each cluster for colour/enrollment continuity.
    """
    cfg = config or ReclusterConfig()
    stats = ReclusterStats(merge_threshold=cfg.merge_threshold)
    groups = _group_vectors(vectors)
    stats.identities_before = len(groups)
    mode = _resolved_mode(cfg, duration)
    use_kmeans = mode != "merge"
    if not use_kmeans and len(groups) < 2:
        stats.mode = "merge"
        stats.identities_after = len(groups)
        stats.reason = "fewer than two identities"
        return {
            vector.index: vector.speaker
            for vector in vectors
            if vector.speaker is not None
        }, stats

    if mode == "partition" and len(vectors) >= cfg.min_segments:
        result = _cluster_partition(vectors, cfg)
        labels = result["labels"]
        centers = result["centers"]
        conflicts_resolved = 0
        if cfg.enforce_cannot_link:
            labels, conflicts_resolved = _resolve_conflicts(
                vectors, labels, centers, cfg.cannot_link_overlap_s
            )
        cluster_ids = _map_cluster_ids(vectors, labels)
        assignments = {
            vector.index: cluster_ids[int(labels[index])]
            for index, vector in enumerate(vectors)
        }
        stats.mode = "partition"
        stats.k = int(result["k"])
        stats.silhouette = float(result["silhouette"])
        stats.inertia = float(result["inertia"])
        stats.k_candidates = result["candidates"]
        stats.consensus_merges = int(result["consensus_merges"])
        stats.conflicts_resolved = conflicts_resolved
        stats.identities_after = len(set(assignments.values()))
        stats.applied = any(
            assignments[vector.index] != vector.speaker for vector in vectors
        ) or stats.identities_after != stats.identities_before
        stats.reason = (
            "partition consensus"
            if stats.applied
            else "partition kept the same assignment"
        )
        return assignments, stats

    if use_kmeans and len(vectors) >= cfg.min_segments:
        k = _choose_k(cfg, len(groups), len(vectors))
        labels, centers, separation, inertia = _cluster_kmeans(vectors, k, cfg)
        labels = labels.astype(int)
        conflicts_resolved = 0
        if cfg.enforce_cannot_link:
            labels, conflicts_resolved = _resolve_conflicts(
                vectors, labels, centers, cfg.cannot_link_overlap_s
            )
        cluster_ids = _map_cluster_ids(vectors, labels)
        assignments = {
            vector.index: cluster_ids[int(labels[index])]
            for index, vector in enumerate(vectors)
        }
        stats.mode = "kmeans"
        stats.k = int(k)
        stats.separation = separation
        stats.inertia = inertia
        stats.conflicts_resolved = conflicts_resolved
        stats.identities_after = len(set(assignments.values()))
        stats.applied = any(
            assignments[vector.index] != vector.speaker for vector in vectors
        ) or stats.identities_after != stats.identities_before
        stats.reason = (
            "global k-means"
            if stats.applied
            else "k-means kept the same assignment"
        )
        return assignments, stats

    mapping, merge_stats = merge_identity_vectors(vectors, cfg)
    assignments = {
        vector.index: mapping.get(vector.speaker, vector.speaker)
        for vector in vectors
    }
    stats.mode = "merge"
    stats.identities_after = merge_stats.identities_after
    stats.merges = merge_stats.merges
    stats.applied = merge_stats.applied
    stats.reason = merge_stats.reason
    return assignments, stats


def _copy_segments(segments: list[dict]) -> list[dict]:
    return [dict(segment) for segment in segments]


def _final_centroids(
    vectors: list[SegmentVector], assignments: dict[int, Any]
) -> dict[Any, tuple[np.ndarray, float]]:
    grouped: dict[Any, list[SegmentVector]] = {}
    for vector in vectors:
        identity = assignments.get(vector.index, vector.speaker)
        if identity is None:
            continue
        grouped.setdefault(identity, []).append(vector)
    centroids: dict[Any, tuple[np.ndarray, float]] = {}
    for identity, members in grouped.items():
        centroid, weight, _ = _centroid(members)
        centroids[identity] = (centroid, weight)
    return centroids


def _assign_unknown(
    segments: list[dict],
    vectors: dict[int, SegmentVector],
    centroids: dict[Any, tuple[np.ndarray, float]],
    config: ReclusterConfig,
) -> int:
    """Assign explicit unknowns only when the voice match is unambiguous."""
    assigned = 0
    for index, segment in enumerate(segments):
        if segment.get("speaker") is not None:
            continue
        vector = vectors.get(index)
        if vector is None:
            continue
        best_identity = None
        best_score = -1.0
        for identity, (centroid, _) in centroids.items():
            score = _cosine(vector.embedding, centroid)
            if score > best_score:
                best_identity, best_score = identity, score
        if best_identity is None or best_score < config.assign_threshold:
            continue
        conflict = False
        for other in segments:
            if other is segment or other.get("speaker") != best_identity:
                continue
            overlap = min(vector.end, float(other.get("end", 0.0))) - max(
                vector.start, float(other.get("start", 0.0))
            )
            if overlap >= config.cannot_link_overlap_s:
                conflict = True
                break
        if conflict:
            continue
        segment["speaker"] = best_identity
        assigned += 1
    return assigned


async def recluster_segments(
    audio_path: str | Path,
    segments: list[dict],
    embed: Callable[[np.ndarray], Optional[np.ndarray] | Awaitable[Optional[np.ndarray]]],
    config: Optional[ReclusterConfig] = None,
) -> tuple[list[dict], ReclusterStats]:
    """Re-embed each diarization segment and assign global identities.

    *embed* may be sync or async; it receives 16 kHz mono float32 samples and
    returns an embedding vector. Failures are skipped, never fatal.
    """
    cfg = config or ReclusterConfig()
    stats = ReclusterStats(
        segments_total=len(segments), merge_threshold=cfg.merge_threshold
    )
    if len(segments) < cfg.min_segments:
        stats.reason = "too few segments"
        return _copy_segments(segments), stats

    audio = load_wav_16k(audio_path)
    stats.duration_s = audio.size / 16000.0
    vectors: list[SegmentVector] = []
    by_index: dict[int, SegmentVector] = {}
    for index, segment in enumerate(segments):
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        if end <= start or end - start < cfg.min_segment_s:
            stats.segments_skipped += 1
            continue
        if segment.get("speaker") is None and not cfg.assign_unknown:
            stats.segments_skipped += 1
            continue
        samples = slice_samples(audio, start, end, max_seconds=cfg.max_segment_s)
        if samples is None:
            stats.segments_skipped += 1
            continue
        try:
            embedding = embed(samples)
            if inspect.isawaitable(embedding):
                embedding = await embedding
        except Exception:  # noqa: BLE001 - one bad segment must not stop the pass
            embedding = None
        normalized = unit(embedding)
        if normalized is None:
            stats.segments_skipped += 1
            continue
        vector = SegmentVector(
            index=index,
            speaker=segment.get("speaker"),
            start=start,
            end=end,
            duration=end - start,
            embedding=normalized,
        )
        vectors.append(vector)
        by_index[index] = vector
        stats.segments_used += 1

    if len(vectors) < cfg.min_segments:
        stats.reason = "too few usable segments"
        return _copy_segments(segments), stats

    assignments, vector_stats = recluster_vectors(vectors, cfg, stats.duration_s)
    stats.mode = vector_stats.mode
    stats.k = vector_stats.k
    stats.separation = vector_stats.separation
    stats.inertia = vector_stats.inertia
    stats.silhouette = vector_stats.silhouette
    stats.k_candidates = vector_stats.k_candidates
    stats.consensus_merges = vector_stats.consensus_merges
    stats.conflicts_resolved = vector_stats.conflicts_resolved
    stats.identities_before = vector_stats.identities_before
    stats.identities_after = vector_stats.identities_after
    stats.merges = vector_stats.merges
    stats.reason = vector_stats.reason

    output = _copy_segments(segments)
    for vector in vectors:
        new_speaker = assignments.get(vector.index, vector.speaker)
        segment = output[vector.index]
        if new_speaker != segment.get("speaker"):
            segment["speaker"] = new_speaker
            # The enrollment name belonged to the old identity; a split-off
            # cluster must not inherit it.
            segment.pop("speaker_name", None)

    if cfg.assign_unknown:
        stats.unknown_assigned = _assign_unknown(
            output, by_index, _final_centroids(vectors, assignments), cfg
        )

    stats.applied = vector_stats.applied or stats.unknown_assigned > 0
    return output, stats
