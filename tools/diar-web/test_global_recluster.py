#!/usr/bin/env python3
"""Unit tests for constrained global speaker re-clustering."""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from global_recluster import (  # noqa: E402
    ReclusterConfig,
    SegmentVector,
    load_wav_16k,
    merge_identity_vectors,
    recluster_segments,
    recluster_vectors,
    slice_samples,
)


def vector(index: int, speaker, start: float, end: float, embedding) -> SegmentVector:
    values = np.asarray(embedding, dtype=np.float32)
    values = values / np.linalg.norm(values)
    return SegmentVector(
        index=index,
        speaker=speaker,
        start=start,
        end=end,
        duration=end - start,
        embedding=values,
    )


class MergeIdentityTests(unittest.TestCase):
    def test_merges_duplicate_identity_of_the_same_voice(self):
        direction = [1.0, 0.0, 0.0]
        other = [0.0, 1.0, 0.0]
        vectors = [
            vector(0, 3, 0.0, 5.0, direction),
            vector(1, 7, 6.0, 11.0, [0.99, 0.06, 0.0]),
            vector(2, 5, 12.0, 17.0, other),
        ]
        mapping, stats = merge_identity_vectors(vectors, ReclusterConfig(merge_threshold=0.65))
        self.assertEqual(mapping[7], 3)
        self.assertEqual(mapping[5], 5)
        self.assertEqual(stats.identities_before, 3)
        self.assertEqual(stats.identities_after, 2)
        self.assertTrue(stats.applied)

    def test_concurrent_voices_cannot_be_merged(self):
        direction = [1.0, 0.0, 0.0]
        vectors = [
            vector(0, 1, 0.0, 10.0, direction),
            # Same embedding, but overlaps identity 1 for 5 s.
            vector(1, 2, 5.0, 15.0, direction),
        ]
        mapping, stats = merge_identity_vectors(vectors, ReclusterConfig(merge_threshold=0.5))
        self.assertEqual(mapping[1], 1)
        self.assertEqual(mapping[2], 2)
        self.assertEqual(stats.identities_after, 2)
        self.assertFalse(stats.applied)

    def test_short_fragment_needs_the_stricter_threshold(self):
        base = np.array([1.0, 0.0], dtype=np.float32)
        fragment = np.array([0.70, np.sqrt(1 - 0.70**2)], dtype=np.float32)
        vectors = [
            vector(0, 1, 0.0, 10.0, base),
            vector(1, 9, 10.0, 11.0, fragment),
        ]
        # 0.70 >= 0.68 but the fragment has 1 s of speech (< 2 s), so the
        # effective threshold is 0.74 and the merge must be refused.
        mapping, _ = merge_identity_vectors(vectors, ReclusterConfig(merge_threshold=0.68))
        self.assertEqual(mapping[9], 9)

        closer = np.array([0.80, np.sqrt(1 - 0.80**2)], dtype=np.float32)
        vectors[1] = vector(1, 9, 10.0, 11.0, closer)
        mapping, _ = merge_identity_vectors(vectors, ReclusterConfig(merge_threshold=0.68))
        self.assertEqual(mapping[9], 1)

    def test_transitive_merge_keeps_the_heaviest_identity(self):
        base = np.array([1.0, 0.0], dtype=np.float32)
        slight = np.array([0.9, np.sqrt(1 - 0.9**2)], dtype=np.float32)
        vectors = [
            vector(0, 2, 0.0, 3.0, base),
            vector(1, 4, 4.0, 9.0, slight),
            vector(2, 6, 10.0, 16.0, base),
        ]
        mapping, stats = merge_identity_vectors(vectors, ReclusterConfig(merge_threshold=0.65))
        self.assertEqual(len(set(mapping.values())), 1)
        self.assertEqual(mapping[2], 6)  # heaviest identity remains canonical
        self.assertEqual(stats.identities_after, 1)


class KMeansModeTests(unittest.TestCase):
    @staticmethod
    def _three_voices():
        directions = (
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        )
        vectors = []
        index = 0
        for group, direction in enumerate(directions):
            for step in range(4):
                start = index * 3.0
                vectors.append(
                    vector(index, 1, start, start + 2.0, direction)
                )
                index += 1
        return vectors

    def test_kmeans_splits_one_merged_identity(self):
        vectors = self._three_voices()
        config = ReclusterConfig(
            mode="kmeans",
            expected_speakers=3,
            min_segments=2,
            kmeans_min_seconds=0,
            kmeans_restarts=4,
        )
        assignments, stats = recluster_vectors(vectors, config, duration=30.0)
        self.assertEqual(stats.mode, "kmeans")
        self.assertEqual(stats.k, 3)
        self.assertEqual(len(set(assignments.values())), 3)
        # Each group must be internally consistent (all four segments share
        # one identity) and the three groups must differ.
        groups = [assignments[index] for index in (0, 4, 8)]
        self.assertEqual(len(set(groups)), 3)
        for offset in range(3):
            assigned = {assignments[offset * 4 + step] for step in range(4)}
            self.assertEqual(len(assigned), 1)

    def test_auto_uses_merge_on_short_sessions(self):
        vectors = self._three_voices()
        config = ReclusterConfig(
            mode="auto",
            expected_speakers=3,
            min_segments=2,
            kmeans_min_seconds=900,
        )
        _, stats = recluster_vectors(vectors, config, duration=60.0)
        self.assertEqual(stats.mode, "merge")

    def test_expected_speakers_controls_k(self):
        vectors = self._three_voices()
        config = ReclusterConfig(
            mode="kmeans",
            expected_speakers=2,
            min_segments=2,
            kmeans_min_seconds=0,
            kmeans_restarts=4,
        )
        _, stats = recluster_vectors(vectors, config, duration=30.0)
        self.assertEqual(stats.mode, "kmeans")
        self.assertEqual(stats.k, 2)


class PartitionModeTests(unittest.TestCase):
    def _over_split_voices(self, seed=0):
        """Three voices, each split into two live identities."""
        rng = np.random.default_rng(seed)
        directions = (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        )
        vectors = []
        index = 0
        identity = 1
        for direction in directions:
            for _ in range(2):  # two over-split identities per voice
                for _ in range(3):
                    noisy = direction + rng.normal(0.0, 0.12, 3)
                    start = index * 3.0
                    vectors.append(
                        vector(index, identity, start, start + 2.0, noisy)
                    )
                    index += 1
                identity += 1
        return vectors

    def test_sweep_selects_the_true_voice_count(self):
        vectors = self._over_split_voices()
        config = ReclusterConfig(
            mode="partition",
            min_segments=2,
            kmeans_min_seconds=0,
            kmeans_restarts=8,
        )
        assignments, stats = recluster_vectors(vectors, config, duration=60.0)
        self.assertEqual(stats.mode, "partition")
        self.assertEqual(stats.k, 3)
        self.assertEqual(stats.identities_after, 3)
        for group in range(3):
            assigned = {
                assignments[group * 6 + step] for step in range(6)
            }
            self.assertEqual(len(assigned), 1)

    def test_concurrent_segments_cannot_share_a_cluster(self):
        rng = np.random.default_rng(2)
        base = np.array([1.0, 0.0, 0.0])
        plan = [
            (1, 0.0, 5.0),
            (2, 0.0, 5.0),
            (1, 10.0, 15.0),
            (2, 10.0, 15.0),
            (1, 20.0, 25.0),
            (2, 20.0, 25.0),
        ]
        vectors = [
            vector(index, speaker, start, end, base + rng.normal(0.0, 0.01, 3))
            for index, (speaker, start, end) in enumerate(plan)
        ]
        config = ReclusterConfig(
            mode="partition",
            min_segments=2,
            kmeans_min_seconds=0,
            kmeans_restarts=6,
        )
        assignments, _ = recluster_vectors(vectors, config, duration=30.0)
        for left in range(len(plan)):
            for right in range(left + 1, len(plan)):
                _, left_start, left_end = plan[left]
                _, right_start, right_end = plan[right]
                if min(left_end, right_end) - max(left_start, right_start) > 0.5:
                    self.assertNotEqual(assignments[left], assignments[right])

    def test_auto_keeps_using_kmeans(self):
        vectors = self._over_split_voices(seed=3)
        config = ReclusterConfig(
            mode="auto",
            min_segments=2,
            kmeans_min_seconds=0,
        )
        _, stats = recluster_vectors(vectors, config, duration=1200.0)
        self.assertEqual(stats.mode, "kmeans")


class UnknownAssignmentTests(unittest.TestCase):
    def test_assign_unknown_only_when_confident_and_not_concurrent(self):
        base = np.array([1.0, 0.0], dtype=np.float32)
        vectors = [
            vector(0, 1, 0.0, 5.0, base),
            vector(1, None, 6.0, 8.0, base),
            vector(2, None, 2.0, 4.0, base),  # concurrent with identity 1
        ]
        centroids = {1: (base, 5.0)}
        from global_recluster import _assign_unknown  # noqa: E402

        segments = [
            {"start": 0.0, "end": 5.0, "speaker": 1},
            {"start": 6.0, "end": 8.0, "speaker": None},
            {"start": 2.0, "end": 4.0, "speaker": None},
        ]
        by_index = {v.index: v for v in vectors}
        assigned = _assign_unknown(
            segments,
            by_index,
            centroids,
            ReclusterConfig(assign_unknown=True, assign_threshold=0.7),
        )
        self.assertEqual(assigned, 1)
        self.assertEqual(segments[1]["speaker"], 1)
        self.assertIsNone(segments[2]["speaker"])


class WavTests(unittest.TestCase):
    def test_load_and_slice_pcm16(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            samples = (np.sin(np.linspace(0, 20 * np.pi, 32000)) * 0.5).astype("<i2")
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(samples.tobytes())
            audio = load_wav_16k(path)
            self.assertEqual(audio.size, 32000)
            self.assertLess(float(np.max(np.abs(audio))), 0.6)
            chunk = slice_samples(audio, 0.5, 1.0)
            self.assertIsNotNone(chunk)
            self.assertEqual(chunk.size, 8000)
            self.assertIsNone(slice_samples(audio, 0.0, 0.1))

    def test_recluster_segments_end_to_end_with_fake_embedder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.wav"
            audio = np.zeros(16000 * 20, dtype="<i2")
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(audio.tobytes())
            segments = [
                {"start": 0.0, "end": 4.0, "speaker": 1},
                {"start": 5.0, "end": 9.0, "speaker": 8},
                {"start": 10.0, "end": 14.0, "speaker": 2},
                        ]
            base = np.array([1.0, 0.0], dtype=np.float32)

            async def embed(_samples):
                return base

            import asyncio

            output, stats = asyncio.run(
                recluster_segments(
                    path,
                    segments,
                    embed,
                    ReclusterConfig(merge_threshold=0.9, min_segments=2),
                )
            )
            self.assertEqual(stats.identities_before, 3)
            self.assertEqual(stats.identities_after, 1)
            self.assertEqual({segment["speaker"] for segment in output}, {1})
            self.assertTrue(stats.applied)


if __name__ == "__main__":
    unittest.main()
