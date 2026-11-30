#!/usr/bin/env python3
"""Unit tests for clean embedding and fold-back linker behavior."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from speaker_linker import LinkerConfig, SpeakerLinker  # noqa: E402


async def _noop_embed(_samples):
    return None


class CleanSpanTests(unittest.TestCase):
    def test_picks_the_largest_non_overlapped_span(self):
        linker = SpeakerLinker(_noop_embed, LinkerConfig(clean_embedding=True))
        segment = {"start": 0.0, "end": 6.0, "_slot": 1}
        prepared = [
            segment,
            {"start": 2.0, "end": 5.0, "_slot": 2},
        ]
        start, end = linker._clean_span(segment, prepared)
        self.assertLessEqual(start, 2.0)
        self.assertGreaterEqual(end - start, 2.0)
        self.assertLessEqual(end, 2.0)

    def test_disabled_clean_embedding_returns_original(self):
        linker = SpeakerLinker(_noop_embed, LinkerConfig(clean_embedding=False))
        segment = {"start": 1.0, "end": 5.0, "_slot": 1}
        self.assertEqual(linker._clean_span(segment, [segment]), (1.0, 5.0))


class FoldBackTests(unittest.TestCase):
    def test_new_identity_waits_for_fold_back_duration(self):
        linker = SpeakerLinker(
            _noop_embed, LinkerConfig(new_speaker_s=15.0, clean_embedding=False)
        )
        linker.slot_identity[1] = 1
        linker.bank[1] = np.array([1.0, 0.0], dtype=np.float32)
        linker.bank_weights[1] = 20.0
        segment = {"start": 0.0, "end": 5.0, "_slot": 1}
        embedding = np.array([0.0, 1.0], dtype=np.float32)

        # 5 s + 5 s: still the current identity.
        self.assertEqual(linker._assign(1, embedding, segment, [], 5.0), 1)
        self.assertEqual(linker._assign(1, embedding, segment, [], 5.0), 1)
        # 15 s of disagreement: fold back a new identity.
        new_identity = linker._assign(1, embedding, segment, [], 5.0)
        self.assertNotEqual(new_identity, 1)
        self.assertEqual(linker.slot_identity[1], new_identity)


if __name__ == "__main__":
    unittest.main()
