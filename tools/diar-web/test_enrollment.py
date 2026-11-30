#!/usr/bin/env python3
"""Unit tests for multi-sample enrollment scoring and AS-Norm."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from enrollment import EnrollmentStore  # noqa: E402


def unit(values) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class EnrollmentStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / "enrollments.json")
        self.store = EnrollmentStore(self.path)

    def tearDown(self):
        self.directory.cleanup()

    def test_top_two_samples_are_averaged(self):
        self.store.add("an", unit([1.0, 0.0, 0.0]))
        self.store.add("an", unit([0.0, 1.0, 0.0]))
        name, score = self.store.match(unit([1.0, 0.0, 0.0]), threshold=0.0)
        self.assertEqual(name, "an")
        self.assertAlmostEqual(score, 0.5)

    def test_single_sample_keeps_the_old_behaviour(self):
        self.store.add("binh", unit([1.0, 0.0, 0.0]))
        _, score = self.store.match(unit([1.0, 0.0, 0.0]), threshold=0.0)
        self.assertAlmostEqual(score, 1.0)

    def test_threshold_and_margin_still_apply(self):
        self.store.add("an", unit([1.0, 0.0, 0.0]))
        self.store.add("binh", unit([0.6, 0.8, 0.0]))
        name, _ = self.store.match(unit([1.0, 0.0, 0.0]), threshold=0.9, margin=0.5)
        self.assertIsNone(name)
        name, _ = self.store.match(unit([1.0, 0.0, 0.0]), threshold=0.9, margin=0.1)
        self.assertEqual(name, "an")

    def test_round_trip_persists_vectors(self):
        self.store.add("chi", unit([0.0, 0.0, 1.0]))
        reloaded = EnrollmentStore(self.path)
        self.assertEqual(reloaded.names(), ["chi"])
        payload = json.loads(Path(self.path).read_text(encoding="utf-8"))
        self.assertIn("chi", payload["speakers"])

    def test_asnorm_normalises_with_a_session_cohort(self):
        self.store.add("an", unit([1.0, 0.0, 0.0]))
        self.store.add("binh", unit([0.0, 1.0, 0.0]))
        test = unit([0.9, 0.2, 0.0])
        cohort = [
            unit([0.2, 0.9, 0.1]),
            unit([0.1, 0.2, 0.9]),
            unit([0.3, 0.3, 0.3]),
            unit([0.5, 0.4, 0.1]),
        ]
        raw = dict((name, score) for score, name in self.store.asnorm_scores(test))
        norm = dict(
            (name, score)
            for score, name in self.store.asnorm_scores(test, cohort)
        )
        self.assertIn("an", raw)
        # AS-Norm rescales the score against the cohort distribution.
        self.assertNotAlmostEqual(raw["an"], norm["an"], places=2)
        name, _ = self.store.match(
            test,
            asnorm=True,
            cohort=cohort,
            asnorm_threshold=norm["an"] - 0.01,
        )
        self.assertEqual(name, "an")

    def test_asnorm_falls_back_without_enough_cohort(self):
        self.store.add("an", unit([1.0, 0.0, 0.0]))
        scores = self.store.asnorm_scores(unit([1.0, 0.0, 0.0]), [unit([0.0, 1.0, 0.0])])
        self.assertAlmostEqual(scores[0][0], 1.0)


if __name__ == "__main__":
    unittest.main()
