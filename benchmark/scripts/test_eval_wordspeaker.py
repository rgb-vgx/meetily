#!/usr/bin/env python3
"""Unit tests for the cpWER/tcpWER/SCA metrics used in the benchmark."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_wordspeaker import (  # noqa: E402
    cpwer,
    edit_distance,
    speaker_count_metrics,
    tokenize,
    windowed_cpwer,
)


def brute_force_cpwer(ref, hyp):
    """Independent reference: enumerate injections from hyp to ref speakers."""
    ref_speakers = sorted(ref)
    hyp_speakers = sorted(hyp)
    best = None
    # Every hyp speaker either maps to a distinct ref speaker or is unmatched.
    for size in range(0, min(len(ref_speakers), len(hyp_speakers)) + 1):
        for ref_choice in itertools.permutations(ref_speakers, size):
            for hyp_choice in itertools.permutations(hyp_speakers, size):
                errors = 0
                used_ref = set(ref_choice)
                used_hyp = set(hyp_choice)
                for ref_speaker, hyp_speaker in zip(ref_choice, hyp_choice):
                    errors += edit_distance(ref[ref_speaker], hyp[hyp_speaker])
                for ref_speaker in ref_speakers:
                    if ref_speaker not in used_ref:
                        errors += len(ref[ref_speaker])
                for hyp_speaker in hyp_speakers:
                    if hyp_speaker not in used_hyp:
                        errors += len(hyp[hyp_speaker])
                best = errors if best is None else min(best, errors)
    return best


class EditDistanceTests(unittest.TestCase):
    def test_basic_cases(self):
        self.assertEqual(edit_distance([], []), 0)
        self.assertEqual(edit_distance(["a"], []), 1)
        self.assertEqual(edit_distance([], ["a", "b"]), 2)
        self.assertEqual(edit_distance(["a", "b", "c"], ["a", "x", "c"]), 1)
        self.assertEqual(edit_distance(["a", "b"], ["b", "a"]), 2)

    def test_tokenize_strips_punctuation_and_case(self):
        self.assertEqual(tokenize("Xin chào, mọi người!"), ["xin", "chào", "mọi", "người"])


class CpwerTests(unittest.TestCase):
    def test_perfect_match_is_zero(self):
        ref = {"A": ["xin", "chào"], "B": ["tạm", "biệt"]}
        self.assertEqual(cpwer(ref, {"B": ["tạm", "biệt"], "A": ["xin", "chào"]})["errors"], 0)

    def test_permutation_finds_the_best_mapping(self):
        ref = {"A": ["xin", "chào"], "B": ["tạm", "biệt"]}
        result = cpwer(ref, {"X": ["tạm", "biệt"], "Y": ["xin", "chào"]})
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["mapping"], {"A": "Y", "B": "X"})

    def test_missing_and_extra_speakers_are_counted(self):
        ref = {"A": ["a", "b"], "B": ["c", "d"]}
        result = cpwer(ref, {"A": ["a", "b"], "Z": ["c", "d"], "Q": ["x"]})
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["ref_tokens"], 4)

    def test_matches_brute_force_on_small_inputs(self):
        cases = [
            ({"A": ["a"]}, {"A": ["a"], "B": ["b"]}),
            ({"A": ["a", "b"], "B": ["c"]}, {"X": ["c"], "Y": ["a", "b"]}),
            ({"A": ["a"], "B": ["b"], "C": ["c"]}, {"X": ["c", "a"]}),
            ({"A": ["a", "b", "c"]}, {"X": ["a", "c"], "Y": ["b"]}),
            ({"A": ["a"]}, {}),
        ]
        for ref, hyp in cases:
            with self.subTest(ref=ref, hyp=hyp):
                self.assertEqual(cpwer(ref, hyp)["errors"], brute_force_cpwer(ref, hyp))


class WindowedCpwerTests(unittest.TestCase):
    def _words(self, spec):
        return [
            {"word": word, "start": start, "end": start + 0.5, "speaker": speaker}
            for speaker, word, start in spec
        ]

    def test_split_identity_penalised_within_window(self):
        ref = self._words([("A", "a", 0.0), ("A", "b", 1.0)])
        # One reference speaker split into two identities inside the window;
        # no single permutation can join them, so the split costs a
        # substitution plus an insertion.
        hyp = self._words([("X", "a", 0.0), ("Y", "b", 1.0)])
        result = windowed_cpwer(ref, hyp, 30.0)
        self.assertEqual(result["errors"], 2)

    def test_permutation_allowed_per_window(self):
        ref = self._words([("A", "a", 0.0), ("A", "b", 40.0)])
        hyp = self._words([("X", "a", 0.0), ("Y", "b", 40.0)])
        result = windowed_cpwer(ref, hyp, 30.0)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["windows"], 2)


class SpeakerCountTests(unittest.TestCase):
    def test_sca_and_mae(self):
        metrics = speaker_count_metrics([(10, 10), (5, 6), (8, 8), (3, 5)])
        self.assertAlmostEqual(metrics["sca"], 0.5)
        self.assertAlmostEqual(metrics["mae"], (0 + 1 + 0 + 2) / 4)


if __name__ == "__main__":
    unittest.main()
