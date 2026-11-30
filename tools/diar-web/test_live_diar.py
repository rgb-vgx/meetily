#!/usr/bin/env python3
"""Unit tests for live HTTP speaker turns."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from server import _merge_live_turns, _speaker_turns_from_words  # noqa: E402


class SpeakerTurnTests(unittest.TestCase):
    def test_groups_consecutive_words_and_splits_on_speaker_change(self):
        words = [
            {"word": "a", "start": 0.0, "end": 0.3, "speaker": 1},
            {"word": "b", "start": 0.3, "end": 0.6, "speaker": 1},
            {"word": "c", "start": 0.7, "end": 1.0, "speaker": 2},
        ]
        turns = _speaker_turns_from_words(words)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["speaker"], 1)
        self.assertAlmostEqual(turns[0]["start"], 0.0)
        self.assertAlmostEqual(turns[0]["end"], 0.6)
        self.assertEqual(turns[1]["speaker"], 2)

    def test_long_gap_starts_a_new_turn_for_the_same_speaker(self):
        words = [
            {"word": "a", "start": 0.0, "end": 0.3, "speaker": 1},
            {"word": "b", "start": 2.0, "end": 2.3, "speaker": 1},
        ]
        turns = _speaker_turns_from_words(words, max_gap_s=0.5)
        self.assertEqual(len(turns), 2)

    def test_ignores_untagged_and_malformed_words(self):
        words = [
            {"word": "x", "start": 0.0, "end": 0.2, "speaker": 0},
            {"word": "y", "start": 1.0, "end": 1.0, "speaker": 1},
            {"word": "z", "start": "bad", "end": 2.0, "speaker": 1},
        ]
        self.assertEqual(_speaker_turns_from_words(words), [])


class MergeLiveTurnsTests(unittest.TestCase):
    def test_appends_unique_turns_and_sorts(self):
        state = {"diar": [{"start": 5.0, "end": 6.0, "speaker": 2}]}
        added = _merge_live_turns(
            state,
            [
                {"start": 0.0, "end": 1.0, "speaker": 1},
                {"start": 5.0, "end": 6.0, "speaker": 2},
            ],
        )
        self.assertEqual(len(added), 1)
        self.assertEqual([segment["speaker"] for segment in state["diar"]], [1, 2])

    def test_empty_input_is_a_noop(self):
        state = {"diar": []}
        self.assertEqual(_merge_live_turns(state, []), [])
        self.assertEqual(state["diar"], [])


if __name__ == "__main__":
    unittest.main()
