#!/usr/bin/env python3
"""Unit tests for live HTTP speaker turns."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

import server  # noqa: E402
from server import (  # noqa: E402
    _merge_live_turns,
    _parse_rttm_segments,
    _should_use_msdd,
    _speaker_turns_from_words,
)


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

    def test_same_live_id_replaces_stale_turn(self):
        state = {
            "diar": [
                {"start": 1.0, "end": 3.0, "speaker": 1, "live_id": "http-0"},
            ]
        }
        added = _merge_live_turns(
            state,
            [{"start": 1.0, "end": 3.0, "speaker": 2, "live_id": "http-0"}],
        )
        self.assertEqual(len(added), 1)
        self.assertEqual(len(state["diar"]), 1)
        self.assertEqual(state["diar"][0]["speaker"], 2)


class MsddPolicyTests(unittest.TestCase):
    def _policy(self, mode="auto", always=False, min_speakers=8, min_seconds=600):
        return (
            patch.object(server, "REFINE_DIARIZER", mode),
            patch.object(server, "MSDD_AUTO_ALWAYS", always),
            patch.object(server, "MSDD_AUTO_MIN_SPEAKERS", min_speakers),
            patch.object(server, "MSDD_AUTO_MIN_SECONDS", min_seconds),
        )

    def test_auto_uses_msdd_for_more_than_eight_speakers(self):
        p1, p2, p3, p4 = self._policy()
        with p1, p2, p3, p4:
            self.assertTrue(_should_use_msdd(10, 60.0))
            self.assertFalse(_should_use_msdd(5, 60.0))

    def test_auto_uses_msdd_for_long_sessions(self):
        p1, p2, p3, p4 = self._policy()
        with p1, p2, p3, p4:
            self.assertTrue(_should_use_msdd(None, 900.0))
            self.assertTrue(_should_use_msdd(5, 900.0))
            self.assertFalse(_should_use_msdd(None, 300.0))

    def test_always_and_explicit_modes(self):
        p1, p2, p3, p4 = self._policy(always=True)
        with p1, p2, p3, p4:
            self.assertTrue(_should_use_msdd(3, 30.0))
        p1, p2, p3, p4 = self._policy(mode="msdd")
        with p1, p2, p3, p4:
            self.assertTrue(_should_use_msdd(3, 30.0))
        p1, p2, p3, p4 = self._policy(mode="http")
        with p1, p2, p3, p4:
            self.assertFalse(_should_use_msdd(10, 900.0))


class RttmParseTests(unittest.TestCase):
    def test_maps_labels_to_integer_ids_in_sorted_order(self):
        rttm = (
            "SPEAKER rec 1 2.000 1.500 <NA> <NA> spk_b <NA> <NA>\n"
            "SPEAKER rec 1 0.000 1.000 <NA> <NA> spk_a <NA> <NA>\n"
            "SPEAKER rec 1 4.000 0.000 <NA> <NA> spk_b <NA> <NA>\n"
        )
        segments = _parse_rttm_segments(rttm)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0]["speaker"], 1)
        self.assertEqual(segments[1]["speaker"], 2)
        self.assertAlmostEqual(segments[0]["start"], 0.0)
        self.assertAlmostEqual(segments[1]["end"], 3.5)

    def test_ignores_non_speaker_and_short_lines(self):
        rttm = "SPKR-INFO rec 1 <NA> <NA> <NA> unknown spk <NA> <NA>\nSPEAKER x\n"
        self.assertEqual(_parse_rttm_segments(rttm), [])


if __name__ == "__main__":
    unittest.main()
