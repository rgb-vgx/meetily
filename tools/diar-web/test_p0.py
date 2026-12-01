#!/usr/bin/env python3
"""P0 regression tests: word-level merge and speaker linking."""

from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from audio_ring import AudioRing  # noqa: E402
from server import (  # noqa: E402
    _apply_pyannote_correction,
    _strip_unknown,
    _f32_to_wav,
    _transcript_text,
    build_session_prompt,
    merge_speakers,
)
from enrollment import EnrollmentStore  # noqa: E402
from glossary import Glossary  # noqa: E402
from speaker_linker import LinkerConfig, SpeakerLinker  # noqa: E402
from wav_recorder import WavRecorder  # noqa: E402


class MergeTests(unittest.TestCase):
    def test_splits_one_asr_segment_at_speaker_change(self):
        state = {
            "diar": [
                {"start": 0.0, "end": 2.0, "speaker": 1},
                {"start": 2.0, "end": 4.0, "speaker": 2},
            ],
            "asr": [
                {
                    "id": 7,
                    "start": 0.0,
                    "end": 4.0,
                    "text": "xin chào tất cả",
                    "words": [
                        {"word": " xin", "start": 0.0, "end": 0.5, "probability": 0.9},
                        {"word": " chào", "start": 0.5, "end": 1.0, "probability": 0.9},
                        {"word": " tất", "start": 2.1, "end": 2.5, "probability": 0.8},
                        {"word": " cả", "start": 2.5, "end": 3.0, "probability": 0.8},
                    ],
                }
            ],
        }
        result = merge_speakers(state)
        self.assertEqual([entry["speaker"] for entry in result["asr"]], [1, 2])
        self.assertEqual([entry["text"] for entry in result["asr"]], ["xin chào", "tất cả"])
        self.assertEqual(result["asr"][0]["id"], "7.1")
        self.assertEqual(result["asr"][1]["id"], "7.2")

    def test_nearest_speaker_fallback(self):
        state = {
            "diar": [{"start": 0.0, "end": 1.0, "speaker": 3}],
            "asr": [
                {
                    "id": 1,
                    "start": 1.3,
                    "end": 1.8,
                    "text": "dạ",
                    "words": [{"word": " dạ", "start": 1.3, "end": 1.8, "probability": 0.7}],
                }
            ],
        }
        result = merge_speakers(state)
        self.assertEqual(result["asr"][0]["speaker"], 3)

    def test_falls_back_to_segment_level_without_words(self):
        state = {
            "diar": [{"start": 0.0, "end": 2.0, "speaker": 2}],
            "asr": [{"id": 1, "start": 0.0, "end": 2.0, "text": "hello"}],
        }
        result = merge_speakers(state)
        self.assertEqual(result["asr"][0]["speaker"], 2)
        self.assertEqual(result["asr"][0]["id"], 1)

    def test_merge_carries_enrolled_name(self):
        state = {
            "diar": [{"start": 0.0, "end": 2.0, "speaker": 1, "speaker_name": "Mai Anh"}],
            "asr": [
                {
                    "id": 1,
                    "start": 0.0,
                    "end": 2.0,
                    "text": "xin chào",
                    "words": [{"word": " xin", "start": 0.0, "end": 1.0, "probability": 0.9},
                              {"word": " chào", "start": 1.0, "end": 2.0, "probability": 0.9}],
                }
            ],
        }
        result = merge_speakers(state)
        self.assertEqual(result["asr"][0]["speaker_name"], "Mai Anh")
        self.assertIn("Mai Anh", _transcript_text(result["asr"]))

    def test_edge_word_is_not_forced_to_speaker(self):
        state = {
            "diar": [{"start": 0.0, "end": 0.5, "speaker": 1}],
            "asr": [{"id": 1, "start": 2.0, "end": 2.3, "text": "ừm",
                     "words": [{"word": " ừm", "start": 2.0, "end": 2.3, "probability": 0.8}]}],
        }
        result = merge_speakers(state)["asr"][0]
        self.assertIsNone(result["speaker"])
        self.assertTrue(result["speaker_ambiguous"])

    def test_overlap_word_is_marked_ambiguous(self):
        state = {
            "diar": [
                {"start": 0.0, "end": 2.0, "speaker": 1},
                {"start": 1.0, "end": 3.0, "speaker": 2},
            ],
            "asr": [{"id": 1, "start": 1.2, "end": 1.8, "text": "chồng tiếng",
                     "words": [{"word": " chồng", "start": 1.2, "end": 1.5, "probability": 0.8},
                               {"word": " tiếng", "start": 1.5, "end": 1.8, "probability": 0.8}]}],
        }
        result = merge_speakers(state)["asr"][0]
        self.assertIsNotNone(result["speaker"])
        self.assertTrue(result["speaker_ambiguous"])

    def test_low_confidence_overlap_word_is_left_unattributed(self):
        state = {
            "diar": [
                {"start": 0.0, "end": 2.0, "speaker": 1},
                {"start": 1.0, "end": 3.0, "speaker": 2},
            ],
            "asr": [{"id": 1, "start": 1.2, "end": 1.8, "text": "ừm",
                     "words": [{"word": " ừm", "start": 1.2, "end": 1.8,
                                "probability": 0.2}]}],
        }
        result = merge_speakers(state)["asr"][0]
        self.assertIsNone(result["speaker"])
        self.assertTrue(result["speaker_ambiguous"])

    def test_summary_skips_low_confidence_segments(self):
        entries = [
            {"start": 0.0, "end": 2.0, "text": "quyết định chốt", "speaker": 1},
            {"start": 2.0, "end": 2.3, "text": "text rác", "speaker": 2,
             "low_confidence": True},
        ]
        text = _transcript_text(entries)
        self.assertIn("quyết định chốt", text)
        self.assertNotIn("text rác", text)

    def test_summary_falls_back_when_everything_is_low_confidence(self):
        entries = [{"start": 0.0, "end": 2.0, "text": "chỉ có một câu",
                    "speaker": 1, "low_confidence": True}]
        text = _transcript_text(entries)
        self.assertIn("chỉ có một câu", text)
        self.assertIn("[low-confidence]", text)

    def test_keeps_low_confidence_flag(self):
        state = {
            "diar": [{"start": 0.0, "end": 1.0, "speaker": 1}],
            "asr": [
                {
                    "id": 1,
                    "start": 0.0,
                    "end": 1.0,
                    "text": "ừ",
                    "low_confidence": True,
                    "words": [{"word": " ừ", "start": 0.0, "end": 1.0, "probability": 0.2}],
                }
            ],
        }
        result = merge_speakers(state)
        self.assertTrue(result["asr"][0]["low_confidence"])


async def _identity_embed(samples: np.ndarray) -> np.ndarray:
    mean = float(np.mean(samples))
    if mean > 0.4:
        return np.asarray([1.0, 0.0], dtype=np.float32)
    return np.asarray([0.0, 1.0], dtype=np.float32)


def _tones(value: float, seconds: float) -> np.ndarray:
    return np.full(int(seconds * 16000), value, dtype=np.float32)


class EnrollmentTests(unittest.TestCase):
    def test_add_match_and_reload(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "enrollments.json"
            store = EnrollmentStore(str(path))
            self.assertTrue(store.add("Mai Anh", np.asarray([1.0, 0.0])))
            self.assertTrue(store.add("Thiện Minh", np.asarray([0.0, 1.0])))
            name, score = store.match(np.asarray([0.98, 0.02]))
            self.assertEqual(name, "Mai Anh")
            self.assertGreater(score, 0.9)
            reloaded = EnrollmentStore(str(path))
            self.assertEqual(reloaded.names(), ["Mai Anh", "Thiện Minh"])
            name, _ = reloaded.match(np.asarray([0.02, 0.98]))
            self.assertEqual(name, "Thiện Minh")

    def test_below_threshold_returns_none(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            store = EnrollmentStore(str(Path(tmp) / "enrollments.json"))
            store.add("Mai Anh", np.asarray([1.0, 0.0]))
            name, score = store.match(np.asarray([0.0, 1.0]))
            self.assertIsNone(name)
            self.assertLess(score, 0.55)


class ActivityGateTests(unittest.TestCase):
    DIAR = [{"start": 0.0, "end": 2.0, "speaker": 1}]

    def _drop(self, entries):
        from server import _drop_inactive_entries

        return _drop_inactive_entries(entries, self.DIAR, pad=0.5)

    def test_low_confidence_entry_far_from_speech_is_dropped(self):
        entries = [
            {"start": 0.5, "end": 1.5, "text": "trong turn", "low_confidence": False},
            {"start": 30.0, "end": 31.0, "text": "hallucination", "low_confidence": True},
        ]
        kept, dropped = self._drop(entries)
        self.assertEqual(dropped, 1)
        self.assertEqual([entry["text"] for entry in kept], ["trong turn"])

    def test_confident_text_is_never_dropped(self):
        entries = [
            {"start": 30.0, "end": 31.0, "text": "diar bỏ sót", "low_confidence": False},
        ]
        kept, dropped = self._drop(entries)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(kept), 1)

    def test_padding_keeps_entries_next_to_a_turn(self):
        entries = [
            {"start": 2.2, "end": 2.8, "text": "sát turn", "low_confidence": True},
        ]
        _, dropped = self._drop(entries)
        self.assertEqual(dropped, 0)


class GlossaryTests(unittest.TestCase):
    def test_alias_replacement_and_hotwords(self):
        glossary = Glossary(
            ["Meetily", "Nemotron"],
            {"meeting note": ["mít tinh nốt"], "diarization": ["Diarivino ReliTeam", "Diarivino"]},
        )
        self.assertEqual(glossary.apply("bài mít tinh nốt hôm nay"), "bài meeting note hôm nay")
        self.assertIn("Meetily", glossary.hotwords)
        self.assertEqual(glossary.apply("mít tinh nốtx"), "mít tinh nốtx")
        self.assertEqual(
            glossary.apply("Diarivino ReliTeam dùng Nemotron"), "diarization dùng Nemotron"
        )

    def test_load_missing_file_is_empty(self):
        glossary = Glossary.load("/tmp/does-not-exist-glossary.json")
        self.assertEqual(glossary.hotwords, "")
        self.assertEqual(glossary.apply("abc"), "abc")


class RecorderTests(unittest.TestCase):
    def test_writes_valid_wav(self):
        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.wav"
            recorder = WavRecorder(path)
            recorder.append(np.zeros(16000, dtype=np.float32))
            recorder.close()
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getframerate(), 16000)
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getnframes(), 16000)


class PromptTests(unittest.TestCase):
    def test_includes_meeting_context(self):
        prompt = build_session_prompt("dự án Alpha, chị Lan phụ trách QA")
        self.assertIn("Cuộc họp: dự án Alpha, chị Lan phụ trách QA.", prompt)

    def test_empty_context_stays_clean(self):
        prompt = build_session_prompt("   ")
        self.assertNotIn("Cuộc họp:", prompt)


class DiarizeFileTests(unittest.TestCase):
    def test_f32_to_wav_roundtrip(self):
        import tempfile
        import wave

        samples = (np.sin(np.arange(16000) / 16000 * 2 * np.pi * 440) * 0.5).astype("<f4")
        with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as handle:
            handle.write(samples.tobytes())
            f32_path = handle.name
        wav_path = _f32_to_wav(f32_path)
        try:
            with wave.open(wav_path) as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getframerate(), 16000)
                self.assertEqual(audio.getnframes(), 16000)
        finally:
            os.unlink(f32_path)
            os.unlink(wav_path)


class UnknownTokenTests(unittest.TestCase):
    def test_strips_unknown_tokens(self):
        self.assertEqual(_strip_unknown("Chào <unk> mọi người [UNK] nhé"), "Chào mọi người nhé")
        self.assertEqual(_strip_unknown("<unk>"), "")

    def test_keeps_normal_text(self):
        self.assertEqual(_strip_unknown("Dự án K2 đúng hạn."), "Dự án K2 đúng hạn.")


class PyannoteCorrectionTests(unittest.TestCase):
    def test_relabels_disagreeing_row(self):
        state = {
            "diar": [
                {"start": 0.0, "end": 10.0, "speaker": 1, "speaker_name": "A"},
                {"start": 10.0, "end": 20.0, "speaker": 2, "speaker_name": "B"},
            ],
            "asr": [
                {"start": 12.0, "end": 18.0, "speaker": 1, "speaker_name": "A", "text": "hi"},
            ],
        }
        window = [
            {"start": 11.0, "end": 19.0, "speaker": "SPEAKER_00"},
        ]
        changed = _apply_pyannote_correction(
            state, window, 10.0, 20.0, min_age_end=25.0, min_coverage=0.6, min_map=0.3
        )
        self.assertEqual(changed, 1)
        self.assertEqual(state["asr"][0]["speaker"], 2)
        self.assertEqual(state["asr"][0]["speaker_name"], "B")

    def test_keeps_row_when_cluster_cannot_be_mapped(self):
        state = {
            "diar": [{"start": 0.0, "end": 10.0, "speaker": 1}],
            "asr": [{"start": 1.0, "end": 2.0, "speaker": 1, "text": "hi"}],
        }
        window = [{"start": 30.0, "end": 35.0, "speaker": "SPEAKER_00"}]
        changed = _apply_pyannote_correction(
            state, window, 0.0, 40.0, min_age_end=99.0, min_coverage=0.6, min_map=0.3
        )
        self.assertEqual(changed, 0)
        self.assertEqual(state["asr"][0]["speaker"], 1)


class LinkerTests(unittest.TestCase):
    def test_reuses_identity_when_slot_is_recycled(self):
        audio = AudioRing()
        audio.append(_tones(0.6, 2.0))  # A
        audio.append(_tones(0.2, 2.0))  # B
        audio.append(_tones(0.2, 2.0))  # B on slot 1
        audio.append(_tones(0.6, 2.0))  # A returns on slot 1

        segments = [
            {"start": 0.0, "end": 2.0, "speaker": 1},
            {"start": 2.0, "end": 4.0, "speaker": 2},
            {"start": 4.0, "end": 6.0, "speaker": 1},
            {"start": 6.0, "end": 8.0, "speaker": 1},
        ]
        linker = SpeakerLinker(_identity_embed, LinkerConfig(stable_lag_s=0.0))
        result = asyncio.run(linker.label(segments, audio))
        self.assertEqual([segment["speaker"] for segment in result], [1, 2, 2, 1])

    def test_short_mismatches_do_not_invent_a_speaker(self):
        audio = AudioRing()
        audio.append(_tones(0.6, 2.0))   # A -> identity 1
        audio.append(_tones(0.3, 0.8))   # mismatch
        audio.append(_tones(0.3, 0.8))   # mismatch
        audio.append(_tones(0.3, 0.8))   # mismatch (2.4 s < 2.5 s)
        segments = [
            {"start": 0.0, "end": 2.0, "speaker": 1},
            {"start": 2.0, "end": 2.8, "speaker": 1},
            {"start": 2.8, "end": 3.6, "speaker": 1},
            {"start": 3.6, "end": 4.4, "speaker": 1},
        ]
        linker = SpeakerLinker(_identity_embed, LinkerConfig(stable_lag_s=0.0))
        result = asyncio.run(linker.label(segments, audio))
        self.assertEqual([segment["speaker"] for segment in result], [1, 1, 1, 1])

    def test_mismatch_does_not_invent_speaker(self):
        audio = AudioRing()
        audio.append(_tones(0.6, 2.0))
        audio.append(_tones(0.3, 0.8))
        audio.append(_tones(0.3, 0.8))
        audio.append(_tones(0.3, 0.8))
        audio.append(_tones(0.3, 0.8))
        segments = [
            {"start": 0.0, "end": 2.0, "speaker": 1},
            {"start": 2.0, "end": 2.8, "speaker": 1},
            {"start": 2.8, "end": 3.6, "speaker": 1},
            {"start": 3.6, "end": 4.4, "speaker": 1},
            {"start": 4.4, "end": 5.2, "speaker": 1},
        ]
        linker = SpeakerLinker(
            _identity_embed,
            LinkerConfig(
                stable_lag_s=0.0,
                # Disagreement shorter than this must not create an identity.
                new_speaker_s=5.0,
            ),
        )
        result = asyncio.run(linker.label(segments, audio))
        self.assertEqual([segment["speaker"] for segment in result], [1, 1, 1, 1, 1])

    def test_split_slot_into_two_speakers(self):
        linker = SpeakerLinker(_identity_embed, LinkerConfig(stable_lag_s=0.0))
        linker.slot_identity = {slot: slot for slot in range(1, 9)}
        vectors = [np.asarray([1.0, 0.0], dtype=np.float32)] * 4 + [
            np.asarray([0.0, 1.0], dtype=np.float32)
        ] * 4
        output = []
        for index, vector in enumerate(vectors):
            start = float(index * 3)
            end = start + 3.0
            linker.segment_embeddings.append((1, start, end, vector, 3.0))
            output.append({"start": start, "end": end, "speaker": 1, "_slot": 1})
        linker._split_slots(output)
        self.assertIn(1, linker.split_slots)
        self.assertEqual(len({segment["speaker"] for segment in output}), 2)
        self.assertEqual(len(linker.slot_subcentroids[1]), 2)

    def test_cannot_link_two_concurrent_slots(self):
        audio = AudioRing()
        audio.append(_tones(0.6, 5.0))
        segments = [
            {"start": 0.0, "end": 3.0, "speaker": 1},
            {"start": 1.0, "end": 5.0, "speaker": 2},
        ]
        linker = SpeakerLinker(_identity_embed, LinkerConfig(stable_lag_s=0.0))
        result = asyncio.run(linker.label(segments, audio))
        self.assertNotEqual(result[0]["speaker"], result[1]["speaker"])

    def test_audio_ring_slices_across_chunks(self):
        ring = AudioRing()
        ring.append(_tones(0.1, 1.0))
        ring.append(_tones(0.9, 1.0))
        piece = ring.slice(0.5, 1.5)
        self.assertIsNotNone(piece)
        self.assertEqual(piece.size, 16000)
        self.assertAlmostEqual(float(piece[0]), 0.1, places=5)
        self.assertAlmostEqual(float(piece[-1]), 0.9, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
