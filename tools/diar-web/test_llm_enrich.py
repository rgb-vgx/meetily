#!/usr/bin/env python3
"""Unit tests for evidence-constrained LLM speaker naming."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from llm_enrich import (  # noqa: E402
    build_hotword_messages,
    build_naming_messages,
    normalize,
    parse_hotword_response,
    parse_naming_response,
    speaker_profiles,
    validate_hotwords,
    validate_names,
)


ENTRIES = [
    {"start": 0.0, "end": 3.0, "speaker": 1, "text": "Xin chào, tôi là Thuyết."},
    {"start": 4.0, "end": 8.0, "speaker": 2, "text": "Anh Thuyết cho tôi hỏi về lịch demo."},
    {"start": 9.0, "end": 12.0, "speaker": 1, "text": "Demo vào thứ Sáu nhé."},
    {"start": 13.0, "end": 16.0, "speaker": 3, "text": "Tôi phụ trách phần QA."},
]


class ProfileTests(unittest.TestCase):
    def test_profiles_are_compact_and_ordered_by_speech(self):
        profiles = speaker_profiles(ENTRIES)
        self.assertEqual([profile["id"] for profile in profiles], ["1", "2", "3"])
        self.assertEqual(profiles[0]["speech_s"], 6.0)
        self.assertEqual(len(profiles[0]["samples"]), 2)
        self.assertIn("Thuyết", profiles[0]["samples"][0]["text"])

    def test_prompt_contains_context_and_schema(self):
        messages = build_naming_messages(
            speaker_profiles(ENTRIES), "Người tham gia: Thuyết, Minh."
        )
        joined = "\n".join(message["content"] for message in messages)
        self.assertIn("Thuyết, Minh", joined)
        self.assertIn('"speakers"', joined)
        self.assertIn("không bịa tên", joined.lower())


class ParseTests(unittest.TestCase):
    def test_parses_code_fenced_json(self):
        raw = (
            "```json\n"
            '{"speakers":[{"id":"1","name":"Thuyết","evidence":"tự giới thiệu"}]}\n'
            "```"
        )
        proposed = parse_naming_response(raw)
        self.assertEqual(proposed["1"]["name"], "Thuyết")

    def test_rejects_malformed_payload(self):
        self.assertEqual(parse_naming_response("not json"), {})
        self.assertEqual(parse_naming_response('{"speakers": "x"}'), {})


class ValidationTests(unittest.TestCase):
    def test_accepts_name_with_transcript_or_context_evidence(self):
        profiles = speaker_profiles(ENTRIES)
        proposed = {
            "1": {"name": "Thuyết", "evidence": "tự giới thiệu"},
            "2": {"name": "Minh", "evidence": "ngữ cảnh"},
        }
        valid = validate_names(proposed, profiles, "Người tham gia: Thuyết, Minh.")
        self.assertEqual(valid, {"1": "Thuyết", "2": "Minh"})

    def test_rejects_invented_or_generic_names(self):
        profiles = speaker_profiles(ENTRIES)
        proposed = {
            "1": {"name": "Nguyễn Văn Bịa", "evidence": "không có"},
            "2": {"name": "Speaker 2"},
            "3": {"name": "QA", "evidence": "transcript"},
        }
        valid = validate_names(proposed, profiles, "")
        # "QA" occurs in the transcript but is a single short token; the policy
        # rejects it so a generic role cannot silently become a person name.
        self.assertNotIn("1", valid)
        self.assertNotIn("2", valid)
        self.assertNotIn("3", valid)

    def test_duplicate_names_are_dropped(self):
        profiles = speaker_profiles(ENTRIES)
        proposed = {
            "1": {"name": "Thuyết"},
            "2": {"name": "Thuyết"},
        }
        valid = validate_names(proposed, profiles, "Thuyết")
        self.assertEqual(valid, {})

    def test_normalize_removes_vietnamese_diacritics(self):
        self.assertEqual(normalize("  Nguyễn  Đức-Thuyết "), "nguyen duc thuyet")


class HotwordTests(unittest.TestCase):
    CONTEXT = (
        "Cuộc họp về Meetily và Nemotron. Dự án dùng Kafka và Elasticsearch, "
        "triển khai trên Kubernetes."
    )

    def test_messages_carry_the_context(self):
        messages = build_hotword_messages("Meetily", "Nemotron chạy trên GPU.")
        joined = " ".join(message["content"] for message in messages)
        self.assertIn("Meetily", joined)
        self.assertIn("Nemotron", joined)

    def test_parse_accepts_fenced_json(self):
        raw = '```json\n{"hotwords": ["Meetily", "Nemotron"]}\n```'
        self.assertEqual(parse_hotword_response(raw), ["Meetily", "Nemotron"])
        self.assertEqual(parse_hotword_response("not json"), [])

    def test_validation_keeps_only_terms_present_in_the_source(self):
        proposed = ["Meetily", "Nemotron", "Kafka", "OpenSearch", "mít tinh nốt"]
        kept = validate_hotwords(proposed, self.CONTEXT, "", limit=10)
        self.assertEqual(kept, ["Meetily", "Nemotron", "Kafka"])

    def test_validation_dedupes_and_respects_the_limit(self):
        proposed = ["Meetily", "meetily", "Nemotron", "Kafka", "Elasticsearch"]
        kept = validate_hotwords(proposed, self.CONTEXT, "", limit=2)
        self.assertEqual(kept, ["Meetily", "Nemotron"])

    def test_validation_rejects_very_long_phrases(self):
        context = "một hai ba bốn năm sáu bảy tám"
        self.assertEqual(validate_hotwords(["một hai ba bốn năm"], context, ""), [])


if __name__ == "__main__":
    unittest.main()
