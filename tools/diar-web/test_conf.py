#!/usr/bin/env python3
"""Unit tests for the conf.json loader (env > file > defaults)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

from conf import apply_conf, conf_path, load  # noqa: E402


class ConfTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "conf.json"
        self.path.write_text(
            json.dumps(
                {
                    "common": {"HF_HOME": "/hf", "PYTHONUNBUFFERED": True},
                    "web": {
                        "LIVE_DIAR_MODE": "http",
                        "DIAR_WEB_PORT": 8443,
                        "AUTO_SUMMARY_AFTER_STOP": False,
                    },
                    "asr": {"OFFLINE_COMPUTE": "int8"},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.directory.cleanup()

    def test_load_reads_sections(self):
        payload = load(self.path)
        self.assertEqual(payload["web"]["LIVE_DIAR_MODE"], "http")

    def test_missing_file_is_empty(self):
        self.assertEqual(load(Path(self.directory.name) / "nope.json"), {})
        self.assertIsNone(conf_path(Path(self.directory.name) / "nope.json"))

    def test_apply_exports_common_and_section(self):
        with patch.dict(os.environ, {}, clear=True):
            applied = apply_conf("web", self.path)
            self.assertEqual(os.environ["HF_HOME"], "/hf")
            self.assertEqual(os.environ["PYTHONUNBUFFERED"], "1")
            self.assertEqual(os.environ["LIVE_DIAR_MODE"], "http")
            self.assertEqual(os.environ["DIAR_WEB_PORT"], "8443")
            self.assertEqual(os.environ["AUTO_SUMMARY_AFTER_STOP"], "0")
            # The asr section is not applied for the web service.
            self.assertNotIn("OFFLINE_COMPUTE", os.environ)
            self.assertIn("LIVE_DIAR_MODE", applied)

    def test_environment_wins_over_file(self):
        with patch.dict(os.environ, {"LIVE_DIAR_MODE": "helper"}, clear=True):
            apply_conf("web", self.path)
            self.assertEqual(os.environ["LIVE_DIAR_MODE"], "helper")
            self.assertEqual(os.environ["HF_HOME"], "/hf")

    def test_unknown_section_is_ignored(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(apply_conf("diar", self.path), {"HF_HOME": "/hf",
                                                             "PYTHONUNBUFFERED": "1"})


if __name__ == "__main__":
    unittest.main()
