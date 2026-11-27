"""Workspace glossary: ASR hotwords and safe post-corrections."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional


class Glossary:
    def __init__(self, terms: Optional[list[str]] = None,
                 aliases: Optional[dict[str, list[str]]] = None) -> None:
        self.terms = [term.strip() for term in (terms or []) if term.strip()]
        self.replacements: list[tuple[re.Pattern, str]] = []
        for canonical, variants in (aliases or {}).items():
            canonical = canonical.strip()
            if not canonical:
                continue
            for variant in sorted({canonical, *variants}, key=len, reverse=True):
                variant = variant.strip()
                if not variant or variant == canonical:
                    continue
                pattern = re.compile(
                    rf"(?<!\w){re.escape(variant)}(?!\w)", re.IGNORECASE | re.UNICODE
                )
                self.replacements.append((pattern, canonical))

    @property
    def hotwords(self) -> str:
        return " ".join(self.terms)

    def apply(self, text: str) -> str:
        if not text:
            return text
        result = text
        for pattern, canonical in self.replacements:
            result = pattern.sub(canonical, result)
        return result

    @classmethod
    def load(cls, path: Optional[str]) -> "Glossary":
        if not path:
            return cls()
        file_path = Path(path)
        if not file_path.is_file():
            return cls()
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        terms = payload.get("terms") or []
        aliases = payload.get("aliases") or {}
        if not isinstance(terms, list) or not isinstance(aliases, dict):
            return cls()
        cleaned = {
            str(canonical): [str(variant) for variant in variants]
            for canonical, variants in aliases.items()
            if isinstance(variants, list)
        }
        return cls([str(term) for term in terms], cleaned)
