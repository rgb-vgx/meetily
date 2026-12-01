"""Evidence-constrained LLM enrichment for meeting notes.

The LLM is allowed to propose speaker names/roles from the meeting context and
from explicit evidence in the transcript (self-introductions, vocatives). It is
not allowed to rewrite transcript text, merge/split speakers, or invent names.
Every proposal is validated against the context and the transcript before it
reaches the UI.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Iterable

GENERIC_NAMES = {
    "speaker",
    "speakers",
    "nguoi noi",
    "người nói",
    "unknown",
    "khong ro",
    "không rõ",
    "khach",
    "khách",
    "khach moi",
    "khách mời",
    "host",
    "mc",
    "moderator",
    "participant",
    "nguoi tham gia",
    "người tham gia",
    "ai",
    "toi",
    "tôi",
    "ban",
    "bạn",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _entry_text(entry: dict[str, Any], max_chars: int = 180) -> str:
    text = str(entry.get("text", "")).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _format_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def speaker_profiles(
    entries: Iterable[dict[str, Any]],
    max_speakers: int = 12,
    samples_per_speaker: int = 6,
    max_chars: int = 180,
) -> list[dict[str, Any]]:
    """Build compact per-speaker dossiers spread across the meeting."""
    groups: dict[str, list[dict[str, Any]]] = {}
    durations: dict[str, float] = {}
    for entry in entries:
        speaker = entry.get("speaker")
        if speaker is None:
            continue
        key = str(speaker)
        groups.setdefault(key, []).append(entry)
        try:
            durations[key] = durations.get(key, 0.0) + max(
                0.0, float(entry.get("end", 0.0)) - float(entry.get("start", 0.0))
            )
        except (TypeError, ValueError):
            pass

    ordered = sorted(
        groups, key=lambda key: (-durations.get(key, 0.0), key)
    )[:max_speakers]
    profiles = []
    for key in ordered:
        items = sorted(
            groups[key], key=lambda entry: float(entry.get("start", 0.0))
        )
        if not items:
            continue
        count = min(samples_per_speaker, len(items))
        if count == 1:
            indices = [0]
        else:
            indices = sorted(
                {
                    round(index * (len(items) - 1) / (count - 1))
                    for index in range(count)
                }
            )
        samples = []
        for index in indices:
            entry = items[index]
            text = _entry_text(entry, max_chars=max_chars)
            if not text:
                continue
            samples.append(
                {
                    "time": _format_time(float(entry.get("start", 0.0))),
                    "text": text,
                }
            )
        name = next(
            (
                str(entry.get("speaker_name"))
                for entry in items
                if entry.get("speaker_name")
            ),
            "",
        )
        profiles.append(
            {
                "id": key,
                "label": name or f"Speaker {key}",
                "speech_s": round(durations.get(key, 0.0), 1),
                "samples": samples,
            }
        )
    return profiles


def build_naming_messages(
    profiles: list[dict[str, Any]], context: str
) -> list[dict[str, str]]:
    system = (
        "Bạn là trợ lý biên bản cuộc họp tiếng Việt. Nhiệm vụ: gợi ý tên hoặc vai trò "
        "cho từng speaker id, CHỈ dựa trên (1) ngữ cảnh cuộc họp người dùng cung cấp và "
        "(2) bằng chứng xuất hiện trong transcript (tự giới thiệu, xưng hô, người khác gọi tên). "
        "Tuyệt đối không bịa tên. Nếu không có bằng chứng, để name rỗng. Không đổi nội dung, "
        "không gộp/tách speaker, không tạo speaker mới. Chỉ trả về JSON đúng schema: "
        '{"speakers":[{"id":"3","name":"Tên hoặc vai trò","evidence":"câu/ngữ cảnh làm bằng chứng"}]}'
    )
    lines = []
    for profile in profiles:
        lines.append(
            f"- id={profile['id']} ({profile['label']}, {profile['speech_s']}s)"
        )
        for sample in profile.get("samples", []):
            lines.append(f"  [{sample['time']}] {sample['text']}")
    user = (
        "Ngữ cảnh cuộc họp do người dùng cung cấp:\n"
        + (context.strip() or "(không có)")
        + "\n\nDanh sách speaker và trích đoạn:\n"
        + "\n".join(lines)
        + "\n\nTrả về JSON."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_naming_response(raw: str) -> dict[str, dict[str, str]]:
    """Parse the JSON subset we accept; malformed output is ignored."""
    if not raw:
        return {}
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    speakers = payload.get("speakers")
    if not isinstance(speakers, list):
        return {}
    proposed: dict[str, dict[str, str]] = {}
    for item in speakers:
        if not isinstance(item, dict):
            continue
        speaker_id = item.get("id")
        name = item.get("name")
        if speaker_id is None or name is None:
            continue
        speaker_id = str(speaker_id).strip()
        name = str(name).strip()
        if not speaker_id or not name:
            continue
        proposed[speaker_id] = {
            "name": name,
            "evidence": str(item.get("evidence", "")).strip()[:300],
        }
    return proposed


def validate_names(
    proposed: dict[str, dict[str, str]],
    profiles: list[dict[str, Any]],
    context: str,
) -> dict[str, str]:
    """Keep only names supported by the context or by transcript text."""
    if not proposed:
        return {}
    known_ids = {str(profile["id"]) for profile in profiles}
    context_norm = normalize(context)
    transcript_norm = normalize(
        " ".join(
            sample.get("text", "")
            for profile in profiles
            for sample in profile.get("samples", [])
        )
    )
    valid: dict[str, str] = {}
    normalized_names: dict[str, list[str]] = {}
    for speaker_id, item in proposed.items():
        if speaker_id not in known_ids:
            continue
        name = item.get("name", "").strip()
        name_norm = normalize(name)
        if not name_norm or name_norm in GENERIC_NAMES:
            continue
        if name_norm.startswith("speaker ") or name_norm.startswith("nguoi noi"):
            continue
        if len(name_norm) < 3 and " " not in name_norm:
            continue
        if name_norm not in context_norm and name_norm not in transcript_norm:
            continue
        valid[speaker_id] = " ".join(name.split())
        normalized_names.setdefault(name_norm, []).append(speaker_id)
    # The same person cannot be two speakers in one meeting; ambiguous duplicate
    # proposals are dropped instead of guessing.
    for name_norm, speaker_ids in normalized_names.items():
        if len(speaker_ids) > 1:
            for speaker_id in speaker_ids:
                valid.pop(speaker_id, None)
    return valid

def build_hotword_messages(context: str, full_text: str, limit: int = 15) -> list[dict[str, str]]:
    """Ask the LLM for domain terms worth biasing the ASR decoder towards.

    Only terms that literally occur in the supplied material survive
    :func:`validate_hotwords`, so the LLM cannot introduce vocabulary.
    """
    system = (
        "Bạn là trợ lý ASR tiếng Việt. Nhiệm vụ: chọn tối đa "
        f"{limit} thuật ngữ, tên riêng, tên dự án hoặc từ chuyên môn XUẤT HIỆN NGUYÊN VĂN "
        "trong tài liệu/ngữ cảnh bên dưới, để làm hotword cho bộ nhận dạng giọng nói. "
        "Không tạo từ mới, không dịch, không thêm từ đồng nghĩa. Ưu tiên từ dễ bị nghe sai. "
        'Chỉ trả về JSON: {"hotwords":["...","..."]}'
    )
    user = (
        "Ngữ cảnh cuộc họp:\n"
        + (context.strip() or "(không có)")
        + "\n\nTài liệu/văn bản tham chiếu:\n"
        + (full_text.strip()[:6000] or "(không có)")
        + "\n\nTrả về JSON."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_hotword_response(raw: str) -> list[str]:
    if not raw:
        return []
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    items = payload.get("hotwords")
    if not isinstance(items, list):
        return []
    return [str(item).strip() for item in items if str(item).strip()]


def validate_hotwords(
    proposed: Iterable[str], context: str, full_text: str, limit: int = 15
) -> list[str]:
    """Keep only short terms that appear verbatim in the source material."""
    haystack = normalize(context + " " + full_text)
    kept: list[str] = []
    seen: set[str] = set()
    for term in proposed:
        cleaned = " ".join(str(term).split())
        key = normalize(cleaned)
        if not key or key in seen or len(key) < 3 or len(key.split()) > 4:
            continue
        if key not in haystack:
            continue
        seen.add(key)
        kept.append(cleaned)
        if len(kept) >= limit:
            break
    return kept
