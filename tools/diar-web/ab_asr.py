#!/usr/bin/env python3
"""Small A/B harness for Vietnamese ASR models on one clip + reference text.

Usage:
  ~/.local/share/meetily-fw-venv/bin/python tools/diar-web/ab_asr.py \
      --audio /tmp/diar-bench/clips/vi_94.wav \
      --reference /tmp/diar-bench/gt_clean.txt

The reference is the scripted meeting text, not a verbatim human transcript;
treat the numbers as relative comparisons between models, not absolute WER.
"""

from __future__ import annotations

import argparse
import re
import time
import unicodedata
from pathlib import Path

from faster_whisper import WhisperModel

from glossary import Glossary

DEFAULT_MODELS = {
    "PhoWhisper-large": "kiendt/PhoWhisper-large-ct2",
    "Whisper-large-v3": "Systran/faster-whisper-large-v3",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            cost = 0 if ref_word == hyp_word else 1
            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1] / len(ref)


def term_recall(reference: str, hypothesis: str, terms: list[str]) -> tuple[int, int, float]:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    expected = [term for term in terms if normalize(term) and normalize(term) in ref]
    if not expected:
        return 0, 0, 1.0
    found = sum(1 for term in expected if normalize(term) in hyp)
    return found, len(expected), found / len(expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--language", default="vi")
    parser.add_argument("--terms", default="")
    parser.add_argument("--glossary", default=str(Path(__file__).with_name("glossary.json")))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute", default="float16")
    args = parser.parse_args()

    reference = Path(args.reference).read_text(encoding="utf-8")
    glossary = Glossary.load(args.glossary)
    terms = [term.strip() for term in args.terms.split(",") if term.strip()]
    if not terms:
        # Proper nouns, product/technical terms and digits in the reference.
        terms = sorted(
            {
                word
                for word in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}|\d+", reference)
                if len(word) >= 3
            }
        )

    print("| Model | Load s | ASR s | WER raw | WER + glossary | Term recall + glossary |")
    print("|---|---|---|---|---|---|")
    for name, model_id in DEFAULT_MODELS.items():
        started = time.time()
        model = WhisperModel(model_id, device=args.device, compute_type=args.compute)
        load_s = time.time() - started
        started = time.time()
        segments, _ = model.transcribe(
            args.audio,
            language=args.language,
            vad_filter=True,
            beam_size=5,
            initial_prompt="Đây là bản ghi cuộc họp tiếng Việt.",
            condition_on_previous_text=False,
        )
        raw_text = " ".join(segment.text.strip() for segment in segments).strip()
        asr_s = time.time() - started
        text = glossary.apply(raw_text)
        found, expected, recall = term_recall(reference, text, terms)
        print(
            f"| {name} | {load_s:.1f} | {asr_s:.1f} | {wer(reference, raw_text) * 100:.1f}% | "
            f"{wer(reference, text) * 100:.1f}% | {found}/{expected} ({recall * 100:.0f}%) |"
        )
        print(f"\n**{name} output (after glossary):** {text[:800]}\n")


if __name__ == "__main__":
    main()
