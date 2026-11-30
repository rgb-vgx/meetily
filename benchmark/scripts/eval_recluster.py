#!/usr/bin/env python3
"""Evaluate constrained global speaker re-clustering on a recorded meeting.

Example (long20 synthetic meeting):
  python3 benchmark/scripts/eval_recluster.py \
      --audio test/synthetic/long/stress10_20min.wav \
      --rttm test/synthetic/long/stress10_20min.rttm \
      --out benchmark/results/pipeline/long20_recluster.json

Pipeline: Nemotron diarization -> live speaker linker -> offline constrained
merge -> word-level ASR merge. Results are cached in --cache-dir so the
expensive diarization/ASR steps run once while thresholds are tuned.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "tools" / "diar-web"
sys.path.insert(0, str(WEB))

from audio_ring import AudioRing  # noqa: E402
from embedding_client import EmbeddingClient  # noqa: E402
from global_recluster import ReclusterConfig, recluster_segments  # noqa: E402
from server import merge_speakers  # noqa: E402
from speaker_linker import LinkerConfig, SpeakerLinker  # noqa: E402
from test_complex import (  # noqa: E402
    WHISPER_BIN,
    frame_metrics,
    purity_metrics,
    read_rttm,
    read_wav,
    run_diar,
    word_attribution,
)
from test_hard import reentry_stability  # noqa: E402

SPEAKER_PYTHON = Path("/tmp/pyannote-venv/bin/python")
SPEAKER_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"


def run_asr_with_model(audio, model: str) -> list[dict]:
    """Run the helper with an explicit model so the GPU budget is controllable."""
    env = dict(os.environ)
    env["FW_MODEL"] = model
    env["FW_PROMPT"] = ""
    proc = subprocess.run(
        [str(WHISPER_BIN), "--language", "vi"],
        input=audio.astype("<f4").tobytes(),
        capture_output=True,
        env=env,
        timeout=900,
    )
    segments = []
    for raw in proc.stdout.decode("utf-8", "replace").splitlines():
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if message.get("type") == "asr":
            segments.append(message)
    if not segments:
        raise RuntimeError(
            "ASR returned no segments: "
            + proc.stderr.decode("utf-8", "replace")[-500:]
        )
    return segments


def cached_json(path: Path, build):
    if path.is_file():
        print(f"[cache] {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    started = time.time()
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    print(f"[cache] wrote {path} in {time.time() - started:.1f}s", flush=True)
    return value


def metrics(
    truth: list[tuple[str, float, float]],
    diar: list[dict],
    asr: list[dict],
    duration: float,
) -> dict:
    merged = merge_speakers({"diar": diar, "asr": asr})["asr"]
    frames = frame_metrics(truth, diar, duration)
    purity = purity_metrics(truth, diar)
    words = word_attribution(truth, merged)
    stable, reentry = reentry_stability(truth, merged, frames["mapping"])
    return {
        "truth_speakers": frames["truth_speakers"],
        "identities": frames["pred_speakers"],
        "der": round(frames["der"] * 100, 1),
        "accuracy": round(frames["accuracy"] * 100, 1),
        "purity": round(purity["purity"] * 100, 1),
        "ids_per_truth": round(purity["ids_per_truth"], 2),
        "word_attribution": round(words["accuracy"] * 100, 1),
        "words_checked": words["words"],
        "reentry_stability": round(stable * 100, 1),
    }


async def link_full(
    diar: list[dict], audio, ring_seconds: float
) -> list[dict]:
    """Link speaker identities with an AudioRing covering the whole meeting.

    ``test_complex.link`` hardcodes a 600 s ring. On long20 (1,250 s) that
    dropped the first ~650 s of audio before embedding, so early segments kept
    a raw/empty identity and the baseline was unfairly bad. The live service
    embeds segments as they arrive, so a full-meeting ring is the fair offline
    baseline.
    """
    ring = AudioRing(max_seconds=ring_seconds)
    ring.append(audio)
    client = EmbeddingClient(
        str(SPEAKER_PYTHON),
        str(WEB / "embed_helper.py"),
        SPEAKER_MODEL,
        "cpu",
    )
    if not await client.start(timeout=120):
        raise RuntimeError("embedding helper failed")
    try:
        linker = SpeakerLinker(client.embed, LinkerConfig(stable_lag_s=1.5))
        return await linker.label(diar, ring, final=True)
    finally:
        await client.close()


async def recluster(
    audio_path: Path,
    diar: list[dict],
    threshold: float,
    mode: str,
    expected_speakers: int | None,
    kmeans_extra: int,
    kmeans_min_seconds: float,
) -> tuple[list[dict], dict]:
    client = EmbeddingClient(
        str(SPEAKER_PYTHON),
        str(WEB / "embed_helper.py"),
        SPEAKER_MODEL,
        "cpu",
    )
    if not await client.start(timeout=120):
        raise RuntimeError("embedding helper failed")
    try:
        config = ReclusterConfig(
            mode=mode,
            merge_threshold=threshold,
            expected_speakers=expected_speakers,
            kmeans_extra=kmeans_extra,
            kmeans_min_seconds=kmeans_min_seconds,
        )
        segments, stats = await recluster_segments(
            audio_path, diar, client.embed, config
        )
        return segments, stats.as_dict()
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--rttm", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("/tmp/meetily-recluster-eval")
    )
    parser.add_argument(
        "--ring-seconds",
        type=float,
        default=0.0,
        help="AudioRing retention for the offline linker; 0 = full meeting + 30 s",
    )
    parser.add_argument("--threshold", type=float, default=0.68)
    parser.add_argument(
        "--mode",
        choices=("auto", "merge", "kmeans", "partition"),
        default="auto",
    )
    parser.add_argument("--expected-speakers", type=int, default=None)
    parser.add_argument("--kmeans-extra", type=int, default=2)
    parser.add_argument("--kmeans-min-seconds", type=float, default=900.0)
    parser.add_argument(
        "--asr-model",
        default="Systran/faster-whisper-small",
        help="faster-whisper model for attribution metrics (same for both arms)",
    )
    parser.add_argument("--skip-asr", action="store_true")
    args = parser.parse_args()

    audio = read_wav(args.audio)
    truth = read_rttm(args.rttm)
    duration = len(audio) / 16000.0
    print(f"audio {duration:.1f}s, {len(truth)} truth turns", flush=True)

    cache = args.cache_dir
    diar = cached_json(cache / f"{args.audio.stem}.diar.json", lambda: run_diar(audio))
    ring_seconds = args.ring_seconds or (duration + 30)
    linked = cached_json(
        cache / f"{args.audio.stem}.linked.ring{int(ring_seconds)}.json",
        lambda: asyncio.run(link_full(diar, audio, ring_seconds)),
    )
    if args.skip_asr:
        asr = []
    else:
        model_slug = args.asr_model.rsplit("/", 1)[-1]
        asr = cached_json(
            cache / f"{args.audio.stem}.asr.{model_slug}.json",
            lambda: run_asr_with_model(audio, args.asr_model),
        )

    baseline = metrics(truth, linked, asr, duration)
    print("[baseline]", json.dumps(baseline, ensure_ascii=False), flush=True)

    started = time.time()
    merged_diar, stats = asyncio.run(
        recluster(
            args.audio,
            linked,
            args.threshold,
            args.mode,
            args.expected_speakers,
            args.kmeans_extra,
            args.kmeans_min_seconds,
        )
    )
    print(
        f"[recluster] {time.time() - started:.1f}s "
        + json.dumps(stats, ensure_ascii=False),
        flush=True,
    )
    after = metrics(truth, merged_diar, asr, duration)
    print("[recluster]", json.dumps(after, ensure_ascii=False), flush=True)

    payload = {
        "audio": str(args.audio),
        "duration_s": round(duration, 1),
        "threshold": args.threshold,
        "mode": args.mode,
        "expected_speakers": args.expected_speakers,
        "ring_seconds": round(ring_seconds, 1),
        "baseline": baseline,
        "recluster": after,
        "stats": stats,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
