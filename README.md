# Meetily Meeting-Note Web Test

Self-hosted web test harness for a Vietnamese meeting-note pipeline: live
microphone capture, streaming speaker diarization, speech-to-text, speaker
linking/enrollment, word-level speaker attribution, offline refinement and
meeting summaries. Audio stays on the machine; the browser connects to the
local service over HTTPS.

This repository is the service-only fork. The original Meetily desktop
application (Next.js/Tauri) has been removed; see the upstream project at
https://github.com/Zackriya-Solutions/meetily for that application.

## What is in this repository

| Path | Purpose |
| --- | --- |
| `tools/diar-web/` | Python WebSocket service, browser UI, linker, global re-clustering, LLM enrichment, offline refinement |
| `tools/nemo-diar-helper/` | C helper for Nemotron-3 streaming diarization |
| `tools/fw-helper/` | faster-whisper/VAD sidecar |
| `tools/whisper-helper/` | Rust whisper.cpp helper (workspace member) |
| `benchmark/` | 7-suite benchmark, results, reports and evaluation scripts |
| `test/` | Local synthetic/private test data (optional; not committed) |
| `backend/` | Unsupported legacy FastAPI archive; not a runtime dependency |
| `running.sh` | One-command setup and service start |

## Quick start

```bash
./running.sh
# or:
PORT=8443 ./running.sh
SUMMARY_PROVIDER=ollama ./running.sh
```

Optional secrets/config live in `running.env` (never commit it):
`HF_TOKEN`, `ENDPOINT_LLM`, `API_KEY`, `LLM_MODEL`, `OLLAMA_*`.

The service needs:

- Python 3.11+ with `websockets`, `numpy`
- `ffmpeg`, `openssl`, `make`, `cc`
- Rust (for `tools/whisper-helper`)
- NeMo-Speech.cpp runtime + `Nemotron-3-Diarization.q8_0.gguf`
- faster-whisper model (`Systran/faster-whisper-large-v3` by default)
- A speaker-embedding venv with `pyannote.audio` + `torch` for the linker
- Optional: `HF_TOKEN` for gated pyannote models

Model/runtime paths are configurable; see `tools/diar-web/run.sh` and
`running.sh`.

## Pipeline

Live: browser mic/upload -> 16 kHz PCM over WSS -> diarization + faster-whisper
ASR -> word-level merge -> UI. With `LIVE_DIAR_MODE=http` (default), the live
speaker tags come from the `nemo-speech serve` realtime WebSocket
(`speaker_diarization=true`, `--diar-model`); if that HTTP server is not ready,
the service falls back to the local `nemo-diar-helper` C SDK. Uploaded files
are unlimited (spooled to disk) and played back while streaming.

After stop: large-v3 offline ASR -> final diarization via
`POST /v1/audio/diarizations` when HTTP diarization is ready (pyannote fallback
otherwise) -> constrained global speaker re-clustering (`merge` for short
sessions, greedy k-means for sessions >= 15 minutes) -> refined transcript ->
summary.

Optional `LLM_NAMING=1` asks the configured LLM for evidence-backed speaker
names; it never edits transcript text or overrides enrollment names.

HTTP diarization configuration:

- `LIVE_DIAR_MODE=http|helper` — live source; `http` uses the WebSocket speaker
  tags, `helper` keeps the local C SDK.
- `DIARIZATION_URL` — base URL of `nemo-speech serve`; derived from
  `ASR_STREAM_URL` when omitted.
- `DIARIZATION_MODE=streaming|offline` — final POST mode; use `streaming` for
  long recordings.
- `LIVE_DIAR_HTTP_READY` — set automatically by `running.sh` after `/ready`
  reports the `diarization` capability. If it is 0, the live path uses the
  helper.


## Tests

```bash
python3 -m unittest tools/diar-web/test_global_recluster.py tools/diar-web/test_llm_enrich.py tools/diar-web/test_live_diar.py -v
python3 -m py_compile tools/diar-web/server.py tools/diar-web/global_recluster.py tools/diar-web/llm_enrich.py
bash -n running.sh tools/diar-web/run.sh
```

## Benchmark

See `benchmark/REPORT.md` and `benchmark/STATUS.md`. Re-run the long-meeting
comparison with:

```bash
python3 benchmark/scripts/eval_recluster.py \
  --audio test/synthetic/long/stress10_20min.wav \
  --rttm test/synthetic/long/stress10_20min.rttm \
  --out benchmark/results/pipeline/long20_recluster_largev3.json \
  --cache-dir /tmp/meetily-recluster-eval --mode auto
```

The benchmark uses synthetic TTS meetings and a small number of real
recordings; results on real long meetings still need validation.

## Privacy

Do not commit recordings, transcripts, voiceprints, tokens or `.env` files.
Use synthetic or redacted data for reproduction. For company data, point the
LLM stages at an internal LiteLLM/Ollama endpoint instead of an external
provider.

## License

See `LICENSE.md`. Upstream Meetily is MIT-licensed; this fork keeps the same
license and attribution.
