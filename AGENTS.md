# Agent Guide — Meeting-Note Service

These instructions apply to AI coding agents working in this repository.

## Project Overview

- This is the service-only fork of Meetily: a self-hosted web test harness for
  Vietnamese meeting transcription, diarization, speaker attribution and
  summaries.
- The supported runtime is `tools/diar-web/`: a Python WebSocket service plus a
  browser UI. Sidecars provide Nemotron diarization, faster-whisper ASR and
  speaker embeddings.
- The desktop app (Next.js/Tauri) has been removed from this fork. Do not add
  desktop or Tauri code back.
- `backend/` is an unsupported legacy FastAPI archive; it is not a runtime
  dependency and must not be extended.
- Audio and transcripts are private. Use synthetic or redacted data in tests,
  logs and commits.

## Development Commands

Run from the repository root:

| Command | Purpose |
| --- | --- |
| `./running.sh` | Set up sidecars and start the HTTPS/WSS service |
| `python3 -m unittest tools/diar-web/test_global_recluster.py tools/diar-web/test_llm_enrich.py tools/diar-web/test_live_diar.py -v` | Unit tests for speaker resolution and live HTTP turns |
| `python3 -m py_compile tools/diar-web/server.py tools/diar-web/global_recluster.py tools/diar-web/llm_enrich.py` | Python syntax check |
| `bash -n running.sh tools/diar-web/run.sh` | Shell syntax check |
| `python3 benchmark/scripts/eval_recluster.py ...` | Baseline vs re-clustering benchmark |
| `python3 -m unittest benchmark/scripts/test_eval_wordspeaker.py` | cpWER/tcpWER/SCA metric tests |

## Source Map

| Area | Start here |
| --- | --- |
| WebSocket server, pipeline orchestration, offline refine, summary | [server.py](tools/diar-web/server.py) |
| Live speaker linker (helper mode) | [speaker_linker.py](tools/diar-web/speaker_linker.py) |
| Live HTTP speaker tags and final HTTP diarization | [server.py](tools/diar-web/server.py), [running.sh](running.sh) |
| Offline NeMo MSDD/TS-VAD final diarization | [msdd_diarize.py](tools/diar-web/msdd_diarize.py) |
| Windowed Nemotron orchestrator prototype | [windowed_diarize.py](tools/diar-web/windowed_diarize.py), [run_windowed.sh](tools/diar-web/run_windowed.sh) |
| Offline global re-clustering | [global_recluster.py](tools/diar-web/global_recluster.py) |
| Evidence-validated LLM speaker naming | [llm_enrich.py](tools/diar-web/llm_enrich.py) |
| Browser UI | [static/](tools/diar-web/static/) |
| Service configuration | [run.sh](tools/diar-web/run.sh), [running.sh](running.sh) |
| Benchmark | [benchmark/](benchmark/) |

## Engineering Guardrails

- Preserve the two audio consumers: mixed audio is recorded to WAV, while
  VAD-selected speech goes to ASR. Do not let one path break the other.
- Do not change speaker activity when re-clustering; only relabel speakers.
- Never merge concurrent speakers (cannot-link on overlap).
- Keep LLM stages evidence-constrained; never let an LLM rewrite transcript
  text or overwrite enrollment names.
- In `LIVE_DIAR_MODE=http`, do not spawn the local diar helper; the realtime
  ASR WebSocket is the live diarization source. Fall back to the helper only
  when `/ready` does not report the `diarization` capability.
- Final `REFINE_DIARIZER=auto` prefers MSDD. MSDD is offline and slow; never put
  it on the live path. Keep HTTP/pyannote as fallback. Do not re-cluster MSDD
  output with the generic merge/k-means pass.
- Do not block the audio/event loop with model work; use the existing sidecars
  and async boundaries.
- Keep errors user-friendly and logs free of meeting content or secrets.
- Use Tauri paths? There is no Tauri app anymore; use normal service paths and
  environment variables.

## Verification and Privacy

- Run the unit tests, `py_compile` and `bash -n` for changed code.
- Exercise the changed path in the service when behavior changes; report the
  platform, models and hardware used.
- Never commit recordings, transcripts, voiceprints, `running.env`, tokens or
  model weights.
- Do not commit or push without explicit authorization for that action.
