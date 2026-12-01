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

After stop: large-v3 offline ASR -> final diarization. With
`REFINE_DIARIZER=auto` (default), the service prefers NeMo MSDD/TS-VAD when its
venv is available, then `POST /v1/audio/diarizations`, then pyannote. MSDD is
the accurate offline path for meetings with more than eight speakers; it is
slow and runs only after stop. Then constrained global speaker re-clustering
(`merge` for short sessions, greedy k-means for sessions >= 15 minutes) ->
refined transcript -> summary.

Optional `LLM_NAMING=1` asks the configured LLM for evidence-backed speaker
names; it never edits transcript text or overrides enrollment names.

Enrollment matching (`ENROLLMENTS_FILE`, `enrollments.json`):

- Multi-sample: each name can keep up to 5 vectors; matching scores the mean of
  the top-2 similarities (single-sample names fall back to their one vector).
- `ENROLL_MIN_SPEECH_S` (default 2.0) — identities with less speech are not
  named yet; the live path retries as the centroid improves.
- `ENROLL_ASNORM=1` + `ENROLL_ASNORM_THRESHOLD` (default 1.0) — AS-Norm scoring
  with the other session identities as cohort. Opt-in: the private
  cross-session set has two speakers and one sample each, so it cannot be A/B
  measured yet.
- `ENROLL_THRESHOLD`/`ENROLL_MARGIN` still gate accept vs ambiguous; ambiguity
  never produces a name.
- The UI shows the enrollment score in the speaker badge tooltip.

ASR hallucination thresholds are env-configurable instead of hard-coded:
`FW_NO_SPEECH_THRESHOLD` (0.6), `FW_LOGPROB_FLOOR` (-1.0),
`FW_COMPRESSION_MAX` (2.4), `FW_WORD_CONF_FLOOR` (0.45). Sweep them with
`benchmark/scripts/calibrate_hallucination.py`; on the silence/noise clips both
the energy gate and faster-whisper's own VAD already produce zero events, so
the defaults stay unchanged.

Word attribution: `WORD_AMBIGUOUS_MIN_PROB` (default 0.4) leaves an ambiguous
overlap/boundary word unattributed when its ASR probability is low, instead of
forcing it onto a speaker.

Offline refinement options (all opt-in):

- `OFFLINE_DENOISE=afftdn` runs ffmpeg `afftdn` before the final ASR pass only;
  diarization and embeddings keep the original audio. `OFFLINE_DENOISE_NR`
  (dB, default 12) is the strength knob, `OFFLINE_DENOISE_NF` the noise floor.
  Measured on `vi_4spk_noisy_90` with large-v3: original WER 33.6 %, nr=6
  34.4 %, nr=12 35.9 %, nr=18 33.6 % — no win, so it stays disabled by
  default (`benchmark/results/asr/denoise_ab.json`).
- `OFFLINE_HOTWORDS=1` passes glossary terms to the decoder as hotwords;
  `LLM_HOTWORDS=1` additionally asks the LLM for up to
  `OFFLINE_HOTWORDS_MAX` (default 15) terms. Every LLM term must appear
  verbatim in the session context, and hotwords remain off by default because
  faster-whisper was measured echoing a word list instead of transcribing.
- `OFFLINE_ACTIVITY_GATE=1` drops low-confidence final ASR entries that sit
  more than `OFFLINE_ACTIVITY_PAD_S` (default 0.5 s) from any diarization turn.
  High-confidence text is never dropped because diarization can miss speech,
  so the ASR still does not get to invent speech on its own.

Offline MSDD configuration:

- `REFINE_DIARIZER=auto|msdd|http|pyannote|nemotron|none` — final backend.
  `auto` runs MSDD when `expected_speakers > MSDD_AUTO_MIN_SPEAKERS`
  (default 8) or the session is at least `MSDD_AUTO_MIN_SECONDS` (default
  600 s); otherwise it uses HTTP/pyannote. `MSDD_AUTO_ALWAYS=1` forces MSDD for
  every session. `nemotron` runs the same GGUF as the live path over the whole
  file with `--preset v3-offline`; it is fast (RTF ≈ 0.003 on a 12 GB GPU) but
  limited to 8 slots and measured worse than MSDD/linker, so it is opt-in only.
- `MSDD_PYTHON` — NeMo 2.6 venv python (default
  `~/.local/share/meetily-msdd-venv/bin/python`).
- `MSDD_SCRIPT` — `tools/diar-web/msdd_diarize.py`.
- `MSDD_MODEL` / `MSDD_VAD_MODEL` — `diar_msdd_telephonic` /
  `vad_multilingual_marblenet`.
- `MSDD_MAX_SPEAKERS`, `MSDD_TIMEOUT`, `MSDD_DEVICE`.
- `MSDD_AUTO_ALWAYS`, `MSDD_AUTO_MIN_SPEAKERS`, `MSDD_AUTO_MIN_SECONDS`.
- While MSDD runs, the service sends a status heartbeat every 10 s with elapsed
  time and an estimated percentage.
- The MSDD venv needs NeMo 2.6 (NeMo 3 removed MSDD), `numpy>=2` and
  `pyarrow>=20`; first run downloads the checkpoints to `~/.cache/torch/NeMo`.
- MSDD output is already a trained global/overlap-aware pass, so the service
  skips the generic merge/k-means re-clustering for MSDD results.

Full-file Nemotron-3 configuration (`REFINE_DIARIZER=nemotron`):

- `NEMO_SPEECH_BIN` — `nemo-speech` CLI (default
  `~/.local/share/nemo-speech/bin/nemo-speech`).
- `NEMO_DEVICE` — `cuda`/`cpu` (default `cuda`).
- `NEMO_FINAL_PRESET` — `v3-offline` by default; empty string disables the flag.
- `NEMO_FINAL_TIMEOUT` — minimum timeout in seconds (default 1800); the service
  scales it as `duration × 3 + 300` for long recordings.

Measured on the synthetic stress10 (206 s, 10 speakers) and long20 (1,250 s)
sets: DER 31.2 / 27.5, purity 86.9 / 87.6, 8 identities on both. Live
Nemotron + linker reaches DER 14.8 on stress10 and MSDD 8.0, so the full-file
Nemotron pass is a latency/memory fallback, not the accuracy default.

Global re-clustering modes (`RECLUSTER_MODE`):

- `auto` — `merge` for short sessions, `kmeans` from
  `RECLUSTER_KMEANS_MIN_SECONDS` (default 900 s).
- `merge` — centroid merge only.
- `kmeans` — global re-cluster with `k = identities + RECLUSTER_KMEANS_EXTRA`
  (or the expected speaker count).
- `partition` — TFAF-lite: sweeps k, picks the best cosine silhouette, then
  merges clusters that co-occur across the candidate partitions
  (`RECLUSTER_PARTITION_CONSENSUS`, default 0.6). Opt-in only: on long20 the
  silhouette rises monotonically with k, so it lands at k=11 and reaches DER
  20.5 / purity 90.1 / 10 identities, while `kmeans` reaches DER 15.8 with 11
  identities and the same purity. Measured in
  `benchmark/results/pipeline/long20_partition_largev3.json`.

### Windowed orchestrator prototype

For local experiments with >8 speakers, `windowed_diarize.py` splits audio into
short windows, runs Nemotron per window, embeds local segments with ResNet34 and
links identities across windows:

```bash
./tools/diar-web/run_windowed.sh \
  --audio test/synthetic/diar-bench/clips/stress10.wav \
  --truth test/synthetic/diar-bench/clips/stress10.rttm \
  --window-seconds 20 --merge-threshold 0.60
```

Stress10 result: DER 22.9%, 22 global identities (truth 10) at threshold 0.60.
It beats raw Nemotron on this clip but is worse than MSDD (8.0%) and the
Nemotron+linker pipeline (14.8%): cross-window identity linking over-splits.
The prototype is local-only and not on the live path; it is useful for testing
active-window splitting and global linking ideas.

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

OpenAI-style file diarization API (served by `nemo-speech serve`):

```bash
# 127.0.0.1:8092 is the default NEMO_ASR_PORT started by running.sh.
curl -sS -X POST http://127.0.0.1:8092/v1/audio/diarizations \
  --form-string "mode=streaming" \
  -F "file=@meeting.wav;type=audio/wav"
```

Response:

```json
{"segments": [{"start": 1.371, "end": 8.959, "speaker": 1}]}
```

- `mode=offline` is limited to about 6 minutes per request by the Nemotron
  diarization position limit; use `mode=streaming` for meeting-length audio.
- With `--diar-model /path/Nemotron-3-Diarization.q8_0.gguf` the endpoint keeps
  up to 8 speaker slots. The bundled Sortformer model is 4-speaker only.
- Add `--api-key KEY` to `nemo-speech serve` and set
  `DIARIZATION_API_KEY=KEY` for the diar-web client.
- The benchmark smoke test can use this endpoint directly:

```bash
PYTHONPATH=benchmark/scripts /tmp/vieneu-venv/bin/python -m meeting_dataset.pilot_eval \
  --dataset-root test/synthetic/meeting-tts-20261130 --meetings mtg_004 \
  --diar-url http://127.0.0.1:8092
```

`--diar-mode auto` uses offline for <=5 minutes and streaming for longer audio.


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

Word-level speaker metrics (cpWER, windowed tcpWER, SCA/MAE) run without
MeetEval or torch:

```bash
python3 benchmark/scripts/eval_wordspeaker.py \
  --ref-json test/synthetic/diar-bench/clips/stress10.json \
  --rttm /tmp/nemo_final_stress10.rttm \
  --asr-json /tmp/stress10.asr.json \
  --out benchmark/results/pipeline/stress10_wordspeaker.json
```

`tcpwer_w30`/`tcpwer_w60` are independent per-window cpWER values, not a
bit-identical MeetEval tcpWER. On synthetic stress10 with the same ASR words,
cpWER is MSDD 48.2 %, live Nemotron + linker 53.8 %, full-file Nemotron 61.3 %
(8 slots collapse two speakers); see
`benchmark/results/pipeline/stress10_wordspeaker.json`.

Vietnamese-specialist ASR (P1.17) needs a venv with `sherpa-onnx`:

```bash
python3 benchmark/scripts/run_vi_asr.py --engine sherpa \
  --model-dir ~/.local/share/vi-asr-sherpa \
  --audio test/synthetic/diar-bench/clips/stress10.wav \
  --ref-json test/synthetic/diar-bench/clips/stress10.json
```

Measured on synthetic stress10 (TTS voices, same text): Whisper large-v3 WER
18.1 % vs the 86M Vietnamese zipformer 34.1 % (RTF 0.014 on CPU). The
Vietnamese model is much faster but less accurate on this set, so large-v3
stays the offline ASR.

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
