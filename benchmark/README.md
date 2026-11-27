# Benchmark — Meeting-note pipeline

Bộ benchmark khó cho pipeline meeting-note tiếng Việt, chạy trên dữ liệu tổng hợp trong `test/synthetic/` và các bản ghi thật trong `test/private/recordings/`.

## Cấu trúc

- `suites/manifest.json` — mô tả 6 suite S1–S6.
- `scripts/run_nemotron.py` — chạy Nemotron-3 diarization.
- `scripts/run_diarizen.py` — chạy DiariZen meeting-base.
- `scripts/eval_der.py` — tính DER bằng pyannote.metrics.
- `scripts/run_asr.py` — benchmark ASR: large-v3, PhoWhisper, Nemotron 3.5 0.6B.
- `scripts/run_reverb_asr.py` — ASR trên suite reverb/far-field.
- `scripts/cross_session.py` — cross-session enrollment score trên bản ghi thật.
- `scripts/long_meeting.py` — pipeline trên meeting 20 phút.
- `scripts/eval_entities.py` — entity/action-item recall từ ASR text.
- `scripts/profile_gpu.py` — peak VRAM/GPU utilization khi chạy đồng thời.
- `scripts/run_moss.py` — MOSS-Transcribe-Diarize local (2 hard clip).
- `scripts/run_qwen_asr.py` — Qwen3-ASR-0.6B/1.7B (`PYTHONPATH=/tmp/qwen-asr-deps`).
- `scripts/moss_pipeline.py` — MOSS diarization + large-v3 ASR hybrid.
- `results/diarization/` — RTTM, timing, `der.json`.
- `results/asr/` — `asr.json`, output Nemotron.
- `results/pipeline/` — kết quả stress 10 speaker.
- `results/asr/reverb.json` — kết quả ASR reverb/far-field.
- `results/diarization/moss_local/` — MOSS local RTTM/text.
- `results/asr/qwen3_asr*.json` — Qwen3-ASR 0.6B/1.7B results.
- `REPORT.md` — kết quả và khuyến nghị.

## Chạy lại

```bash
python3 benchmark/scripts/run_nemotron.py
/tmp/diarizen-venv/bin/python benchmark/scripts/run_diarizen.py
/tmp/pyannote-venv/bin/python benchmark/scripts/eval_der.py
$HOME/.local/share/meetily-fw-venv/bin/python benchmark/scripts/run_asr.py
```

Một số model không chạy lại được trên máy này: Sortformer/MOSS thiếu weights/runner; Nemotron-3.5-Transcribe-30B cần GPU 48–80 GB. Các kết quả Sortformer/MOSS trong báo cáo là output lưu trữ từ benchmark trước, không cùng đầy đủ suite.
