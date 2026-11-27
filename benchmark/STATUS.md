# P0–P3 status

## P0 — completed where data allows

- **Cross-session enrollment**: tested 13 real recordings with ResNet34 enrollment vectors.
  - Threshold 0.55: 4/13 recordings matched an enrolled name.
  - Threshold 0.45: about 5/13; lower score false negatives remain.
  - Result: `results/pipeline/cross_session.json`.
  - Action: collect 2–3 samples/person with the same microphone before production.
- **Entity/action-item benchmark**: large-v3 on stress10.
  - Terms 14/18 (77.8%), numbers/dates 7/10 (70%), action keywords 6/10 (60%).
  - Result: `results/asr/entities.json`.
- **Vietnamese Meeting Gold Set**: blocked — requires 4–6 h consented real audio + human annotation. Plan below.

## P1 — completed

- **Long meeting 20 min**: 9 identities (truth 10), DER 26.3%, purity 84.8%, word attribution 84.2%, re-entry 70%. Long-form drift confirmed.
- **Reverb/far-field simulation**: Nemotron DER 21.38% over 9 clips; large-v3 WER 18.1→22.2% (stress10), 29.0→39.7% (noisy).
- **Ambiguity-aware word attribution**: 25 entries/233 words ambiguous, 0 unknown; accuracy 96.3%; UI badge.
- **GPU profile**: peak 4.804 GB / 12 GB, 100% utilization for diar + large-v3 + embedding.
- **Global re-clustering experiment**: naive k-means k=10 worsened long20 (DER 43.7%, attribution 64.9%); not production-ready. Need prototype/cannot-link/quality filtering.

## P2 — MOSS completed, Qwen blocked

- **MOSS-Transcribe-Diarize**: clean download completed at `/mnt/data/models/moss-transcribe-diarize`; stress10 DER 9.9%, text WER 21.8%; hybrid with large-v3: DER 8.4%, word attribution 94.9%. Over-splits to 12 speakers on stress10.
- **Qwen3-ASR**: benchmarked 0.6B/1.7B (transformers backend). 1.7B clean 13.1% WER, stress10 28.1%; 0.6B stress10 65.5%. Not a drop-in replacement for large-v3 on complex meetings.
- **Nemotron-3.5-Transcribe-30B**: skipped; 12 GB GPU is insufficient.

## P3 — blocked

- Fine-tuning/LoRA requires 10–30 h real meeting audio with verified transcripts, speaker labels, and a held-out set split by meeting/speaker. Current data is synthetic or too small. Plan: `P3_FINETUNE_PLAN.md`.

## Best current pipeline

Nemotron-3-Diarization + ResNet34 linker/enrollment + large-v3 ASR + ambiguity-aware word attribution + offline large-v3 refine + summary.

For meetings >20 min, add global speaker resolution/offline re-clustering before production.
