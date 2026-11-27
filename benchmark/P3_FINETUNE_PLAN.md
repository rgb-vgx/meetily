# P3 — fine-tune/LoRA plan (blocked until data exists)

Do not start yet. Minimum data:
- 10–30 h real Vietnamese meeting audio.
- Human-verified transcripts, speaker labels, entity/action annotations.
- Independent test set split by meeting and speaker.

Steps:
1. Build clean train/dev/test manifests; freeze test.
2. Establish large-v3 + glossary baseline on holdout.
3. Add non-speech positives to reduce silence hallucination; verify no recall loss.
4. LoRA fine-tune on domain terms/accents; compare N-WER, O-WER, entity recall, CER.
5. Evaluate speaker attribution separately; ASR fine-tune must not worsen diarization.
6. Accept only if improvements are significant on holdout and do not increase hallucination.

Do not fine-tune on TTS-only data or evaluate on the tuning set.
