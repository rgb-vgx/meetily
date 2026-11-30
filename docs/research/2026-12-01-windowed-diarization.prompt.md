# 2026-12-01 — Windowed diarization cho meeting >8 speaker — Prompt

- **Trạng thái:** chờ câu trả lời
- **Model/AI:** <điền model đã dùng>
- **File trả lời:** [2026-12-01-windowed-diarization.answer.md](2026-12-01-windowed-diarization.answer.md)
- **Liên quan:** [windowed_diarize.py](../../tools/diar-web/windowed_diarize.py),
  [msdd_diarize.py](../../tools/diar-web/msdd_diarize.py),
  [global_recluster.py](../../tools/diar-web/global_recluster.py)

## Bối cảnh

Service-only local, ưu tiên privacy, GPU RTX 3060 12 GB. Live dùng Nemotron-3
Diarization (8 slot) qua WebSocket speaker tags hoặc C helper; final offline
ưu tiên NeMo MSDD/TS-VAD. Cần đánh giá hướng windowed orchestrator cho >8
speaker, không dùng cloud.

Prototype hiện tại: chia window 20 s, chạy Nemotron từng window, embed segment
bằng ResNet34, merge identity xuyên window với cannot-link. Stress10 (10 người,
206 s): DER 22,9%, 22 global identity, purity 67,7%; kém MSDD (8,0%) và
Nemotron+linker (14,8%).

## Prompt đã gửi

```text
You are a senior speech diarization / meeting-intelligence engineer.
I need a concrete technical review and design for a "windowed orchestrator"
approach to speaker diarization with more than 8 speakers. Use only the context
below; do not assume access to my repository. Do not propose cloud APIs or
sending audio off-device: this must run locally for privacy reasons.

## Product context

- Self-hosted Vietnamese meeting-note service (fork of Meetily, service-only).
- Live path: browser sends 16 kHz mono PCM over WebSocket to a Python service.
- Live diarization: NVIDIA Nemotron-3-Diarization (100M, 8 output speaker slots,
  streaming AOSC/FIFO), either via a local C SDK helper or via the realtime
  WebSocket speaker tags of `nemo-speech serve` (`speaker_diarization=true`).
- Live ASR: faster-whisper large-v3 for final text, Nemotron 3.5 ASR streaming
  for drafts; word-level merge with diarization timestamps.
- Offline/final: large-v3 full-file ASR, final diarization, global speaker
  re-clustering/merge, summary.
- Hardware: one RTX 3060 12 GB. Local-only, no cloud inference.

## Known results (synthetic benchmark, Vietnamese TTS, collar 0.25 s, overlap included)

| System | 3 speakers | 5 speakers | 10 speakers | Notes |
|---|---:|---:|---:|---|
| Nemotron raw diarization | 5.4% DER | 25.8% | 27.9% | 8-slot cap |
| Nemotron + ResNet34 live linker | — | — | 14.8% | split/merge rules |
| Cheap cascade: pyannote VAD + ResNet34 + AHC | 4.1% | 11.7% | 42.4% | no overlap-aware refinement |
| NeMo MSDD/TS-VAD offline | 1.0% | 8.6% | 8.0% | `diar_msdd_telephonic`, pairwise 2-spk composed to 10; 87–344 s for 48–206 s audio |
| Long20 (1,250 s, 10 speakers) | — | — | Nemotron+linker+global re-clustering: 15.8% | MSDD long20 not run |

Speaker embeddings: WeSpeaker ResNet34, enrollment/cross-session linking exists
but one-sample enrollment is weak (4–5 of 13 real recordings matched).
The MSDD checkpoint is telephonic-domain, 2 speakers per pairwise model; it is
slow (RTF ~1.6–1.8 on RTX 3060) and offline only.

## The problem

Live accurate diarization for >8 speakers is not solved:
- Nemotron streaming has a hard 8-slot output head.
- Two Nemotron instances on the same mixed audio do not add capacity; they see
  the same signal and output the same 8 slots. We rejected that idea.
- MSDD is accurate but far too slow for live; it is currently the final offline
  backend.
- The product may accept live approximate labels + accurate final transcript,
  but I want to explore a local windowed orchestrator for live/near-live >8.

## Windowed prototype already built

Algorithm:
1. Split audio into fixed 20 s windows, hop 20 s (no overlap in this first test).
2. Run Nemotron offline per window (`nemo-speech diarize --preset v3-offline`)
   and get local speaker segments (local speaker IDs 1–8).
3. Embed each local segment with ResNet34 (up to 10 s per embedding).
4. Represent each local segment as a vector with identity key
   `(window_index, local_speaker_id)`.
5. Merge these local identities across windows using a constrained centroid
   merge: cosine similarity threshold 0.60–0.68, duration-weighted centroids,
   cannot-link if segments overlap ≥0.5 s.
6. Map merged clusters to global integer speaker IDs and output segments.

Stress10 result (206 s, truth 10 speakers, 3-way overlap):
- 11 windows; 2–5 local speakers per window.
- Global identities: 22 at threshold 0.60 (truth 10).
- DER 22.9%, accuracy 80.0%, purity 67.7%, IDs/truth 4.1.
- Threshold sweep: 0.50 → 14 identities, DER 49.2%; 0.55 → 18 identities,
  DER 33.7%; 0.60/0.65 → 22/25 identities, DER 22.9%.
- Improves over raw Nemotron (27.9%) but worse than Nemotron+linker (14.8%) and
  MSDD (8.0%): cross-window linking over-splits, and fixed windows do not
  guarantee ≤8 active speakers.
- This prototype is offline; no live latency was measured.

## Constraints / assumptions

- Must remain local; no cloud.
- Live path must stay within ~1 s–few seconds latency if possible; near-live
  (e.g., labels delayed 10–30 s) may be acceptable for some UI modes.
- Final transcript can use a slower offline pass.
- We do not have a 16-speaker real gold set yet; only synthetic 10-speaker and
  small real recordings. Assume we can build a 16-speaker synthetic/real test.
- Enrollment may be available for some participants, but not guaranteed.
- Nemotron cannot represent >8 concurrent speakers inside a window.
- MSDD is available but offline/slow; a local cascaded pipeline is possible but
  not built.

## Questions I need answered

1. Critique the windowed approach. Is fixed time windowing + cross-window
   identity linking the right architecture for >8 speakers, or should we build
   a real streaming cascade (VAD + online embedding + online clustering +
   target-speaker VAD)? Be concrete about failure modes.

2. Window selection:
   - How should we choose windows that contain at most 8 active speakers without
     ground truth?
   - What active-speaker-count / overlap detector would you use locally?
   - Window length, hop, overlap, and boundary handling for a 20–60 minute
     meeting?
   - What should happen when a window genuinely has >8 concurrent speakers?

3. Global identity linking:
   - Propose a concrete algorithm (pseudocode) for linking local speaker
     identities across windows using embeddings, temporal continuity, overlap
     cannot-link, enrollment, and cluster quality.
   - How do we avoid both over-splitting (our current 22 identities for 10
     speakers) and over-merging?
   - How should we handle local labels that are permuted per window?
   - Can MSDD or a lightweight TS-VAD be used only on ambiguous windows rather
     than the whole meeting?

4. Live vs near-live:
   - Is any version of this viable live (sub-2 s), or is it inherently
     near-live/offline? What is the realistic latency budget?
   - How would incremental updates and label revision work without confusing
     the UI?
   - Would you run Nemotron on rolling windows, keep one stream per window, or
     something else?

5. Evaluation:
   - Design the evaluation for a 16-speaker benchmark: DER, SCA/MAE, identity
     switch rate, boundary error, overlap handling, latency, window-overload
     rate.
   - What synthetic/real test design would expose over-splitting and
     over-merging?
   - Which baseline should we compare against (Nemotron+linker, MSDD, pyannote,
     cascaded)?

6. Recommendation:
   - Give a phased plan (prototype → benchmark → production) with concrete
     algorithms, parameters, and experiments.
   - Rank the options: fixed-window orchestrator, rolling-window orchestrator,
     online cascaded pipeline, MSDD-on-ambiguous-windows, other local approach.
   - State what you would do first and why.

## Output format

Please answer with:
- A short verdict on the windowed idea.
- Architecture recommendation and pseudocode.
- Concrete parameters to try and ablation experiments.
- Expected failure modes and mitigations.
- A 3-phase implementation/benchmark plan.
- Any assumptions you would challenge.
```
