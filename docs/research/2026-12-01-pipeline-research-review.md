# 2026-12-01 — Đánh giá research pipeline-improvement

- **Nguồn:** [pipeline-improvement-research.md](../pipeline-improvement-research.md)
- **Trạng thái:** đã đọc, chấp nhận một phần vào roadmap
- **Liên quan:** [windowed Q&A](2026-12-01-windowed-diarization.prompt.md),
  [windowed answer](2026-12-01-windowed-diarization.answer.md)

## Kết luận ngắn

Báo cáo chất lượng tốt, bám code và paper. Nó củng cố chẩn đoán của hướng
windowed: **identity linking đang là bottleneck**, chưa phải window length.
Không nên đổi model ngay; nên sửa correctness của live/final identity trước.

## Điểm đúng và đáng làm

1. **HTTP live bỏ qua linker/enrollment** — đúng, đây là lỗ hổng lớn nhất.
2. **Mất tên enrollment sau final diarization** — đúng, đặc biệt với MSDD/HTTP
   thay `state["diar"]` bằng ID mới.
3. **Append-only live turns** — đúng; cần revision để tránh turn cũ/trùng.
4. **Linker chưa bám paper** — clean embedding span, change-point, fold-back.
5. **Front-end chưa A/B** — browser NS/AGC/AEC + server normalize có thể double
   AGC và làm hại ASR/diar.
6. **TFAF-lite / không ép speaker count** — đúng hướng cho global/windowed
   linking; `k = identities + 2` hiện tại có thể over/under-split.
7. **Metric còn thiếu** — tcpWER/cpWER, SCA/MAE, hallucination suite.

## Điểm cần kiểm chứng

- Số liệu paper (Slots Are Not Speakers, TFAF, VietASR, SE/NS) lấy từ domain
  khác; chỉ dùng chọn hướng, không dùng làm kỳ vọng tuyệt đối.
- “Linker luôn bật +0.57 DER dưới cap” cần A/B; stress10 10 người linker lại
  cải thiện mạnh (27,9 → 14,8).
- VietASR-68M/Nemotron offline final/MSDD telephonic cần benchmark thật trước
  khi đổi default.
- Một số line number trong báo cáo có thể lệch sau các commit gần đây.

## Thứ tự thực hiện đề xuất

1. P0.1 linker + enrollment cho HTTP live.
2. P0.6 rematch enrollment sau final diarization.
3. P0.5 revision turn (thay vì append-only).
4. P0.8/P0.9 A/B browser NS/AGC và double AGC.
5. P0.2–P0.4 linker clean embedding/change-point/fold-back.
6. P1.3 final diarizer A/B; P1.4 TFAF-lite; metric MeetEval.


## Trạng thái triển khai (2026-12-01)

- `c565c86` — P0.1 linker + enrollment cho HTTP live; P0.5 revision turn; P0.6 rematch enrollment sau final.
- `b32f90f` — P0.4 fold-back 15 s (12 → 10 identities, purity 80,7 → 84,8 trên long20); P0.2 clean-embedding opt-in, A/B không cải thiện nên tắt.
- `89acdd9` — P0.3 change-point split opt-in; long20 hơi tệ hơn nên tắt.
- `216873b` — P0.8/P0.9 `FW_NORMALIZE_LEVEL` A/B và log NS/AGC/AEC thực tế của browser.
- P0.7: `FW_VAD_GATE=1` lọc cửa sổ low-RMS trước Whisper (silence/noise: 0 ASR event).
- P1.3: thêm backend `REFINE_DIARIZER=nemotron` (full-file, `--preset v3-offline`).
  Đo trên stress10/long20: DER 31,2/27,5; purity 86,9/87,6; chỉ 8 identity (chạm
  cap slot). Nhanh (RTF 0,003) nhưng kém MSDD (8,0) và live+linker (14,8) nên
  chỉ là lựa chọn opt-in, `auto` không chọn.
- P1.14: `benchmark/scripts/eval_wordspeaker.py` tính cpWER (Hungarian, khớp
  brute force trong unit test), tcpWER xấp xỉ theo cửa sổ 30/60 s, SCA/MAE.
  Stress10 (ASR small, cùng word): cpWER MSDD 48,2 % < live+linker 53,8 % <
  full-file Nemotron 61,3 %; nemo_full chỉ 8 identity nên mất 2 người.
- P1.4: mode `RECLUSTER_MODE=partition` (TFAF-lite): quét k, chọn silhouette
  cosine cao nhất, rồi merge cụm đồng xuất hiện giữa các partition. Kết quả
  âm tính trên long20: silhouette tăng đơn điệu theo k nên sweep chọn k=11,
  DER 20,5 / purity 90,1 / 10 identity, kém `kmeans` (DER 15,8, 11 identity,
  purity 90,1). Giữ opt-in, `auto` vẫn dùng kmeans.
- P1.7/P1.8: enrollment dùng top-2 similarity trung bình, thêm điều kiện
  `ENROLL_MIN_SPEECH_S`; AS-Norm cohort = identity khác trong session, opt-in vì
  bộ private chỉ có 2 người × 1 mẫu nên chưa A/B được.
- P1.9/P1.13: điểm khớp enrollment hiện trong tooltip UI; từ ambiguous có
  probability < `WORD_AMBIGUOUS_MIN_PROB` (0,4) để trống thay vì gán speaker.
- P1.10: ngưỡng hallucination thành env (`FW_NO_SPEECH_THRESHOLD`,
  `FW_LOGPROB_FLOOR`, `FW_COMPRESSION_MAX`, `FW_WORD_CONF_FLOOR`) + script sweep;
  silence/noise vẫn 0 event ở mọi mức nên giữ default.
- P1.17: VietASR-68M gốc chỉ có checkpoint icefall; dùng bản export sherpa-onnx
  86M (Apache-2.0). Stress10: WER 34,1 % vs large-v3 18,1 %, RTF 0,014 CPU. Không
  thay backend.
- P1.15/P1.16: thêm `OFFLINE_DENOISE=afftdn` (chỉ offline ASR) + sweep `nr`.
  Kết quả trên `vi_4spk_noisy_90` (large-v3): gốc 33,6 %, nr=6 34,4 %, nr=12
  35,9 %, nr=18 33,6 % — không cải thiện, giữ tắt mặc định.
- P1.18: `OFFLINE_HOTWORDS`/`LLM_HOTWORDS` chọn term bằng LLM nhưng bắt buộc
  xuất hiện nguyên văn trong ngữ cảnh; vẫn mặc định tắt vì đã đo được hiện tượng
  Whisper echo danh sách hotword.
- P1.11: `OFFLINE_ACTIVITY_GATE` (opt-in) bỏ entry ASR low-confidence nằm xa
  mọi turn diarization > `OFFLINE_ACTIVITY_PAD_S`; text confidence cao không bị
  bỏ vì diar có thể sót tiếng nói.
- Đã xử lý xong toàn bộ P0 và P1 (trừ các mục cần dữ liệu/hạ tầng riêng: P1.17
  bản VietASR gốc cần icefall, AS-Norm cần bộ cross-session nhiều mẫu hơn).
