# Nghiên cứu cải thiện pipeline meeting-note (12/2026)

Tài liệu này tổng hợp: (1) hiện trạng pipeline trong repo, (2) các điểm yếu tìm thấy
trong code, (3) kết quả nghiên cứu paper liên quan, và (4) đề xuất cải thiện theo
thứ tự ưu tiên kèm thí nghiệm/tiêu chí nghiệm thu.

Mọi kết luận dưới đây dựa trên code hiện tại của nhánh `service-only` và các paper
được trích dẫn ở cuối. Số liệu baseline lấy từ `benchmark/REPORT.md`,
`benchmark/STATUS.md` và `benchmark/results/`.

---

## 0. TL;DR — 5 việc đáng làm nhất

1. **HTTP live đang bỏ qua speaker linker và enrollment.** `LIVE_DIAR_MODE=http`
   (mặc định) chỉ đưa speaker tag thô 1..8 từ realtime ASR vào UI; linker chỉ chạy
   ở chế độ `helper`. Đây là lỗ hổng lớn nhất giữa "kiến trúc đã benchmark" và
   "kiến trúc đang chạy".
2. **Enrollment name bị mất sau final re-diarization.** Khi stop, diarization cuối
   thay `state["diar"]` bằng id mới (MSDD/HTTP/pyannote) không có `speaker_name`;
   `merge_speakers` vì thế không còn tên đã đăng ký. Chỉ `LLM_NAMING=1` mới có thể
   khôi phục, và nó không dùng voiceprint.
3. **Linker nên bám sát paper "Slots Are Not Speakers".** Repo đã dùng đúng ý tưởng
   (bank + relink margin + cannot-link + split khi hết slot) nhưng còn khác paper ở
   chỗ: embed cả segment lẫn overlap, không chọn frame "sạch", không cắt
   change-point, không có fold-back 15 s. Đây là các thay đổi nhỏ, đo được.
4. **Front-end đang bị bỏ ngỏ.** Browser bật mặc định `echoCancellation`,
   `noiseSuppression`, `autoGainControl`; server lại chuẩn hoá mức lần nữa. Chưa có
   A/B nào. Paper cho thấy SE/NS có thể làm WER của Whisper *tệ hơn* dù metric chất
   lượng đẹp hơn. Cần A/B trước khi thêm dereverb/denoise.
5. **Thiếu metric đúng cho multi-talker.** Repo đang đo WER + word attribution tự
   chế; nên thêm `tcpWER/cpWER` (MeetEval), SCA/MAE (speaker count), và bộ
   hallucination silence/music/non-speech. Không có các metric này thì khó biết cải
   tiến nào thực sự có lợi.

---

## 1. Hiện trạng pipeline (theo code)

### 1.1. Live

```
Browser mic
  → AudioWorklet 16 kHz (tools/diar-web/static/worklet.js)
  → WSS float32
  → nemo-speech realtime WS (speaker tags, Nemotron-3 8 slot)   [LIVE_DIAR_MODE=http]
     hoặc nemo-diar-helper C SDK                                [LIVE_DIAR_MODE=helper]
  → faster-whisper large-v3 (20 s window) + partial small
  → word-level merge (server.py: merge_speakers/_merge_words)
  → UI
```

- Chọn nguồn live: `server.py:2357` (`LIVE_DIAR_MODE == "http" ...`).
- HTTP live: `relay_streaming_asr` (`server.py:2143`) nhận `speaker_diarization=true`
  và biến word tag thành turn qua `_speaker_turns_from_words` (`server.py:2021`),
  ghi vào state bằng `_merge_live_turns` (`server.py:2048`).
- Helper live: `read_helper` (`server.py:860`) chạy `SpeakerLinker.label` rồi mới ghi
  state; đây là nơi duy nhất hiện áp dụng linker + enrollment.
- Word attribution: `_speaker_span` (`server.py:669`), `merge_speakers`
  (`server.py:790`), hằng số `WORD_MIN_OVERLAP=0.30`, `WORD_AMBIGUOUS_SECOND=0.25`
  (`server.py:309-310`).

### 1.2. Sau khi stop

```
WAV 16 kHz (WavRecorder)
  → large-v3 offline (offline_refine.py, Silero VAD windows)
  → final diarization:
       MSDD/TS-VAD (msdd_diarize.py)  nếu đủ dài/nhiều speaker
       → HTTP /v1/audio/diarizations  (nemo-speech)
       → pyannote 3.1
  → global re-clustering (global_recluster.py) trừ khi MSDD
  → merge words → optional LLM naming → summary
```

- Quyết định MSDD: `_should_use_msdd` (`server.py:1027`) với
  `MSDD_AUTO_MIN_SPEAKERS=8`, `MSDD_AUTO_MIN_SECONDS=600`.
- Re-cluster: `recluster_vectors` (`global_recluster.py:571`), `_choose_k`
  (`:560`), `merge_identity_vectors` (`:251`).
- LLM naming: `llm_enrich.py`, evidence-constrained.

### 1.3. Baseline đáng nhớ

| Hạng mục | Kết quả |
|---|---|
| Nemotron-3 diarization, 9 clip | weighted DER 21.38%; miss 11.24; FA 2.50; confusion 7.64 |
| stress10 (206 s, 10 spk) | DER 14.8%; purity 92.1%; word attribution 96.3%; re-entry 100% |
| long20 (1,250 s, 10 spk) | trước recluster: DER 26.3%, attribution 84.2%, re-entry 70%; sau recluster: DER 15.8%, attribution 93.9%, identities 11 (truth 10) |
| Noisy `vi_4spk_noisy_90` | DER 39.0%, trong đó **miss 29.5%**, confusion 7.5% |
| Reverb `stress10_reverb` | DER 32.9%, **confusion 21.5%** (clean 13.8%) |
| ASR large-v3 | clean 11–18% WER; noisy 29%; reverb +4–10 điểm |
| Enrollment cross-session | 4/13 recording match ở threshold 0.55; ~5/13 ở 0.45 |

Hai kết luận quan trọng rút ra từ bảng này:

- **Noise làm mất speech (miss)**, không phải nhầm speaker. Muốn giảm phải cải
  thiện VAD/level/front-end hoặc hạ ngưỡng hoạt động của diarizer.
- **Reverb làm tăng confusion gấp rưỡi.** Muốn giảm phải cải thiện embedding
  (sạch hơn, dereverb) hoặc clustering/linker.

---

## 2. Điểm yếu cụ thể trong code

| # | Vị trí | Vấn đề | Tác động |
|---|---|---|---|
| G1 | `server.py:2143` `relay_streaming_asr` | Không nhận `linker`/`audio`; turn HTTP được append thô | Live mặc định chỉ có slot 1..8, không enrollment, không vượt cap 8 |
| G2 | `server.py:790` `merge_speakers` | Tên lấy từ `state["diar"]`; final pass thay diar bằng id mới không tên | Mất tên đã đăng ký trong refined transcript |
| G3 | `speaker_linker.py:328` `label` | Embed toàn bộ segment, kể cả vùng overlap | Embedding bị nhiễu, bank bị poison |
| G4 | `speaker_linker.py:24` | Threshold 0.50/0.75, không fold-back, không change-point | Khác paper; có thể over-count hoặc split muộn |
| G5 | `server.py:2048` `_merge_live_turns` | Chỉ append, không revision | Turn bị sửa từ ASR có thể sinh bản trùng/ cũ |
| G6 | `global_recluster.py:560` | k = identities + 2; không ước lượng speaker count; merge threshold cố định | Long meeting có thể over/under-split |
| G7 | `enrollment.py:match` | 1 vector tốt nhất, threshold cố định, không chuẩn hoá cohort/duration | Cross-session 4/13 |
| G8 | `static/app.js:745` + `fw_helper_vad.py:146` | Browser AGC/NS/AEC bật mặc định; server normalize_level thêm gain | Double AGC, có thể hại ASR/diar |
| G9 | `server.py:2078` `_http_diarize_wav` | Đọc cả WAV + dựng body multipart trong RAM | Spike RAM với file 1–3 h |
| G10 | `server.py:669` `_speaker_span` | Borrow speaker gần nhất trong 1 s | Có thể gán sai nhưng đã đánh dấu ambiguous |
| G11 | benchmark | Chưa có tcpWER/cpWER/SCA; hallucination suite nhỏ | Khó đánh giá đúng multi-talker |
| G12 | `msdd_diarize.py` | `diar_msdd_telephonic` là model telephone | Domain mismatch với meeting far-field |
| G13 | `audio_ring.py` | Ring 180 s | Linker live chỉ thấy 3 phút gần nhất (chấp nhận được, nhưng cần biết) |

---

## 3. Nghiên cứu paper và đề xuất theo tầng

### 3.1. Streaming diarization và speaker linker

**Paper chính**

- *Slots Are Not Speakers: Training-Free Speaker Linking for Frozen Streaming
  Diarizers* (arXiv 2610.28053). Slot là "làn" chứ không phải người. Linker causal
  chỉ relabel, không đổi activity. Trên 1.418 session:
  - 4-slot host trên cap: DER 36.8 → 22.6 (giảm hoàn toàn ở confusion).
  - Dưới cap: −0.08 DER (không đổi).
  - Nemotron-3 (8 slot) + linker: 21.86 → 19.74 trên cap; dưới cap **tăng**
    12.83 → 13.40 (+0.57) — cái giá của linker luôn bật.
  - Courtroom 5–23 speaker: cpWER 82.7 → 24.4.
  - Recipe: chọn 60% frame "tinh khiết" (một slot active), cắt stretch khi cosine
    với centroid < 0.40, embed TitaNet-large, link khi cosine ≥ 0.60, relink margin
    0.15, cannot-link khi 2 slot cùng active > 2 s, fold-back chỉ emit identity mới
    sau 15 s speech hoặc > 10 stretch.
- *eDIAR: Training-Free Open-Speaker Streaming Diarization for Long Meetings via
  e-means* (arXiv 2611.18529). Ghép slot head với clustering:
  - Chỉ split slot khi **tất cả 8 slot đã dùng** (capacity-aware).
  - Re-cluster trong cửa sổ 90 s; nhãn được revision trong 10 s rồi đóng băng.
  - Slot-anchored id + Hungarian matching giữ identity ổn định qua meeting dài.
  - e-means nhanh hơn Lloyd nhiều lần; 1,16 M frame trong vài giây CPU.
  - 20 speaker: DER 66 → 44% (Nemotron-3), 81 → 44% (Sortformer).
  - Meeting 1 h: Streaming Sortformer 23% → 57% sau 45 phút; slot head + bounded
    window giữ ổn định.
- *Nemotron 3 Diarization* (arXiv 2611.12246). Model đang dùng:
  - 8 slot, latency 30.4 / 1.04 / 0.32 s; DER AMI-SDM 11.14 / 12.80 / 12.95.
  - AOSC 264 frame; phantom loss giảm over-count.
  - Kết luận thực dụng: dùng profile 30.4 s cho offline, 1.04 s cho live.
- *FASTDIAR* (arXiv 2610.02941) và *Speaker Tracking* (arXiv 2610.05693) cho hướng
  frame-level encoder/segment-online nếu sau này cần thay linker.

**Đề xuất**

- **P0.1 — Đưa linker vào HTTP live.** Truyền `linker` + `audio` vào
  `relay_streaming_asr`; với mỗi `completed` event, biến word thành turn, embed
  turn từ `AudioRing`, gọi cùng logic `_assign`, gắn `speaker`/`speaker_name`, rồi
  merge. Nếu linker không có, giữ slot thô. Đây là thay đổi gọn trong
  `server.py` + `speaker_linker.py`, không đổi protocol.
- **P0.2 — Embedding chỉ trên phần "sạch".** Trước khi embed một segment, trừ các
  khoảng thời gian có slot khác active (overlap); nếu phần còn lại < 0.5 s hoặc
  < 40% segment thì bỏ qua (hoặc đánh dấu low-confidence). Cập nhật bank chỉ từ
  segment sạch. Tương ứng bước "Select" của paper, không cần posterior.
- **P0.3 — Change-point trong segment dài.** Với segment > 6–8 s, embed 2–3 cửa sổ
  con (1.5 s, hop 0.5 s); nếu cosine với centroid của stretch < 0.40 thì cắt và
  relabel từng stretch. Đây là bước "Segment" của paper, chi phí thấp vì embedding
  ResNet34 ~13 ms/s audio trên CPU.
- **P0.4 — Fold-back.** Không emit identity mới ra UI cho tới khi tích luỹ ≥ 15 s
  speech hoặc ≥ 10 stretch; trước đó giữ slot + cờ `provisional`. Giảm over-count
  dưới cap (paper đo +1.35 confusion khi bỏ fold-back).
- **P0.5 — Revision 10 s cho HTTP live.** Trong `_merge_live_turns`, thay vì chỉ
  append, thay các turn chồng lấn trong 10 s gần nhất bằng bản mới (khớp eDIAR),
  tránh turn trùng/cũ khi ASR sửa.
- **P1.1 — Bám threshold paper và A/B.** Đưa `link=0.60`, `margin=0.15`,
  `change_point=0.40`, `fold_back=15 s` thành config; đo trên stress10 (control)
  và long20. Chấp nhận: long20 word attribution không giảm so với 93.9%, identities
  10±1; stress10 không xấu hơn.
- **P1.2 — Chỉ bật linker khi cần?** Paper cho thấy linker luôn bật làm Nemotron-3
  dưới cap tăng +0.57 DER. Có thể chỉ bật đầy đủ khi phát hiện slot bị tái sử dụng
  (slot đổi người), hoặc luôn bật nhưng fold-back chặt. Cần đo trên dữ liệu thật.

### 3.2. Final diarization và global clustering

**Paper chính**

- *Training-Free Affinity Fusion of Neural and Embedding-Based Speaker
  Diarization* (arXiv 2609.39162):
  - Fuse affinity embedding (đa scale) với affinity từ partition của neural
    diarizer trước một lần clustering toàn cục.
  - AMI: Equal-w-MS-Clus 1.08 / DiariZen 1.54 → TFAF 0.85 DER; word errors
    739 → 465.
  - CALLHOME: 3.85 / 4.17 → 2.74.
  - **Ép speaker count cứng thì tệ đi** (AMI word errors 739 → 3598). Bài học:
    dùng neural partition như soft evidence, không dùng count làm hard constraint.
- *DiariZen Explained* (arXiv 2604.21507), *VBx for EEND-VC* (arXiv 2510.19572),
  *SphereVBx* (arXiv 2606.24528): hướng clustering xác suất mạnh hơn k-means thuần.
- *Beyond DER: Speaker Counting* (arXiv 2609.27315): đánh giá riêng speaker count;
  DER thấp không đồng nghĩa count đúng.

**Đề xuất**

- **P1.3 — Thêm backend final `nemotron`.** Dùng chính `nemo-speech serve` với
  `mode=streaming` (và profile 30.4 s nếu endpoint cho cấu hình input buffer) làm
  final diarizer cạnh MSDD/pyannote. So sánh trên long20, bản ghi thật 52 phút,
  AMI. Lý do: Nemotron-3 là SOTA trên AMI/NOTSOFAR và nhanh hơn MSDD; MSDD hiện
  dùng model telephonic.
- **P1.4 — TFAF-lite trong `global_recluster`.**
  - Xây `A_emb` từ cosine đa scale (0.5/1.0/2.0/3.0 s) trên các segment.
  - Xây `B` từ partition neural (Nemotron/MSDD): cùng speaker = 1, khác = 0, bỏ
    frame overlap; làm mượt theo thời gian.
  - Cluster trên `A_emb + λB` (λ=1), dùng spectral/AHC hoặc k-means với k ước
    lượng từ eigengap (NME-SC), không ép `identities+2`.
  - Giữ cannot-link trên overlap. Kỳ vọng: −2 điểm DER, +2 điểm word attribution
    trên long20/AMI; nếu không, giữ mode merge/kmeans hiện tại.
- **P1.5 — Không re-cluster MSDD** (đang đúng), nhưng vẫn chạy **enrollment
  rematch** trên identity cuối (xem 3.3).
- **P1.6 — k estimation.** Thay `identities + kmeans_extra` bằng ước lượng
  eigengap/NME-SC hoặc dùng `expected_speakers` như prior mềm (không hard).
- **P2.1 — e-means** thay Lloyd trong `_kmeans` nếu số embedding lớn (meeting dài,
  archive cross-session); giữ interface hiện tại.

### 3.3. Speaker embedding và enrollment

**Paper chính**

- *ECAPA-TDNN Embeddings for Diarization* (arXiv 2104.01466), *ECAPA-TDNN*
  (arXiv 2005.07143), *Benchmarking Speaker Embedders in the Sub-Second Regime*
  (arXiv 2611.09516), *Beyond Short Segments: Vector Archives* (arXiv 2609.25007).
- *A Unified Uncertainty-Aware Back-End* (arXiv 2609.01221): AS-Norm và QMF cải
  thiện EER; nhưng cần covariance của encoder U3-xi — **không áp dụng trực tiếp**
  cho WeSpeaker ResNet34. Có thể dùng phần AS-Norm/cohort normalization.
- *Attendance-guided speaker enrollment across meetings* (arXiv 2611.04394):
  dùng chính archive meeting làm nguồn enrollment thay vì thu mẫu riêng.
- *Who Said What, and Will It Be Remembered?* (arXiv 2609.39344): identity phải ổn
  định xuyên meeting; metric hiện tại thường bỏ qua điều này.

**Đề xuất**

- **P0.6 — Khôi phục tên sau final diarization.** Sau khi có `diar_for_merge` cuối
  cùng, tính centroid embedding cho từng identity (dùng lại vector từ recluster,
  hoặc embed các segment dài), match với `ENROLLMENTS`, gắn `speaker_name` trước
  `merge_speakers`. Không đổi id, không đổi text.
- **P1.7 — Chuẩn hoá score kiểu AS-Norm.** Cohort = các identity khác trong session
  + các speaker đã đăng ký khác; chuẩn hoá `(s - μ_cohort)/σ_cohort` trước khi so
  threshold; thêm điều kiện duration (≥ 2 s speech) và số segment (≥ 3). Đo lại
  `cross_session.json` (4/13 hiện tại), mục tiêu ≥ 7/13 với false accept ≤ 1/13.
- **P1.8 — Multi-sample enrollment.** UI đã lưu tối đa 5 vector nhưng thực tế nên
  yêu cầu 2–3 mẫu/người, cùng microphone; lưu metadata điều kiện thu; match bằng
  trung bình top-2 similarity thay vì max đơn lẻ; loại mẫu SNR thấp/quá ngắn.
- **P1.9 — Quyết định 3 trạng thái.** accept / ambiguous / unknown; không bao giờ
  gán tên khi margin nhỏ; hiển thị confidence trong UI.
- **P2.2 — A/B embedding encoder.** ResNet34 (hiện tại) vs TitaNet-large (paper
  linker dùng) vs CAM++/ECAPA trên bộ thật nhỏ; đo 1-NN, EER, thời gian/1 s audio.
  Chỉ đổi nếu thắng trên cross-session, không chỉ trên clip ngắn.

### 3.4. VAD, endpointing và hallucination của ASR

**Paper chính**

- *How to Reduce Whisper Hallucination* (arXiv 2609.32560):
  - large-v3 trên 42 clip room-tone: 61.9% có từ, 100% có output (kể cả dấu chấm).
  - Trên 4.421 clip thật không có speech (VAD xác nhận): mọi checkpoint OpenAI
    đều phát từ 100%.
  - Blocklist hiệu quả **chỉ khi đã biết audio trống**; VAD là điều kiện tiên quyết.
  - Fine-tune negative-only làm model "câm" cả speech thật; cần positive synthesis.
    Không nên tự fine-tune trước khi có gold set.
- *FD-VAD / semantic endpointing* (arXiv 2609.35791, 2611.15362): hữu ích cho
  voice-agent, **không cần** cho meeting transcription.
- *Foreground VAD* (arXiv 2609.19856): phân biệt speech của người trong phòng với
  background talker — có thể hữu ích nếu meeting lai tạp.

**Đề xuất**

- **P0.7 — VAD-gate mọi cửa sổ ASR.** Trong `fw_helper_vad.py`, trước khi
  `transcribe`, kiểm tra tỉ lệ speech của window; bỏ window < 0.2 s speech. Trong
  HTTP/offline path, `vad_filter=True` đã có nhưng cần kiểm tra silence suite.
- **P1.10 — Calibrate ngưỡng trên tiếng Việt.** Đo `no_speech_prob`,
  `avg_logprob`, `compression_ratio` trên silence/music/non-speech; chọn ngưỡng
  theo precision/recall thay vì hard-code 0.6/-1.0/2.4. Thêm lexicon hallucination
  tiếng Việt + tiếng Anh (từ paper) và test trên bộ 1.800 clip không speech.
- **P1.11 — Không để ASR tự quyết định vùng speech.** Diarization activity và VAD
  nên là nguồn chính; ASR chỉ transcribe trong vùng có activity, tránh
  "hallucinate trong khoảng lặng giữa turn".

### 3.5. Word attribution và speaker leakage

**Paper chính**

- *Mitigating Speaker Leakage in Cascaded Multi-talker ASR* (arXiv 2608.22196):
  - Với cascade có separation, pruning từ bị leak theo **tripartite consensus**:
    acoustic containment + lexical cross-validation + temporal alignment; giảm
    tương đối tới 29% cpWER trên subset leak cao (AMI).
  - Text-only hoặc acoustic-only đều tệ hơn; cần cả hai.
- *Word Error Rate Definitions and Algorithms for Long-Form Multi-talker Speech*
  (arXiv 2508.02112), *Who Spoke What When?* (arXiv 2603.22709): dùng cpWER/tcpWER
  và metric overlap-aware thay vì WER.
- *Structured Speaker Conditioning for TS-ASR* (arXiv 2611.16371),
  *G-STAR* (arXiv 2603.10468), *DM-ASR* (arXiv 2604.22467): hướng end-to-end
  speaker-attributed ASR; chưa nên thay cascade khi chưa có gold set.

**Đề xuất**

- **P1.12 — Tripartite consensus phiên bản cascade.** Repo không tách nguồn, nên
  áp dụng phiên bản nhẹ: một từ bị coi là "leakage/ambiguous" nếu (a) nằm trong
  vùng overlap của 2 speaker, (b) nội dung từ xuất hiện trong turn đồng thời của
  speaker kia (lexical cross-check), và (c) timestamp chồng lấn. Khi đó mark
  `speaker_ambiguous` hoặc để `unknown`, không gán bừa. Không prune nội dung duy
  nhất.
- **P1.13 — Confidence-aware attribution.** Nếu `word_probability < 0.4` và vùng
  biên speaker, ưu tiên ambiguous hơn là gán.
- **P1.14 — Đánh giá bằng MeetEval.** Thêm `tcpWER` (collar 5 s) và `cpWER` trên
  AMI + synthetic; `WDER`. Đây là metric chuẩn của paper diarization/SA-ASR.

### 3.6. Xử lý tiếng nói đầu vào (front-end)

Đây là phần user yêu cầu nghiên cứu kỹ. Tóm tắt trước: **không nên thêm
denoise/dereverb mặc định**. Paper cho thấy metric chất lượng đẹp hơn nhưng WER của
Whisper có thể tệ hơn; phải A/B và calibrate.

**Paper chính**

- *Where Speech Enhancement Hurts Recognition* (arXiv 2607.11157):
  - Trên VoiceBank+DEMAND, mọi enhancer cải thiện SI-SDR/PESQ/STOI, nhưng WER của
    Whisper thường **tăng**: noisy 6.54 → FRCRN 6.78; MetricGAN+ 10.59; simple
    mask 12.09. Chỉ MossFormerGAN giảm còn 6.05.
  - Magnitude strength α tối ưu phụ thuộc recognizer: Whisper α≈0.25 (6.44 → 5.57),
    wav2vec2 α≈0.85 (17.13 → 10.20). Full enhancement đưa Whisper về 6.46.
  - Phase correction không ổn định, không nên kỳ vọng.
  - Kết luận: coi enhancement là **operating point theo recognizer**, calibrate α
    trên validation set.
- *How much to Dereverberate?* (arXiv 2505.01338):
  - Với distant mic (5–10 m), giữ early reflection + decay về T60max ≈ 300 ms cho
    chất lượng tốt hơn; DFN3-d.m. đạt DNSMOS OVRL 3.04 vs 2.77.
  - Latency 40 ms (DFN3) hoặc 20 ms (HSTN).
  - Đây là metric chất lượng; cần đo WER thực tế.
- *DeepFilterNet với RIR chính xác* (arXiv 2608.20971), *DPDFNet* (arXiv 2512.16420),
  *GTCRN-SS* (arXiv 2611.09358), *CoFi-Lite* (arXiv 2607.10142),
  *UL-UNAS* (arXiv 2503.00340): các lựa chọn nhẹ, causal, ONNX, phù hợp CPU.
- *A Lightweight Hybrid Dual Channel SE* (arXiv 2505.19597), *End-to-End
  Dereverberation + Beamforming* (arXiv 2005.10479), *CHiME-8 NTT system*
  (arXiv 2502.09859): chỉ dùng khi có multi-channel; pipeline hiện tại mono.
- *GigaEdge Enhance* (arXiv 2611.13243) — **đã withdrawn**, chỉ nên tham khảo ý
  tưởng kiến trúc, không trích như bằng chứng.

**Đề xuất**

- **P0.8 — A/B browser audio processing.** `app.js:745` bật cả AEC/NS/AGC mặc định.
  Thêm cấu hình per-session (đã có checkbox) và ghi lại trạng thái; đo WER/DER trên
  3–5 bản ghi thật: (a) all on, (b) NS off, (c) NS+AGC off, (d) all off. Kỳ vọng:
  NS/AGC của browser có thể cắt low-energy speech và gây bơm gain; AEC chỉ cần khi
  có playback. Đây là thí nghiệm rẻ nhất trong toàn bộ danh sách.
- **P0.9 — Tránh double AGC.** Nếu browser AGC bật, cân nhắc tắt
  `normalize_level` trong `fw_helper_vad.py` hoặc nâng ngưỡng; nếu AGC tắt, giữ
  normalize nhưng đo lại.
- **P1.15 — Offline dereverb/denoise sidecar, chỉ trong refine path.** Thêm bước
  optional trước `offline_refine.py`: DeepFilterNet3 hoặc DPDFNet2 (ONNX CPU,
  causal). Chạy song song 2 nhánh ASR (gốc và enhanced) trên 20–30 clip; chọn theo
  confidence/agreement hoặc theo WER trên dev. Bắt đầu với magnitude α≈0.25–0.3,
  γ=0 (paper: Whisper thích enhancement nhẹ, phase không giúp).
- **P1.16 — Calibrate α bằng polar projection.** Nếu dùng mask-based enhancer, thêm
  tham số α (và γ=0) để sweep trên dev; lưu α theo model ASR + domain.
- **P2.3 — Speech separation cho vùng overlap.** MossFormer2/GTCRN-SS chỉ chạy
  offline trên các cửa sổ có overlap; transcribe từng stem rồi merge lại; áp dụng
  tripartite pruning để bỏ leakage. Cần đo VRAM trên 12 GB; không đưa vào live.
- **P2.4 — Multi-channel/beamforming.** Chỉ khả thi nếu thay đổi capture (nhiều
  mic). Khi đó: WPE dereverb + MVDR/neural beamformer trước diar/ASR. Hiện tại
  mono nên không đề xuất làm ngay; ghi nhận là giới hạn kiến trúc.
- **P2.5 — Chuẩn hoá resampling/HPF.** Worklet dùng box-average (đã có tác dụng
  anti-alias). Có thể thêm high-pass 80 Hz và kiểm tra click/non-finite (server đã
  sanitize). Không phải ưu tiên.

### 3.7. Tiếng Việt và ASR

**Paper chính**

- *VietASR* (arXiv 2505.21527): pretrain 70k h unlabeled + fine-tune 50 h labeled
  → model 68M, average WER 8.31% trên GigaSpeech2/CommonVoice/FLEURS, thắng
  Whisper large-v3 (16.44%) và nhiều hệ commercial trên dữ liệu YouTube thật.
  Huấn luyện ~20 ngày trên 8×V100; model/code mở.
- *TSPC* (arXiv 2509.05983), *ViMedCSS* (arXiv 2602.12911): code-switching
  Việt–Anh, quan trọng với meeting kỹ thuật.
- *LLM-HB: LLM-guided hotword biasing* (arXiv 2610.16579): dùng LLM để chọn/weight
  hotword theo ngữ cảnh, phù hợp với glossary hiện có.
- *No Audio, No Transcripts, No Problem* (arXiv 2611.27434): adapt ASR bằng
  document domain, không cần audio — có thể dùng glossary/tài liệu dự án.
- *BuzzASR* (arXiv 2609.09554), *Language-Agnostic Whisper Adaptation*
  (arXiv 2609.language-agnostic-whisper-adaptation-low-resource-asr): hướng
  parameter-efficient nếu sau này fine-tune.

**Đề xuất**

- **P1.17 — Benchmark VietASR-68M trên dữ liệu thật.** Không cần train; chỉ chạy
  inference và đo WER/term recall so với large-v3. Nếu thắng trên meeting tiếng
  Việt thật, cân nhắc làm backend offline; live vẫn có thể giữ large-v3 vì
  word timestamps.
- **P1.18 — Glossary + LLM hotword biasing.** Hiện `Glossary.apply` chỉ thay alias
  sau ASR; thêm bước chọn hotword theo session context và domain document (tên dự
  án, thuật ngữ) trước khi transcribe; tránh lặp lại lỗi "hotwords làm Whisper
  echo" đã ghi trong code.
- **P2.6 — Code-switching.** Đo riêng WER trên các đoạn Việt–Anh; nếu nặng, thử
  Qwen3-ASR 1.7B (đã có kết quả sơ bộ clean 13.1%, stress 28.1%) hoặc model
  chuyên code-switching sau khi có gold set.
- **P2.7 — Fine-tune/LoRA** chỉ sau khi có 10–30 h audio thật đã kiểm tra
  (P3 plan hiện tại đúng).

### 3.8. Summary và LLM

**Paper chính**

- *Segment-level Tree Search for Long Meeting Document Summarization*
  (arXiv 2606.08445), *Action-Item-Driven Summarization* (arXiv 2312.17581),
  *FRAME* (arXiv 2509.15901), *Evaluation-as-Search* (arXiv 2608.20392),
  *SAUCE* (arXiv 2611.06812), *LongSumEval* (arXiv 2604.25130).
- *OSynth* (arXiv 2610.29319): đánh giá meeting understanding có longitudinal
  context (calendar, prior meetings, enrollment).
- *Word Timestamps and Speaker Attribution with a Non-Autoregressive LLM*
  (arXiv 2609.15218): gắn timestamp/speaker vào transcript có thể làm bằng LLM
  non-autoregressive.

**Đề xuất**

- **P2.8 — Structured notes + evidence.** Ép schema JSON: decisions, action items
  (task, owner, deadline, evidence timestamp), risks; mỗi mục phải có `segment_id`
  + timestamp. Thêm pass verification (FRAME) để loại mục không có evidence.
- **P2.9 — Map-reduce theo segment.** Với meeting > 45 phút, chia theo cửa sổ
  segment + speaker, summarize từng phần rồi tổng hợp; tránh mất thông tin ở cuối.
- **P2.10 — Đánh giá faithfulness/action-item.** Dùng bộ entity/action hiện có
  (recall terms 77.8%, numbers 70%, action 60%) làm baseline; thêm owner/deadline
  accuracy và negative tests (không bịa action).
- **P2.11 — Longitudinal context.** Dùng enrollment/voiceprint và meeting trước
  làm context cho tên/role; đây là hướng của OSynth/Attendance-guided enrollment.

---

## 4. Kế hoạch thực hiện đề xuất

### P0 — 1–2 tuần, ROI cao, ít rủi ro

| Việc | File | Thí nghiệm | Nghiệm thu |
|---|---|---|---|
| P0.1 linker cho HTTP live | `server.py:2143`, `speaker_linker.py` | stress10, long20, 1 bản ghi thật | live có identity > 8, tên enrollment hiện; không tăng latency đáng kể |
| P0.2 embed phần sạch | `speaker_linker.py:328` | long20, stress10 | confusion giảm hoặc không đổi; attribution không giảm |
| P0.3 change-point | `speaker_linker.py` | long20, segment dài | giảm nhầm khi slot bị tái sử dụng |
| P0.4 fold-back | `speaker_linker.py` | stress10 (control) | identities không tăng; DER không xấu |
| P0.5 revision 10 s | `server.py:2048` | live HTTP | không còn turn trùng/cũ |
| P0.6 enrollment rematch cuối | `server.py:1316` | 13 bản ghi thật | tên đúng xuất hiện trong refined transcript |
| P0.7 VAD-gate | `fw_helper_vad.py:362` | silence/music suite | 0 segment/0 word |
| P0.8 A/B browser processing | `app.js:745` | 3–5 bản ghi thật | chọn cấu hình tốt nhất theo WER/DER |
| P0.9 double AGC | `fw_helper_vad.py:146` | như trên | không bơm gain quá mức |

### P1 — 2–4 tuần

- P1.1 threshold linker theo paper + A/B.
- P1.3 final diarizer Nemotron-3 vs MSDD vs pyannote.
- P1.4 TFAF-lite trong global recluster.
- P1.6 k estimation (eigengap/NME-SC).
- P1.7 AS-Norm/cohort cho enrollment; P1.8 multi-sample.
- P1.10 hallucination calibration; P1.12 tripartite consensus nhẹ.
- P1.14 MeetEval tcpWER/cpWER; P1.17 VietASR benchmark; P1.18 hotword/domain
  adaptation.
- P1.15/P1.16 offline denoise/dereverb có calibrate α (sau khi P0.8 có kết quả).

### P2 — sau khi có gold set

- P2.1 e-means; P2.2 encoder A/B; P2.3 separation cho overlap;
  P2.4 multi-channel; P2.8–P2.11 summary/structured notes/longitudinal.

---

## 5. Rủi ro và guardrails

- **Không đổi speaker activity khi relabel.** Mọi thay đổi linker/cluster chỉ được
  đổi nhãn, giữ nguyên vùng speech (đúng nguyên tắc hiện tại).
- **Không merge hai người nói đồng thời.** Giữ cannot-link ở linker và recluster.
- **SE có thể hại ASR.** Không bật mặc định; luôn A/B và calibrate α; ưu tiên
  offline path trước.
- **Linker luôn bật có thể tăng DER dưới cap** (paper: +0.57 trên Nemotron-3).
  Dùng fold-back và cân nhắc chỉ bật mạnh khi slot bị tái sử dụng.
- **Ép speaker count cứng làm hỏng attribution** (TFAF: word errors 739 → 3598).
  Chỉ dùng như prior mềm.
- **MSDD telephonic lệch domain.** Không coi là chân lý; A/B với Nemotron-3.
- **12 GB VRAM.** Không thêm model nặng vào live; separation/enhancement chỉ
  offline, chạy tuần tự.
- **Privacy.** Không commit audio/transcript/voiceprint; LLM stage phải trỏ nội bộ
  với dữ liệu công ty.
- **Không phá hai consumer audio.** Mixed WAV và VAD-selected ASR vẫn tách biệt.

---

## 6. Bộ đo đề xuất (để các đề xuất trên có thể nghiệm thu)

Thêm/cập nhật harness trong `benchmark/scripts/`:

1. `eval_meeteval.py`: cpWER/tcpWER (collar 5 s) qua MeetEval cho các arm.
2. `eval_speaker_count.py`: SCA, MAE, confusion matrix count.
3. `eval_hallucination.py`: silence, music, non-speech; đếm % clip có output và
   số từ; blocklist precision/recall.
4. `eval_enhance.py`: chạy ASR/diar trên bản gốc và enhanced, sweep α; report WER,
   DER, confidence, RTF.
5. `eval_enrollment.py`: cross-session accept/reject/ambiguous, false accept,
   false merge, dựa trên `test/private/recordings`.
6. `eval_summary.py`: action-item F1, owner/deadline accuracy, evidence coverage,
   faithfulness (LLM-judge + rule-based evidence check).

Mỗi thí nghiệm nên cache embedding/ASR/diar (như `eval_recluster.py` đang làm) và
báo cáo paired bootstrap CI, tránh kết luận từ một clip.

---

## 7. Tài liệu tham khảo

- Menon et al., *Slots Are Not Speakers: Training-Free Speaker Linking for Frozen
  Streaming Diarizers*, arXiv:2610.28053 —
  https://www.alphaxiv.org/abs/2610.28053
- Jung et al., *eDIAR: Training-Free Open-Speaker Streaming Diarization for Long
  Meetings and Large Archives via e-means*, arXiv:2611.18529 —
  https://www.alphaxiv.org/abs/2611.18529
- Medennikov et al., *Nemotron 3 Diarization*, arXiv:2611.12246 —
  https://www.alphaxiv.org/abs/2611.12246
- Medennikov et al., *Streaming Sortformer*, arXiv:2507.18446 —
  https://www.alphaxiv.org/abs/2507.18446
- Dissen et al., *Training-Free Affinity Fusion of Neural and Embedding-Based
  Speaker Diarization*, arXiv:2609.39162 —
  https://www.alphaxiv.org/abs/2609.39162
- Han et al., *DiariZen Explained*, arXiv:2604.21507 —
  https://www.alphaxiv.org/abs/2604.21507
- Landini et al., *VBx for End-to-End Neural and Clustering-based Diarization*,
  arXiv:2510.19572 — https://www.alphaxiv.org/abs/2510.19572
- Pálka et al., *SphereVBx*, arXiv:2606.24528 —
  https://www.alphaxiv.org/abs/2606.24528
- *Beyond DER: Speaker Counting in Crowded End-to-End Diarization*,
  arXiv:2609.27315 — https://www.alphaxiv.org/abs/2609.27315
- Zolkepli, *How to Reduce Whisper Hallucination*, arXiv:2609.32560 —
  https://www.alphaxiv.org/abs/2609.32560
- Barański et al., *Investigation of Whisper ASR Hallucinations Induced by
  Non-Speech Audio*, arXiv:2501.11378 —
  https://www.alphaxiv.org/abs/2501.11378
- Huo et al., *Where Speech Enhancement Hurts Recognition*, arXiv:2607.11157 —
  https://www.alphaxiv.org/abs/2607.11157
- Venkatesh et al., *How much to Dereverberate?*, arXiv:2505.01338 —
  https://www.alphaxiv.org/abs/2505.01338
- Schröter et al., *Training DeepFilterNet with Accurate Room Acoustic
  Simulations*, arXiv:2608.20971 — https://www.alphaxiv.org/abs/2608.20971
- *DPDFNet*, arXiv:2512.16420 — https://www.alphaxiv.org/abs/2512.16420
- *GTCRN-SS*, arXiv:2611.09358 — https://www.alphaxiv.org/abs/2611.09358
- *CoFi-Lite*, arXiv:2607.10142 — https://www.alphaxiv.org/abs/2607.10142
- Nkouanga et al., *Mitigating Speaker Leakage in Cascaded Multi-talker ASR*,
  arXiv:2608.22196 — https://www.alphaxiv.org/abs/2608.22196
- *Word Error Rate Definitions and Algorithms for Long-Form Multi-talker Speech*,
  arXiv:2508.02112 — https://www.alphaxiv.org/abs/2508.02112
- *Who Spoke What When?*, arXiv:2603.22709 —
  https://www.alphaxiv.org/abs/2603.22709
- Zhuo et al., *VietASR*, arXiv:2505.21527 —
  https://www.alphaxiv.org/abs/2505.21527
- *TSPC: Two-Stage Phoneme-Centric Architecture for code-switching
  Vietnamese-English ASR*, arXiv:2509.05983 —
  https://www.alphaxiv.org/abs/2509.05983
- *LLM-HB: Language-Aware LLM-Guided Hotword Biasing*, arXiv:2610.16579 —
  https://www.alphaxiv.org/abs/2610.16579
- *No Audio, No Transcripts, No Problem: LLM-based ASR Adaptation Using Only
  Domain Documents*, arXiv:2611.27434 —
  https://www.alphaxiv.org/abs/2611.27434
- Li & Lee, *A Unified Uncertainty-Aware Back-End for Speaker Verification*,
  arXiv:2609.01221 — https://www.alphaxiv.org/abs/2609.01221
- *Attendance-guided speaker enrollment across meetings*, arXiv:2611.04394 —
  https://www.alphaxiv.org/abs/2611.04394
- *Who Said What, and Will It Be Remembered?*, arXiv:2609.39344 —
  https://www.alphaxiv.org/abs/2609.39344
- *OSynth*, arXiv:2610.29319 — https://www.alphaxiv.org/abs/2609.39344
- *FRAME*, arXiv:2509.15901 — https://www.alphaxiv.org/abs/2509.15901
- *Action-Item-Driven Summarization of Long Meeting Transcripts*,
  arXiv:2312.17581 — https://www.alphaxiv.org/abs/2312.17581
- *Segment-level Tree Search for Long Meeting Document Summarization*,
  arXiv:2606.08445 — https://www.alphaxiv.org/abs/2606.08445
- *GigaEdge Enhance* (withdrawn), arXiv:2611.13243 —
  https://www.alphaxiv.org/abs/2611.13243

---

## 8. Ghi chú về độ tin cậy

- Phần lớn số liệu diarization của repo đến từ audio TTS tổng hợp; kết luận trên
  bản ghi thật còn mỏng (300 s, 2 speaker; 13 recording ngắn). Các đề xuất P0/P1
  phải được xác nhận lại trên gold set thật trước khi đổi mặc định.
- Số liệu paper lấy từ điều kiện khác (AMI, CALLHOME, VoxConverse, tiếng Anh).
  Dùng để chọn hướng và tham số khởi điểm, không dùng làm kỳ vọng tuyệt đối.
- Với mọi thay đổi ảnh hưởng WER/DER, cần A/B trên cùng một tập và báo cáo CI;
  tránh so sánh giữa các lần chạy khác model/khác cấu hình.
