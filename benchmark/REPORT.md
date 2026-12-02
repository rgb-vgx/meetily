# Benchmark report — meeting-note pipeline

## 1. Kết luận ngắn

1. **Pipeline tốt nhất hiện tại vẫn là cascade**: Nemotron-3-Diarization + speaker linker ResNet34 + faster-whisper large-v3 + word-level merge + offline refine large-v3.
2. **Không thay large-v3**: large-v3 thắng PhoWhisper và Nemotron-3.5-ASR-0.6B trên cả clean, noisy và stress 10 speaker.
3. **Không thay Nemotron bằng DiariZen** trên bộ test này: DiariZen meeting-base kém hơn ở stress 10 speaker (6 identity, DER 39.6% so với Nemotron + linker 10 identity, DER 14.8%).
4. **Giữ ResNet34-LM** cho speaker embedding/linker; ResNet293 chậm hơn ~4× và kém hơn trên bản ghi thật nhỏ (1-NN 85.7% vs 100%, EER 28.6% vs 7.1%).
5. **Nút thắt tiếp theo không phải model mà là dữ liệu thật**: cần Vietnamese Meeting Gold Set, entity/action-item ground truth, far-field/accent/long-form; TTS hiện tại chỉ là stress test.

## 2. Bộ test (7 suite)

| Suite | Nội dung | Mục tiêu |
|---|---|---|
| S1 clean | vi_94 (5 speaker), vi_3spk_90 | baseline ASR + diarization |
| S2 noisy/fast | vi_4spk_noisy_90 (12 dB), vi_4spk_fast_70 | noise, rapid turns |
| S3 stress10 | 10 speaker, 206 s, 48 turn, 3-way overlap, 8 dB noise, silence gaps, re-entry | vượt cap 8 slot |
| S4 AMI | ES2011a/b 300 s (English) | cross-domain diarization |
| S5 silence/noise | 10 s silence, 10 s noise | hallucination |
| S6 complex5 | 5 speaker, 193 s, ghép clean/noisy/overlap/fast | pipeline integration |
| S7 acoustic | stress10 + vi_4spk_noisy qua echo/low-pass | reverb/far-field degradation |

Chi tiết: `benchmark/suites/manifest.json`. Dữ liệu: `test/synthetic/`.

## 3. Diarization

DER theo pyannote.metrics, collar 0.25 s, overlap được tính.

| Model | Weighted DER | Macro DER | Miss | False alarm | Confusion | Clips |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron-3 q8_0 | **21.38%** | 21.46% | 11.24% | 2.50% | 7.64% | 9 (gồm reverb) |
| DiariZen meeting-base | 22.57% | 23.45% | 4.69% | 1.97% | 15.91% | 8 |
| DiariZen large-v2 | 24.97% | 26.56% | 19.37% | 0.47% | 5.12% | 6 |
| Sortformer (archived) | 18.29% | **16.92%** | 12.10% | 2.56% | 3.62% | 6 |
| MOSS (archived) | 23.20% | 15.39% | 10.97% | 9.55% | 2.68% | 6 |
| MOSS local (2 hard clip) | **8.14%** | 7.96% | 3.84% | 0.15% | 4.15% | 2 |

Lưu ý: Sortformer/MOSS không chạy lại được đầy đủ (thiếu weights/runner) và không có stress10/complex5; không so sánh trực tiếp với Nemotron trên 8 clip. Trên stress10, Nemotron raw có 8 identity/DER 22.9%; sau linker + slot splitting đạt 10 identity/DER 14.8%.

Kết quả per-clip: `benchmark/results/diarization/der.json`.

## 4. ASR

WER chuẩn hoá (NFC, lowercase, bỏ punctuation), glossary áp dụng sau ASR.

| Clip | Model | WER raw | WER + glossary | Term recall |
|---|---|---:|---:|---:|
| vi_94 | large-v3 | 18.3% | **15.5%** | 10/11 |
| vi_94 | PhoWhisper-large | 25.4% | 20.2% | 8/11 |
| vi_94 | Nemotron-3.5-0.6B | 32.5% | 32.5% | 4/11 |
| vi_3spk_90 | large-v3 | **11.0%** | 11.0% | 3/5 |
| vi_3spk_90 | PhoWhisper-large | 21.3% | 19.5% | 2/5 |
| vi_3spk_90 | Nemotron-3.5-0.6B | 37.2% | 37.2% | 2/5 |
| vi_4spk_noisy_90 | large-v3 | 29.0% | 29.0% | 0/2 |
| vi_4spk_noisy_90 | PhoWhisper-large | 29.8% | **27.5%** | 1/2 |
| vi_4spk_noisy_90 | Nemotron-3.5-0.6B | 33.6% | 33.6% | 0/2 |
| stress10 | large-v3 | **18.1%** | 18.1% | 4/4 |
| stress10 | PhoWhisper-large | 29.1% | 29.1% | 1/4 |
| stress10 | Nemotron-3.5-0.6B | 55.7% | 55.7% | 1/4 |
| vi_94 | Qwen3-ASR-1.7B | **13.1%** | — | — |
| stress10 | Qwen3-ASR-1.7B | 28.1% | — | — |
| stress10 | Qwen3-ASR-0.6B | 65.5% | — | — |

- RTF ASR (không tính load): large-v3 ~0.077–0.089; PhoWhisper ~0.079–0.098; Nemotron 3.5 ~0.085–0.316.
- MOSS-Transcribe-Diarize local: WER stress10 **21.8%** (text), DER stress10 9.9%, complex_stress 6.0%. MOSS là end-to-end SA-ASR; ASR text kém large-v3 nhưng diarization tốt hơn.
- Silence/noise 10 s: large-v3 VAD trả 0 segment; PhoWhisper/Nemotron 3.5 chưa hoàn tất trong lần chạy này.
- Reference stress10 lấy từ script lines, có overlap; WER chỉ dùng so sánh tương đối.
- Reverb/far-field simulation (echo + low-pass): large-v3 18.1→22.2% (stress10), 29.0→39.7% (noisy); PhoWhisper 29.1→36.8%, 29.8→43.5%; Nemotron 3.5 55.7→50.6%, 33.6→47.3%. Ảnh hưởng acoustic rõ hơn noise đơn thuần.

Chi tiết: `benchmark/results/asr/asr.json`.

## 5. Pipeline stress 10 speaker

| Metric | Kết quả |
|---|---:|
| Truth speakers | 10 |
| Linked identities | **10** |
| DER | 14.8% |
| Frame accuracy | 88.1% |
| Purity | 92.1% |
| Word-level attribution | 96.3% |
| Ambiguous entries / words | 25 entry / 233 word (trên 570) |
| Unknown words | 0 |
| Re-entry stability | 100% |
| Hallucination trong silence | 0 segment / 0 word |

Pipeline này dùng Nemotron-3 + linker ResNet34 + large-v3 + word-level merge. Word attribution đã được sửa để đánh dấu `speaker_ambiguous` khi một từ nằm trong vùng overlap của 2 speaker; từ chỉ chạm mép turn mà không đủ overlap sẽ để unknown thay vì gán bừa. Trên stress10 có 25 entry/233 từ ambiguous, 0 unknown; word attribution accuracy vẫn 96.3% vì metric chỉ tính các từ đã gán speaker.

Kết quả: `benchmark/results/pipeline/stress10.json`.

## 6. Speaker embedding thật

300 s ghi âm thật, 2 speaker, 14 test segment:

| Model | 1-NN | EER | Same-speaker cosine min/mean | Different max |
|---|---:|---:|---:|---:|
| ResNet34-LM | **100%** | **7.1%** | 0.232 / 0.444 | 0.310 |
| ResNet293-LM | 85.7% | 28.6% | 0.089 / 0.417 | 0.444 |

ResNet293 chậm hơn ~4× CPU (52 ms vs 13 ms/1 s audio). Kết luận tạm: giữ ResNet34; mẫu thật còn nhỏ, cần cross-session/cross-mic.

## 7. Pipeline tốt nhất

**Live**

```
Mic → AudioWorklet 16k → Silero VAD
    → Nemotron-3-Diarization (8 slot)
    → ResNet34 speaker linker + enrollment
    → faster-whisper large-v3 + word timestamps + glossary
    → word-level merge + confidence/low-confidence
    → UI
```

**Offline**

```
WAV → large-v3 full-file + VAD/word timestamps
    → merge với diarization cuối + linker
    → refined transcript
    → summary (OpenCode deepseek-v4.1-flash; phải chuyển nội bộ nếu là dữ liệu công ty)
```

Không dùng Nemotron Transcribe 30B trên máy 12 GB; không dùng Nemotron 3.5 ASR 0.6B làm ASR chính vì WER tiếng Việt kém.

## 8. Roadmap tiếp theo (theo GPTAdvice, đã điều chỉnh)

### P0 — 2 tuần
- Xây **Vietnamese Meeting Gold Set** 4–6 giờ thật, 10–15 meeting, chia theo meeting/speaker.
- Annotate speaker, entity (tên/số/ngày), decision/action item + evidence timestamp.
- Thêm far-field/reverb, accent Bắc/Trung/Nam, meeting >60 phút, code-switching.

### P1 — 2–3 tuần
- Sửa word attribution: overlap score, cho phép `unknown/ambiguous`, không luôn ép speaker.
- Calibrate speaker bank: multi-sample enrollment, false merge/split, re-entry recall; không cập nhật bank từ segment ngắn/nhiễu.
- Benchmark Qwen3-ASR / MOSS-Transcribe-Diarize nếu có weights/endpoint; chỉ thay nếu thắng trên holdout thật.
- Đo GPU contention/VRAM khi chạy Nemotron + large-v3 + embedding đồng thời.

### P2 — sau khi có dữ liệu
- Summary/action-item faithfulness, evidence coverage.
- Entity precision/recall, negative/hallucination tests.
- Chỉ fine-tune/LoRA khi có 10–30 giờ audio thật đã kiểm tra.

## 8.1. Kết quả acoustic khó (reverb/far-field)

- Diarization Nemotron trên 9 clip: **21.38% weighted DER** (tăng từ 19.02% khi thêm reverb).
- ASR large-v3 vẫn tốt nhất dưới reverb, nhưng WER tăng đáng kể; PhoWhisper và Nemotron 3.5 kém hơn.
- Đây là mô phỏng echo/low-pass, chưa phải thu âm far-field thật; cần test microphone thật.

## 9. Hạn chế

- Phần lớn audio là TTS; không đại diện accent/far-field/reverb thật.
- Stress10 chỉ 206 s; chưa đủ kết luận meeting dài.
- Một số model (Sortformer, MOSS, Qwen3-ASR) không có weights/runner đầy đủ trên máy.
- Reference stress10 có overlap nên WER chỉ tương đối.
- File ghi âm thật nhỏ (300 s, 2 speaker) nên kết quả embedding chưa tổng quát.

## 10. P0/P1 bổ sung — kết quả mới

### 10.1. Cross-session enrollment trên bản ghi thật

Dùng voiceprint ResNet34 của `enrolled_A`/`enrolled_B`, chấm điểm trên 13 recording thật (tối đa 120 s mỗi file, không xuất transcript):

- Với threshold 0.55 + margin 0.08: **4/13 recording** match được tên.
- Hạ threshold xuống 0.45: thêm recording có score 0.447 (enrolled_A), ước tính **5/13**.
- Các recording còn lại có score best 0.19–0.24 hoặc gần 0 — có thể không chứa người đã đăng ký, hoặc chất lượng mic/quá ngắn.
- Kết luận: enrollment một mẫu chưa đủ ổn định cross-session; cần 2–3 mẫu/người, cùng điều kiện mic, và đo false merge/split. Chi tiết: `benchmark/results/pipeline/cross_session.json`.

### 10.2. Long meeting 20 phút

Ghép stress10 6 lần + 2 s silence (1.249,7 s, 288 turn tham chiếu):

| Metric | Kết quả |
|---|---:|
| Truth speakers | 10 |
| Linked identities | 9 |
| DER | 26.3% |
| Frame accuracy | 76.6% |
| Purity | 84.8% |
| Word attribution | 84.2% |
| Re-entry stability | 70% |
| Silence hallucination | 0 |

So với stress10 206 s (DER 14.8%, purity 92.1%, attribution 96.3%, re-entry 100%), meeting dài bị **drift rõ**. Đây là lý do cần global speaker resolution/offline re-clustering, không chỉ dựa vào linker live.

### 10.3. Entity/action-item benchmark

Reference từ script stress10, ASR large-v3:

| Nhóm | Recall |
|---|---:|
| Thuật ngữ | 14/18 = 77.8% |
| Số liệu/ngày | 7/10 = 70.0% |
| Action-item keyword | 6/10 = 60.0% |

Miss các mục như Linux, voiceprint, compliance, chunk, “10 file”, “thứ Sáu”, “thứ Năm”, QA test nhiễu, đặt thiết bị trước thứ Năm, compliance lưu dữ liệu, demo thứ Sáu. Đây là bằng chứng WER tổng không phản ánh chất lượng biên bản; cần entity/action ground truth thật.

### 10.4. GPU contention / VRAM

Chạy đồng thời Nemotron diar + large-v3 ASR + ResNet34 embedding trên clip 20 s:

- Peak VRAM: **4.804 GB / 12 GB**
- Peak GPU utilization: **100%**
- Vẫn còn headroom cho live; nhưng nếu thêm model lớn hoặc nhiều session cần đo lại.

Chi tiết: `benchmark/results/pipeline/gpu_profile.json`.

### 10.5. MOSS local — P2 result

Sau khi tải lại weights sạch bằng HF token:

- MOSS stress10: 48 segment, **12 speaker** (truth 10), DER **9.9%**, text WER **21.8%**.
- MOSS complex_stress: 55 segment, 4 speaker (truth 5), DER **6.0%**.
- Hybrid **MOSS diar + large-v3 ASR + word merge**: DER 8.4% (custom frame), purity 91.9%, word attribution **94.9%** (570 từ).
- So với pipeline live Nemotron + linker + large-v3: DER 14.8%, word attribution 96.3%.
- Kết luận: MOSS là ứng viên **offline diarization/SA-ASR** rất mạnh, nhưng over-split 12 speaker và text WER kém large-v3. Cần global identity merge trước khi dùng làm final transcript.

### 10.6. Qwen3-ASR — P2 result

- Qwen3-ASR-1.7B: vi_94 clean **13.1% WER** (tốt hơn large-v3 raw 18.3%), stress10 **28.1%** (kém large-v3 18.1%).
- Qwen3-ASR-0.6B: stress10 **65.5% WER** — không phù hợp.
- Cả hai load bằng transformers backend, RTF ~0.05–0.08 trên 12 GB GPU; không có speaker attribution, cần ghép diarization/linker.
- Kết luận: Qwen 1.7B đáng thử cho **clean/offline**, nhưng chưa thay large-v3 cho meeting overlap/noise. Cần test trên gold set thật.

### 10.7. Global re-clustering experiment (long20)

Thử offline k-means toàn meeting với k=10 (oracle) trên long20:

- Linked identities: 10/10
- DER: **43.7%** (baseline 26.3%)
- Purity: 84.5%
- Word attribution: **64.9%** (baseline 84.2%)

Kết luận: k-means thuần không đủ; cần prototype/cannot-link/quality filtering như ChatGPT đề xuất. Không đưa thí nghiệm này vào production. File: `benchmark/results/pipeline/long20_global.json`.

### 10.8. Trạng thái P2/P3

- **P2 — MOSS**: đã force-download bản sạch vào `/mnt/data/models/moss-transcribe-diarize`; benchmark xong (xem 10.5).
- **P2 — Qwen3-ASR**: đã benchmark 0.6B/1.7B; 1.7B clean 13.1%, stress10 28.1%; không thay large-v3 cho meeting phức tạp.
- **P2 — Nemotron-3.5-Transcribe-30B**: bỏ qua trên máy 12 GB; cần GPU 24 GB+ (tốt nhất 48–80 GB) và đúng variant.
- **P3 — Fine-tune/LoRA**: chưa đủ 10–30 giờ audio thật đã kiểm tra; chưa nên làm.

### 10.9. So sánh 3 model diarization ngay trên web UI

Trang `/diarization.html` cho chọn model (Nemotron, pyannote 3.1, DiariZen) và chạy trên
cùng một clip; audio được ghi tạm ra đĩa (f32) nên không giới hạn thời lượng — đã thử
file 20 phút (1250 s): upload 4.4 s, diarize 20.8 s, RSS server giữ 41–42 MB; kết quả được lưu bằng `benchmark/scripts/compare_diarize_models.py` và
chấm DER bằng `eval_compare_der.py` (collar 0.25 s, overlap được tính).

| Model | Weighted DER | Macro DER | 7 clip |
|---|---|---|---|
| Nemotron 3 | **23.26%** | **19.87%** | tốt nhất, mạnh ở clip tiếng Việt ngắn |
| DiariZen meeting-base | 26.57% | 24.88% | ổn nhưng gộp/over-split theo clip |
| pyannote 3.1 | 30.67% | 36.85% | under-split mạnh trên clip ngắn, chuyển lượt nhanh |

Thời gian chạy (cùng máy, GPU 12 GB): Nemotron 0.6–6.6 s/clip; pyannote 7.3–17.8 s;
DiariZen 5.6–26.2 s. Lỗi chính của pyannote/DiariZen là **confusion** (gán nhầm speaker)
chứ không phải miss detection, tức thiếu bước global resolution phù hợp cho clip ngắn.

Thử chỉnh pyannote để giảm confusion, cả hai đều **không cải thiện**:

| Cấu hình | Weighted DER (7 clip) | Ghi chú |
|---|---|---|
| Mặc định | 30.67% | |
| `num_speakers` = số speaker thật | 38.62% | tệ hơn, phân đoạn bị ép theo cluster |
| clustering threshold 0.7 (= default) | 30.95% (5 clip) | không đổi |
| clustering threshold 0.8 | 39.38% | gộp bớt speaker, tệ hơn |
| clustering threshold 0.9 | 60.77% | sụp trên stress10 |

Kết luận: với clip ngắn/nhiều lượt nhanh, pyannote 3.1 cần thay đổi sâu hơn (hoặc dùng
model khác) chứ không chỉnh threshold; giữ Nemotron làm mặc định.

### 10.10. Cải tiến ASR live — kết quả đo

Thêm ngữ cảnh cuộc họp (participants/topic) vào `initial_prompt`, nối đuôi câu trước
(`FW_CONTEXT_TAIL_CHARS=120`), và cắt cửa sổ tại khoảng lặng (`FW_WINDOW_CUT`). Đo WER
trên `vi_3spk_90` với large-v3:

| Cấu hình | WER |
|---|---|
| Baseline (20 s cố định, không prompt) | **10.98%** |
| Cắt tại khoảng lặng | 11.59% |
| Prompt ngữ cảnh | 10.98% |
| Prompt nối đuôi câu trước | 10.98% |

Kết luận: prompt/tail trung tính trên clip này (giữ lại vì giúp tên riêng và mạch hội thoại),
còn cắt cửa sổ tại khoảng lặng làm giảm 0.6 pp nên **mặc định tắt** (`FW_WINDOW_CUT=0`),
chỉ bật sau khi đo trên dữ liệu thật.

**Partial pass (bản nháp realtime)**: helper chạy thêm một lượt `beam_size=1` trên 4 s cuối
mỗi 3 s và phát `{"type":"partial"}`; UI hiển thị dòng nháp mờ, bản final thay thế khi
cửa sổ 20 s chốt. Chi phí đo trên `vi_3spk_90` (48 s audio): 8.9 s → 15.8 s wall (1.8×),
vẫn dưới realtime. Bản nháp sai nhiều hơn final (4 s thiếu ngữ cảnh) nên chỉ dùng để
người dùng thấy tiến độ, không dùng làm nội dung biên bản.

Dùng model nhỏ cho pass nháp (`Systran/faster-whisper-small`): 11.5 s (1.3×); `tiny`
nhanh không đáng kể nhưng chất lượng rất kém.

### 10.11. Nemotron 3.5 ASR streaming (draft thật)

`nemotron-3.5` là speech-LLM: SDK C chỉ nhận **complete audio**
(`nemo_speech_asr_streaming_recognize` trả INVALID_ARGUMENT), nên không thể streaming
từng frame. Tuy nhiên `nemo-speech serve` mở WebSocket
`/v1/audio/transcriptions/realtime` làm chunked streaming và trả partial liên tục.

Đo trên máy (GPU 12 GB):

| Cách chạy | WER | Ghi chú |
|---|---|---|
| Nemotron 3.5, cả file | 32.5% | benchmark cũ |
| Nemotron 3.5, chia 5 s | 26.2% | 10 chunk, 2.9 s tổng |
| faster-whisper-small, chia 5 s | 34.8% | 1.5 s tổng |
| large-v3 cả file (final hiện tại) | 11.0% | |

Tích hợp: server mở WebSocket realtime của `nemo-speech serve` (sidecar cổng 8092,
model q8_0 742 MB) và forward PCM16; delta → `{"type":"partial","source":"nemotron"}`,
whisper large-v3 vẫn là nguồn final (partial của whisper tự tắt khi có stream).
Đo live qua domain public: partial đầu tiên sau **~0.4 s** audio, 105 delta cho 48 s,
8 final từ large-v3. Chi phí thêm ~1 GB VRAM; tắt bằng `NEMO_ASR_STREAM=0`.

### 10.12. Re-diarize sau khi họp bằng pyannote

Live vẫn dùng Nemotron streaming, nhưng sau khi stop server chạy thêm một lượt
pyannote 3.1 trên file ghi âm (dùng ô "Speaker dự kiến" trên UI, `REFINE_DIARIZER=pyannote`)
rồi merge lại với transcript offline.

Đo trên bản ghi thật 856 s (video họp 6–7 giọng):

| Cách | Speaker | Nhận xét |
|---|---|---|
| Nemotron streaming (live) | 8 | lẫn vai giữa giám đốc/nhân viên, MC tách 2 slot |
| Nemotron v3-offline | 8 | không cải thiện |
| pyannote, `num_speakers=6` | 6 | vai sạch hơn; giám đốc 459 s, MC/thư ký 115 s, thiết kế 23 s |

Demo 5 giọng: live merge ra 4 speaker, refined sau pyannote ra đúng 5. Thời gian
pyannote cho 14 phút audio: ~35 s, chạy sau khi ASR offline xong nên không ảnh hưởng live.

### 10.13. Prompt/hotwords làm hỏng ASR; sửa và đo lại

Trong lúc thử live pyannote, phát hiện lỗi lớn: `hotwords` của faster-whisper làm model
**đọc lại danh sách từ** thay vì transcribe. Trên cùng một đoạn 120 s:

| Cấu hình | Số dòng ASR | Nội dung |
|---|---|---|
| Không prompt/hotwords | 19 | đúng |
| Chỉ hotwords (glossary) | 5 | "Ollama diarization GPU API…" |
| Prompt dài (glossary + tên) | 6 | đọc lại "Người tham gia, Trọng." |
| Prompt ngắn (chỉ tên) | 10 | đúng nhưng mất câu |

Đã sửa: bỏ `hotwords`, prompt chỉ còn phần "Ngữ cảnh cuộc họp" do người dùng tự nhập;
glossary vẫn được áp dụng như post-correction trên text. Đây có thể là nguyên nhân chính
khiến transcript thật trước đây thiếu câu/sai.

### 10.14. Live pyannote shadow correction (prototype)

Worker pyannote nạp sẵn, mỗi 10 s chạy trên cửa sổ 40 s (~1.0–1.4 s/window), map cluster
về identity Nemotron theo overlap thời gian, rồi sửa nhãn các câu cũ hơn 15 s khi
pyannote đồng ý ≥60%. Bật bằng `PYANNOTE_LIVE=1` (mặc định tắt).

Test trên đoạn 120 s của bản ghi thật: transcript đúng nội dung sau khi bỏ prompt/hotwords,
4 lượt relabel chạy trong lúc stream, tổng 10 dòng được pyannote xác nhận/sửa. Cần đo thêm
độ chính xác (đối chiếu tay) trước khi bật mặc định.

## 10.15. Ba thí nghiệm 2026-12-02 (fusion, embedding, CDER)

Scripts: `benchmark/scripts/experiments_2026-12-02/`. Clip: vi_5spk_overlap_100, vi_94, stress10,
ES2011a_300; phép đo DER collar 0.25, overlap được tính; CDER theo CDER_Metric (SpeechClub).

### Fusion (DOVER-Lap)

| Hệ | Weighted DER | Macro DER | Lệch số speaker |
|---|---|---|---|
| Nemotron offline | 24.23% | 19.73% | -3 |
| pyannote 3.1 (oracle k) | 38.47% | 35.61% | -1 |
| MSDD telephonic (oracle k) | 18.34% | 15.70% | 0 |
| fused pyannote+Nemotron | 24.74% | 20.31% | -2 |
| fused pyannote+MSDD | 21.93% | 18.04% | 0 |
| fused Nemotron+MSDD | 17.58% | 15.07% | 0 |
| **fused 3 hệ (hungarian)** | **15.38%** | **12.44%** | **0** |

MSDD là hệ đơn tốt nhất và khớp số speaker; fusion 3 hệ giảm thêm ~3 điểm DER.
DOVER-Lap 1.3.1 lỗi với 3 input ở label mapping `greedy`; dùng `--label-mapping hungarian`.
Thời gian MSDD offline: 79–355 s/clip (206 s audio mất 355 s) — chỉ dùng cho final.

### Embedding bake-off (EER + clustering DER)

| Model | EER | Cluster DER (macro, 6 clip) |
|---|---|---|
| WeSpeaker ResNet34 (đang dùng) | 11.18% | 21.14% |
| WeSpeaker ResNet293 | 6.96% | 17.23% |
| CAM++ (voxceleb ONNX) | 7.02% | 23.98% |
| ReDimNet2+ (ONNX) | **4.58%** | **17.23%** |

Cùng frontend fbank 80-dim, CMN; cluster utterance-level với oracle k nên DER chỉ để so sánh tương đối.
ReDimNet2+/ResNet293 tốt hơn ResNet34 rõ rệt về EER; cần A/B trên giọng thật trước khi đổi mặc định.

### A/B embedding trên live pipeline

Chạy cùng clip qua dịch vụ web với hai backend embedding (cùng segmentation/endpointing, cùng
linker embedding-only), thu các turn `diar-live` rồi chấm DER với RTTM tham chiếu:

| Clip | ResNet34 DER | ReDimNet2+ DER | Turn giống nhau |
|---|---|---|---|
| vi_5spk_overlap_100 | 35.53% | 35.53% | 13/13 |
| vi_4spk_fast_70 | 91.70% | 91.70% | 10/10 |

Hai backend cho **cùng kết quả turn** trên các clip này: chênh lệch EER offline (11.2% vs 4.6%)
không chuyển thành thay đổi nhãn ở mức utterance (mỗi completion thường chỉ một giọng, ngưỡng
linker quyết định nhiều hơn chất lượng embedding). Chưa kết luận được lợi ích live; cần thử trên
bản ghi họp thật dài hơn và/hoặc giảm ngưỡng để embedding có ảnh hưởng. Mặc định vẫn ResNet34.

### CDER (thấp hơn tốt hơn)

| Clip | Nemotron | pyannote | MSDD | fused N+M | fused 3 |
|---|---|---|---|---|---|
| vi_5spk_overlap_100 | 0.000 | 0.818 | 0.091 | 0.091 | 0.182 |
| vi_94 | 0.308 | 0.000 | 0.000 | 0.231 | 0.077 |
| stress10 | 0.375 | 0.875 | 0.125 | 0.229 | 0.292 |
| ES2011a_300 | 0.556 | 1.333 | 2.222 | 1.185 | 2.074 |

CDER và DER không luôn cùng hướng (Nemotron tốt ở CDER clip overlap nhưng DER 2.41% so với MSDD 11.98%);
nên báo cáo cả hai. DiarizationLM chưa chạy: cần checkpoint/JAX stack và reference word-speaker
(forced alignment) — để giai đoạn sau; substitute hiện có là LLM naming evidence-constrained.

## 11. Khuyến nghị cập nhật

1. **P0**: xây gold set thật + annotation entity/action; cross-session enrollment với 2–3 mẫu/người.
2. **P1**: thêm global speaker resolution cho meeting dài; giữ live linker nhưng tái clustering/relabel offline.
3. **P1**: đã đo GPU contention sơ bộ: peak 4.8 GB/12 GB, utilization 100%; cần đo thêm multi-session/P95 latency. Global re-clustering naive k-means thất bại; cần prototype/cannot-link.
4. **P2**: chỉ thử Qwen/MOSS sau khi có weights/endpoint và gold set; không đổi model chỉ vì benchmark TTS.
5. **P3**: fine-tune chỉ sau khi có dữ liệu thật đủ lớn và lỗi lặp lại.

## 12. Kết luận cập nhật

Pipeline tốt nhất vẫn là cascade hiện tại cho **meeting ngắn/trung bình**. Với **meeting dài**, cần thêm global speaker resolution/offline diarization; với **enrollment**, cần nhiều mẫu và threshold thấp hơn (0.45) nhưng phải kiểm soát false accept. Chưa có bằng chứng để đổi large-v3, ResNet34 hay Nemotron.
