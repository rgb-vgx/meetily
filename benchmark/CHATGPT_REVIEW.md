# ChatGPT review — benchmark và hướng đi

Nguồn: hỏi ChatGPT ngày 28/11/2026 với bối cảnh pipeline + kết quả P0–P3. Nội dung dưới đây là khuyến nghị tham khảo, không phải kết quả đo mới.

## Kết luận

- Không đổi backbone ở thời điểm này.
- Điểm nghẽn thực sự là speaker consistency theo thời gian, cross-session identity, entity/action; không phải thiếu model lớn hơn.
- Chuyển trọng tâm từ model benchmarking sang measurement engineering + global speaker resolution + entity extraction.

## Độ tin cậy kết quả

| Kết quả | Độ tin cậy | Nhận định |
| --- | --- | --- |
| large-v3 > PhoWhisper trên clean | Cao | Tiếp tục large-v3 |
| large-v3 noisy > PhoWhisper | Trung bình | Cần thêm speaker/domain/noise |
| Nemotron tốt trên stress10 | Trung bình | 206 s chưa đại diện meeting dài |
| Nemotron > DiariZen | Thấp–TB | Dataset/số clip chưa đồng nhất |
| Sortformer 18.29% | Thấp | 6 clip, không stress10 |
| 10/10 identity trên stress10 | Trung bình | Chưa chứng minh generalization |
| Long20 drift | Cao | Vấn đề thực tế |
| Cross-session 4/13 | TB–cao | Enrollment là vấn đề lớn |
| Entity/action | TB | Action keyword 60% là tín hiệu đáng chú ý |

Ba lỗi đo lường: DER không đồng nhất collar/overlap/UEM/mapping; identity accuracy và DER không đo cùng thứ; leakage/sample-size bias (TTS, tune threshold trên test, ghép stress10 6 lần không thay meeting thật).

## Ưu tiên

1. **Global speaker resolution offline** (không đưa vào live): prototype/segment embeddings, lọc segment ngắn/overlap/low-confidence, cannot-link, chỉ merge khi đủ bằng chứng. Mục tiêu long20: re-entry ≥90%, DER giảm ≥3 điểm, false merge không tăng, live latency không đổi.
2. **Multi-sample enrollment + score normalization/calibration**: không hạ threshold 0.45 trên production; lưu 3–10 segment chất lượng cao, lọc nhiễu, cohort normalization, đo EER/FAR/FRR/TAR@FAR=1% khi gallery tăng.
3. **Gold set 4–6 h + entity/action evaluation**: ưu tiên hơn MOSS/Qwen/fine-tune. Tách lỗi ASR fidelity, entity normalization, action extraction. Không dùng một metric chung.
4. **Hoãn P2/P3**: MOSS/Qwen/fine-tune chưa có ROI cho đến khi có gold set; Nemotron 30B không phù hợp hardware.

## 3 việc trong 2 tuần

| # | Việc | Metric | Thành công |
| --- | --- | --- | --- |
| 1 | Gold set thật 4–6 h + evaluator cố định | DER/JER, attribution F1, entity exact, action F1 | reproducible benchmark |
| 2 | Offline global speaker resolution | re-entry ≥90%, DER giảm ≥3 điểm, false merge không tăng | long20 ổn định hơn |
| 3 | Multi-sample enrollment + entity/action correction | TAR@FAR=1%, entity exact, owner/action/deadline F1 | cải thiện trên held-out |

## Quyết định thành phần

| Thành phần | Quyết định |
| --- | --- |
| Silero VAD | Giữ |
| Nemotron diarization | Giữ |
| WeSpeaker ResNet34 | Giữ, cải thiện enrollment |
| large-v3 | Giữ baseline |
| Word attribution | Giữ, tăng calibration |
| Offline refine | Phát triển global resolution |
| MOSS | Hoãn |
| Qwen3-ASR | Hoãn đến khi có gold set |
| Fine-tune | Hoãn |
| Entity/action | Đầu tư ngay |

## Cập nhật sau review (28/11)

- **MOSS-Transcribe-Diarize** đã tải sạch và chạy: DER stress10 9.9%, complex5 6.0%; text WER 21.8%; hybrid MOSS diar + large-v3 word attribution 94.9%. Mạnh cho offline diarization nhưng over-split 12 speaker.
- **Qwen3-ASR**: 1.7B WER clean 13.1%, stress10 28.1%; 0.6B stress10 65.5%. Không thay large-v3 cho meeting phức tạp.
- **Global re-clustering naive k-means**: long20 DER 43.7%, attribution 64.9% — tệ hơn baseline; cần prototype/cannot-link/quality filtering.
- **P0 gold set thật 4–6 h** và **P3 fine-tune 10–30 h** vẫn blocked vì chưa có dữ liệu thật/annotation.
