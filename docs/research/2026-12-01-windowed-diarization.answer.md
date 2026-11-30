# 2026-12-01 — Windowed diarization cho meeting >8 speaker — Answer

- **Trạng thái:** đã có câu trả lời
- **Model/AI:** external AI (user-provided)
- **Prompt:** [2026-12-01-windowed-diarization.prompt.md](2026-12-01-windowed-diarization.prompt.md)

## Câu trả lời

# Technical Review & Implementation Blueprint: Windowed Orchestrator cho Speaker Diarization trên 8 Speakers

> **Phạm vi:** Meeting Intelligence Service chạy local/on-prem, audio tiếng Việt, hơn 8 participants, RTX 3060 12 GB. Tài liệu tổng hợp review kiến trúc, thiết kế thuật toán, pseudocode, tham số thử nghiệm, evaluation và roadmap triển khai.
>
> **Nguyên tắc:** Không sử dụng cloud API hoặc gửi audio ra ngoài thiết bị/mạng nội bộ. Các thông số nêu dưới đây là starting points cho benchmark, không phải kết quả đã được xác nhận trên hệ thống.

---

## 1. Executive verdict

**Windowed orchestrator là hướng đáng thử cho near-live diarization, nhưng prototype hiện tại chưa giải quyết đúng bottleneck chính.** Không nên tiếp tục tối ưu chỉ bằng cách thay đổi window length hoặc cosine threshold.

Ba kết luận quan trọng:

1. **Windowing không tự giải quyết giới hạn concurrent speakers.** Chia audio thành các cửa sổ ngắn có thể giảm số speaker identities xuất hiện trong một inference context, nhưng không làm giảm số người đang nói đồng thời. Nếu thực sự có hơn 8 nguồn giọng nói đồng thời, chia 20 giây thành 10 hoặc 5 giây không giải quyết được capacity limit.
2. **Stress10 hiện tại chỉ ra cross-window identity linking là bottleneck đáng ưu tiên.** Các windows có 2–5 local speakers, thấp hơn giới hạn 8 slots, nhưng kết quả tạo 22 global identities cho 10 người thật. Đây là dấu hiệu mạnh của over-splitting trong embedding aggregation, matching hoặc clustering. Chưa có bằng chứng cho thấy window length là nguyên nhân chính.
3. **Không nên dùng một embedding và một cosine threshold để quyết định identity lâu dài.** Utterance ngắn, overlap, microphone distance, reverberation, noise và speaker variation có thể làm similarity thay đổi đáng kể. Cần nhiều utterance-level evidence, prototype quality và constraint-aware matching.

### Kiến trúc đề xuất

- **Live:** duy trì một persistent Nemotron streaming session; thêm VAD, overlap detection, turn aggregation, ResNet34 embedding collector và online Global Identity Manager. Cho phép `provisional`, `tentative` hoặc `unknown` thay vì ép gán speaker.
- **Near-live:** rolling windows với overlap; Nemotron offline cho từng window; nối identities bằng overlap bridge, multi-prototype embeddings và constrained clustering. Chỉ xử lý lại vùng mơ hồ bằng MSDD hoặc một TS-VAD local nếu benchmark chứng minh có lợi.
- **Final:** chạy offline diarization/re-clustering trên toàn recording; finalizer được phép sửa provisional identities nhưng phải phát revision events và giữ history.

**Ưu tiên triển khai:** sửa Global Identity Manager và audit 22 identities của Stress10 trước khi xây adaptive windowing, speaker-count model hoặc TS-VAD.

---

## 2. Bối cảnh và số liệu đầu vào

### 2.1. Product context

- Meeting-note service self-hosted, fork từ Meetily, service-only.
- Browser gửi 16 kHz mono PCM qua WebSocket đến Python service.
- Live diarization: NVIDIA Nemotron-3-Diarization (100M), 8 output speaker slots, streaming AOSC/FIFO; có thể dùng local C SDK helper hoặc realtime WebSocket tags từ `nemo-speech serve` với `speaker_diarization=true`.
- Live ASR: faster-whisper large-v3 cho final text, Nemotron 3.5 ASR streaming cho drafts; merge ở word-level với diarization timestamps.
- Offline/final: large-v3 full-file ASR, final diarization, global speaker re-clustering/merge và summary.
- Hardware: một RTX 3060 12 GB; xử lý local-only.

### 2.2. Benchmark hiện có

Synthetic Vietnamese TTS, collar 0.25 s, overlap included:

| System | 3 speakers | 5 speakers | 10 speakers | Notes |
|---|---:|---:|---:|---|
| Nemotron raw diarization | 5.4% DER | 25.8% | 27.9% | 8-slot cap |
| Nemotron + ResNet34 live linker | — | — | 14.8% | Có split/merge rules |
| pyannote VAD + ResNet34 + AHC | 4.1% | 11.7% | 42.4% | Chưa có overlap-aware refinement |
| NeMo MSDD/TS-VAD offline | 1.0% | 8.6% | 8.0% | `diar_msdd_telephonic`, pairwise 2-speaker model composed to 10; 87–344 s trên 48–206 s audio |
| Long20 | — | — | 15.8% | 1,250 s, 10 speakers, Nemotron + linker + global re-clustering; MSDD chưa chạy |

Speaker embeddings: WeSpeaker ResNet34. Enrollment/cross-session linking đã có nhưng one-sample enrollment yếu: 4–5/13 real recordings được match.

MSDD checkpoint hiện tại là telephonic-domain, pairwise 2-speaker model, offline-only, RTF khoảng 1.6–1.8 trên RTX 3060.

### 2.3. Windowed prototype và Stress10

Prototype:

1. Chia audio thành fixed windows 20 s, hop 20 s, không overlap.
2. Chạy Nemotron offline trên từng window (`nemo-speech diarize --preset v3-offline`), nhận local speaker IDs 1–8.
3. Embed từng local speaker segment bằng ResNet34, tối đa 10 s mỗi embedding.
4. Dùng identity key `(window_index, local_speaker_id)`.
5. Merge local identities bằng constrained centroid merge, cosine threshold 0.60–0.68, duration-weighted centroids, cannot-link nếu segments overlap ít nhất 0.5 s.
6. Map clusters thành global integer speaker IDs.

Stress10: 206 s, 10 reference speakers, 3-way overlap:

- 11 windows; mỗi window có 2–5 local speakers.
- Threshold 0.60 tạo 22 global identities.
- DER 22.9%, accuracy 80.0%, purity 67.7%, IDs/truth 4.1.
- Threshold 0.50: 14 identities, DER 49.2%.
- Threshold 0.55: 18 identities, DER 33.7%.
- Threshold 0.60/0.65: 22/25 identities, DER 22.9%.

Kết luận chẩn đoán: prototype tốt hơn raw Nemotron 27.9% nhưng kém Nemotron + linker 14.8% và MSDD 8.0%. Identity linking đang over-split rõ rệt. Chưa có live latency measurement.

---

## 3. Phân biệt hai loại “speaker count”

Đây là phân biệt quan trọng nhất của toàn bộ thiết kế.

### 3.1. Total/unique speakers trong một window

`U(W)` là số distinct speakers xuất hiện tại bất kỳ thời điểm nào trong window `W`.

Ví dụ: window 20 giây có 10 người lần lượt nói, nhưng mỗi thời điểm chỉ có 1–2 người nói. Khi đó `U(W)=10`, còn concurrent count nhỏ.

Nếu 8-slot head thực sự chỉ duy trì tối đa 8 identities trong một inference context, windowing có thể giúp bằng cách chia đoạn để `U(W) <= 8`.

### 3.2. Concurrent speakers tại một thời điểm

`C(t)` là số nguồn giọng nói đang hoạt động đồng thời tại thời điểm `t`.

Ví dụ: 9 người cùng nói tại một thời điểm thì `C(t)=9`. Chia window ngắn hơn không làm số concurrent speakers giảm.

Nếu 8-slot head giới hạn số nguồn giọng nói có thể biểu diễn đồng thời, windowing không thể vượt giới hạn đó.

### 3.3. Điều cần xác minh về Nemotron

Không nên mặc định 8 output slots có nghĩa chính xác là “8 concurrent speakers” hoặc “8 unique speakers/window”. Cần controlled test để xác định model thực sự quản lý slots như thế nào:

1. 8 speakers lần lượt nói trong một window.
2. 9 speakers lần lượt nói trong một window.
3. 8 speakers nói đồng thời.
4. 9 speakers nói đồng thời.
5. 12 speakers xuất hiện trong window nhưng concurrent count tối đa là 3.
6. Speaker rời cuộc hội thoại rồi quay lại sau một khoảng dài.
7. Slot có được tái sử dụng hay không, và local ID có giữ ổn định trong streaming state không.

Ba cách diễn giải — giới hạn unique identities trong inference context, concurrent active speakers, hoặc identities lưu trong streaming state — dẫn đến các kiến trúc khác nhau.

---

## 4. Critique prototype hiện tại

### 4.1. Một centroid đại diện cho cả speaker là quá mong manh

Duration-weighted centroid có thể bị kéo lệch bởi embedding của utterance bị nhiễm overlap, noise hoặc diarization error. Ví dụ, cùng một người có:

- utterance gần microphone, sạch;
- utterance xa microphone, nhiều reverberation;
- utterance bị overlap với speaker khác.

Nếu embedding chất lượng thấp nhưng duration dài, nó vẫn có thể tác động lớn lên centroid. Những embedding mới sau đó sẽ khó match hơn.

**Khuyến nghị:** dùng multi-prototype cluster. Mỗi global speaker giữ một tập 3–8 embedding anchors chất lượng cao (ban đầu thử tối đa 5 prototypes). Centroid có thể giữ để tính nhanh nhưng không phải nguồn quyết định duy nhất.

### 4.2. Local track không đồng nghĩa với embedding tốt

Một local speaker track do diarizer tạo ra có thể chứa nhiều utterances chất lượng rất khác nhau. Cần cắt từng utterance và tạo embedding evidence riêng.

Các samples nên loại hoặc giảm trọng số:

- utterance quá ngắn;
- overlap ratio cao;
- speech duration thấp so với crop;
- VAD confidence thấp;
- clipping, noise hoặc reverberation nặng;
- sát turn boundary hoặc segment boundary đáng ngờ.

Không đưa embedding kém chất lượng vào prototype anchors. Giữ metadata để phân tích và thử refinement sau.

### 4.3. Fixed windows không tạo bằng chứng chung ở boundary

Không overlap khiến speaker xuất hiện cuối window A và đầu window B không có audio region chung để so khớp. Overlap window tạo identity bridge: cùng một đoạn audio được quan sát ở hai lần inference.

Tuy nhiên, không nên cộng duration của vùng overlap hai lần vào centroid. Đây là cùng một audio evidence.

### 4.4. Hard constraints và soft evidence đang bị trộn lẫn

| Signal | Vai trò |
|---|---|
| Hai clean speaker tracks đồng thời trong cùng một lần inference | Strong cannot-link |
| Cùng một clean speech source trong shared region của hai windows | Strong must-link |
| Cosine similarity cao | Soft evidence |
| Hai turns cách nhau vài giây | Temporal evidence yếu |
| Enrollment match tốt qua nhiều samples | Strong evidence |
| Một enrollment sample duy nhất | Weak-to-medium evidence |
| Hai segments có timestamps overlap nhưng đến từ hai windows khác nhau | Không đủ để kết luận cannot-link |

**Cảnh báo:** cannot-link dựa trên timestamp overlap giữa hai windows là sai trong rolling-window setting. Cùng một speaker có thể được nhận diện trong cả hai windows và có segment timestamps overlap. Cannot-link phải dựa trên bằng chứng rằng hai nguồn giọng nói khác nhau thực sự tồn tại đồng thời.

### 4.5. Các lỗi chính

| Lỗi | Nguyên nhân có thể | Hướng xử lý |
|---|---|---|
| Một speaker bị tách thành nhiều IDs | Embedding ngắn, acoustic variation, thiếu bridge | Multi-prototype, overlap bridge, delayed merge |
| Hai speakers bị merge | Cosine cao, voice similarity | Calibrated scorer, cannot-link, cluster consistency |
| Cluster bị nhiễm | Low-quality embedding được đưa vào centroid | Prototype update chỉ với quality cao |
| ID nhảy tại boundary | Local IDs bị permutation | Bipartite overlap matching |
| Segment trùng nhau | Hai windows xử lý cùng audio | Core ownership, timestamp deduplication |
| Window có quá nhiều identities | Window quá dài/nhiều turns | Adaptive split nếu slot semantics cho phép |
| >8 concurrent speakers | Model capacity | Target-conditioned path hoặc explicit overflow |
| Short utterance không đủ nhận dạng | Thiếu speech evidence | Provisional/unknown, chờ thêm samples |

---

## 5. Kiến trúc tổng thể đề xuất

Tách hệ thống thành bốn tầng:

```text
16 kHz mono PCM
       |
       v
+---------------------------+
| 1. Audio Analysis         |
| VAD / overlap / count     |
| turn candidates           |
+---------------------------+
       |
       +------------------------------+
       |                              |
       v                              v
+----------------------+     +-------------------------+
| 2A. Live Path        |     | 2B. Near-live Path      |
| Persistent Nemotron  |     | Rolling windows         |
| Streaming diarization|     | Nemotron offline        |
+----------------------+     +-------------------------+
       |                              |
       +---------------+--------------+
                       |
                       v
+--------------------------------------+
| 3. Global Identity Manager           |
| ResNet34 / quality / bridge matching |
| multi-prototype / constraints        |
+--------------------------------------+
                       |
                       v
+--------------------------------------+
| 4. Ambiguity Resolver & Finalizer    |
| Selective MSDD / targeted TS-VAD     |
| full-meeting reconciliation          |
+--------------------------------------+
```

Live và near-live không nên có hai identity systems độc lập. Cả hai gửi local observations/evidence vào cùng Global Identity Manager.

---

## 6. Audio analysis: VAD và overlap/count detection

### 6.1. VAD không phải speaker-count detector

Binary VAD trả lời speech/non-speech, không trả lời có bao nhiêu speakers đang nói đồng thời.

Cần hai thành phần riêng:

1. **Speech activity detector:** tìm speech regions và tạo utterance candidates.
2. **Overlap / speaker-count detector:** ước lượng overlap và concurrent speaker count.

### 6.2. Hướng model local

Có thể bắt đầu bằng một local multi-label speech activity / segmentation model, ví dụ pyannote segmentation model nếu license, weights và khả năng chạy local phù hợp. Không được coi binary VAD là overlap detector.

Nếu cần tự kiểm soát, thử lightweight CRNN hoặc Conformer-based count estimator trên log-Mel features.

Starting configuration:

| Parameter | Starting point |
|---|---:|
| Feature frame | 25 ms |
| Frame hop | 10 ms |
| Count-estimation hop | 100–250 ms |
| Context | 0.5–1.0 s |
| Output classes | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9+ |
| Input | Local 16 kHz mono audio |
| Training data | Synthetic mixtures + annotated real meetings |

Không cần đếm chính xác 9, 10, 11 người ở mọi frame ngay từ phiên bản đầu. Ưu tiên detector đáng tin cậy để cảnh báo overlap phức tạp và khả năng vượt 6–8 concurrent speakers. Lớp `9+` chủ yếu dùng làm overload signal.

Count estimator không xác định identity. Nó chỉ đánh giá độ phức tạp của audio.

---

## 7. Window selection và scheduling

### 7.1. Adaptive windowing, không phải fixed time là điều kiện duy nhất

Dùng hai tín hiệu:

- `C_hat(t)`: concurrent speaker count ước lượng từ overlap/count detector.
- `U_hat(W)`: số unique local speaker tracks mà diarization model tạo ra trong window `W`.

`C_hat(t)` dùng cảnh báo concurrent overload. `U_hat(W)` dùng đánh giá số identities trong inference context. Hai đại lượng không thay thế nhau.

### 7.2. Starting parameters

| Parameter | Near-live starting point |
|---|---:|
| Window length | 20 s |
| Hop | 16 s |
| Overlap | 4 s |
| Core output region | 16 s |
| Target local speaker tracks/window | ≤6 |
| Split warning | ≥7 local speaker IDs |
| Hard overload flag | Có bằng chứng >8 concurrent speakers hoặc model slot saturation |
| Minimum child window | 8 s |
| Maximum window | 30 s |

Target 6 là safety margin, cần so sánh với target 7. Không được xem đây là ngưỡng đã được xác thực.

### 7.3. Adaptive split

Ưu tiên split tại:

1. Low-energy gap giữa hai turns.
2. Turn boundary có VAD confidence cao.
3. Vùng ít overlap và activity ổn định.
4. Midpoint chỉ là lựa chọn cuối.

Không split giữa utterance hoặc vùng overlap cao nếu tránh được.

Pseudocode:

```python
def select_window(audio, start, end):
    result = diarize(audio[start:end])

    if result.has_unreliable_speaker_assignment:
        return mark_for_review(result)

    if result.unique_local_speakers <= 6:
        return accept(result)

    cut = find_best_cut(
        audio,
        prefer_silence=True,
        prefer_turn_boundary=True,
        avoid_overlap=True,
    )

    if cut is not None and child_windows_are_valid(cut):
        return (
            select_window(audio, start, cut),
            select_window(audio, cut, end),
        )

    if result.concurrent_count_estimate > 8:
        return mark_overload(result)

    return mark_for_review(result)
```

Không chia nhỏ vô hạn. Cần minimum child duration, recursion limit và fallback state.

### 7.4. Khi thực sự có hơn 8 concurrent speakers

Windowing không thể làm giảm concurrent count. Fallback nên là:

- target-conditioned diarization/TS-VAD nếu có speaker prototypes/enrollment phù hợp;
- pairwise MSDD trên selected crops nếu candidate set đủ nhỏ và compute khả thi;
- explicit `over_capacity` hoặc `speaker_unknown` nếu chưa giải quyết được.

Không ép gán một trong tám slot nếu evidence không đủ.

### 7.5. Windowing ablation

| Experiment | Window | Hop | Overlap | Mục đích |
|---|---:|---:|---:|---|
| W0 | 20 s | 20 s | 0 s | Existing baseline |
| W1 | 20 s | 18 s | 2 s | Overlap nhỏ |
| W2 | 20 s | 16 s | 4 s | Primary proposal |
| W3 | 20 s | 10 s | 10 s | Context/bridge lớn |
| W4 | 12 s | 8 s | 4 s | Ít unique identities/window |
| W5 | 30 s | 24 s | 6 s | Context dài |
| W6 | Adaptive | Adaptive | 2–6 s | Adaptive split |

Đánh giá DER, JER, global identity count, split/merge rate, RTF và GPU peak memory. Window ngắn có thể làm utterances quá ngắn cho embedding; cần đo cả embedding quality.

---

## 8. Boundary handling và overlap windows

### 8.1. Ví dụ 20 s / 16 s / 4 s

```text
Window 0: [0 ---------------- 20]
Window 1:                 [16 ---------------- 36]
Window 2:                                   [32 ---------------- 52]

Shared regions:             [16--20]        [32--36]
```

Mỗi window có core ownership dài 16 giây. Ví dụ ownership:

```text
W0 core: [0----------------18]
W1 core:                 [18----------------34]
W2 core:                                   [34----------------50]
```

Các mốc 18 s và 34 s chỉ là output ownership boundaries, không phải điểm cắt audio trước inference.

Quy tắc:

1. Gửi full window 20 s vào Nemotron.
2. Có thể sử dụng toàn bộ window để xây evidence.
3. Chỉ emit segments thuộc core của window đó.
4. Shared region dùng cho identity matching, không emit duplicate segments.
5. Khi segment cắt qua core boundary, clip segment theo ownership rule và giữ boundary metadata.
6. Window đầu tiên bắt đầu output tại 0; window cuối kéo core đến hết recording.
7. Không cộng embedding evidence của cùng một shared audio region hai lần.

### 8.2. Bridge Coverage

Bổ sung metric:

```text
Bridge Coverage =
  local tracks có đủ evidence trong shared regions
  --------------------------------------------------
  tổng local tracks cần nối giữa các windows
```

Nếu Bridge Coverage thấp, thử overlap 6–8 giây. Nếu coverage cao mà vẫn over-split, nguyên nhân có thể nằm ở embedding hoặc clustering.

---

## 9. Global Identity Manager

### 9.1. Data model

Không coi `(window_index, local_speaker_id)` là global identity. Đó chỉ là local observation.

| Entity | Vai trò |
|---|---|
| `Window` | Lần inference trên một audio crop |
| `LocalTrack` | Speaker track trong một window |
| `UtteranceEvidence` | Speech sample dùng tạo embedding |
| `SpeakerPrototype` | Embedding anchor chất lượng cao |
| `GlobalSpeaker` | Identity xuyên suốt meeting |
| `IdentityLink` | Must-link, cannot-link hoặc soft match |
| `SpeakerRevision` | Lịch sử thay đổi assignment |

### 9.2. Utterance-level embedding extraction

Starting points:

| Duration | Cách dùng |
|---|---|
| <1 s | Không dùng để quyết định global identity |
| 1–2 s | Evidence yếu |
| 2–4 s | Candidate embedding |
| 4–8 s | Ưu tiên làm evidence/prototype |
| 8–10 s | Anchor nếu sạch và không overlap |

Không cắt một utterance dài thành nhiều crop gần như giống nhau rồi coi đó là nhiều independent evidence.

Ví dụ metadata:

```python
from dataclasses import dataclass
import numpy as np

@dataclass
class UtteranceEvidence:
    start: float
    end: float
    embedding: np.ndarray
    speech_duration: float
    overlap_ratio: float
    vad_confidence: float
    estimated_snr: float
    boundary_quality: float
    window_id: str
    local_track_id: str
```

Quality metadata có thể được bổ sung dần. Giai đoạn đầu ưu tiên duration, overlap ratio, VAD confidence và boundary quality.

### 9.3. Multi-prototype cluster

Mỗi GlobalSpeaker nên lưu nhiều prototype, chẳng hạn 3–8 (bắt đầu thử tối đa 5), thay vì chỉ một centroid.

```python
@dataclass
class SpeakerPrototype:
    embedding: np.ndarray
    duration: float
    quality_score: float
    source_track_id: str
    source_window_id: str
    start: float
    end: float
```

Prototype nên đến từ các lượt phát biểu độc lập, thời điểm khác nhau hoặc điều kiện acoustic khác nhau. Chỉ update bằng high-quality evidence.

Baseline similarity scorer:

```python
def prototype_similarity(candidate, prototypes, cosine):
    similarities = sorted(
        (cosine(candidate, p.embedding) for p in prototypes),
        reverse=True,
    )

    if not similarities:
        return None
    if len(similarities) == 1:
        return similarities[0]

    top2_mean = sum(similarities[:2]) / 2.0
    return 0.5 * similarities[0] + 0.5 * top2_mean
```

Đây chỉ là baseline để ablate multi-prototype, chưa phải scorer cuối cùng. Không mặc định threshold cũ 0.60–0.68 còn phù hợp.

### 9.4. Local labels bị permutation

Local IDs giữa windows không có ý nghĩa cố định. Không được làm:

```python
global_id = local_speaker_id
```

Phải đối chiếu tracks bằng audio evidence. Với hai windows liền kề, tạo bipartite matching dựa trên shared region. Hungarian algorithm có thể tìm assignment một-một tốt nhất, nhưng cần dummy unmatched nodes và confidence gates. Không tự động merge mọi cặp được Hungarian chọn.

### 9.5. Overlap bridge matching

Với shared region, tính các feature:

- `activity_iou`: IoU của speech activity masks theo bins 100 ms;
- `embedding_similarity`: cosine giữa clean embedding evidence trong shared region;
- `segment_intersection`: thời lượng activity tương ứng;
- `quality`: chất lượng evidence.


Định nghĩa:

\[
IoU(a,b)=\frac{|A_a\cap A_b|}{|A_a\cup A_b|}
\]

Không dùng activity IoU một mình. Hai speakers overlap có thể cùng active ở cùng timestamp nhưng là hai identities khác nhau.

Một baseline score để thử nghiệm:

\[
S_{bridge}=0.4S_{activity}+0.6S_{embedding}
\]

Chỉ dùng khi có đủ clean shared speech. Nếu không đủ evidence thì trả `unmatched`, không ép matching.

Starting gates:

```yaml
bridge:
  min_clean_shared_speech_seconds: 1.5
  min_activity_iou: 0.5
  require_embedding_agreement: true
  require_assignment_margin: true
  unmatched_allowed: true
```

Các giá trị này phải calibration bằng Stress10/validation set.

Cost matrix:

\[
C_{ij}=1-S_{bridge}(A_i,B_j)
\]

Dùng Hungarian assignment với dummy unmatched nodes. Một bridge chỉ trở thành hard must-link nếu:

1. Có đủ clean shared speech duration.
2. Embedding similarity vượt threshold đã calibration.
3. Score tốt hơn phương án thứ hai đủ margin.
4. Không mâu thuẫn với cannot-link.

Ví dụ minh họa (scores không phải benchmark):

| Window A | Window B | Score | Decision |
|---|---|---:|---|
| local_1 | local_3 | 0.94 | Must-link nếu qua tất cả gates |
| local_2 | local_1 | 0.91 | Must-link nếu qua tất cả gates |
| local_3 | local_2 | 0.43 | Reject |

Nếu speaker không nói trong shared region, bridge không tồn tại. Khi đó dùng global multi-prototype matching và có thể giữ track ở `tentative`.

### 9.6. Candidate-to-cluster scoring

Một scorer có thể kết hợp:

- `embedding_max`: similarity cao nhất với prototype;
- `embedding_top2_mean`: trung bình hai prototype gần nhất;
- `embedding_median`: similarity median;
- `bridge_score`: shared-region evidence;
- `enrollment_score`: enrollment similarity;
- `prototype_dispersion`: độ phân tán trong cluster;
- `candidate_quality`, `cluster_quality`;
- `time_gap`: temporal continuity, trọng số nhỏ.

Mô hình đề xuất:

\[
P(\text{same}\mid x,c)=f(s_{max},s_{top2},s_{median},s_{bridge},s_{enroll},q_x,q_c,\Delta t)
\]

Bắt đầu với Logistic Regression trên labeled positive/negative pairs vì dễ kiểm tra và calibration. Chỉ cân nhắc MLP khi dataset đủ lớn.

Pair training phải gồm:

- same speaker, cùng session/microphone;
- same speaker, khác distance/noise/reverb;
- different speakers có voice similarity cao;
- different speakers trong overlap;
- short/long utterance;
- synthetic và real samples.

Không dùng cosine threshold 0.60–0.68 như quyết định cuối. Chọn threshold theo FAR/FRR trên validation set.

Có thể định nghĩa auto-link threshold theo mục tiêu FAR, ví dụ thử target FAR ≤0.5% trên validation. Nếu scorer được calibration thành probability, `P_same >= 0.995` có thể là một giả thuyết ban đầu để kiểm tra, không phải giá trị mặc định đã được chứng minh.

Quyết định:

| Condition | Action |
|---|---|
| Score ≥ auto threshold, đủ quality, không conflict và có margin | Confirmed auto-link |
| Score nằm vùng review | Tentative link, đợi evidence |
| Score thấp hoặc thiếu quality | Provisional identity / unknown |

Ví dụ hai candidates 0.97 và 0.96 không nên auto-link chỉ vì best score cao: margin quá thấp.

### 9.7. Enrollment

One-sample enrollment hiện match 4–5/13 recordings, nên không thể dựa vào nó như identity oracle.

Nếu có enrollment:

- Thu 3–5 samples, mỗi sample 5–10 s speech sạch.
- Lưu nhiều prototypes, không chỉ một mean embedding.
- Đánh giá same-mic và cross-mic.
- Có trạng thái `unverified` khi similarity không đủ.
- Không ép track vào enrollment identity nếu evidence kém.

Enrollment là evidence hỗ trợ giảm ambiguity, không thay thế speaker linker.

### 9.8. Cannot-link và must-link

**Must-link:**

- High-confidence overlap bridge;
- high-confidence enrollment match được xác nhận bằng nhiều samples;
- identity match có evidence độc lập đủ mạnh.

**Cannot-link:**

- Hai clean source tracks thực sự đồng thời trong cùng inference;
- có bằng chứng độc lập rằng hai voice sources khác nhau cùng tồn tại.

Không suy ra cannot-link chỉ từ timestamp overlap của hai window. Cùng một speaker có thể xuất hiện ở cả hai window.

### 9.9. Constrained assignment pseudocode

```python
def process_window(window, identity_manager):
    diarization = run_nemotron_offline(window.audio)
    tracks = build_local_tracks(
        diarization,
        global_time_offset=window.start,
    )

    for track in tracks:
        track.evidence = extract_quality_embeddings(
            audio=window.audio,
            segments=track.segments,
            min_duration=2.0,
            preferred_duration=(4.0, 8.0),
            max_duration=10.0,
            exclude_high_overlap=True,
        )
        track.quality = estimate_track_quality(track.evidence)

    bridge_matches = match_tracks_in_window_overlap(
        tracks,
        identity_manager.previous_window_tracks,
    )

    for left, right in bridge_matches:
        if left.confidence >= MUST_LINK_THRESHOLD:
            identity_manager.add_must_link(left, right)

    # Cannot-link chỉ dựa trên clean simultaneous-source evidence
    # trong cùng inference context.
    for a, b in pairs(tracks):
        if strong_concurrent_speech_evidence(a, b):
            identity_manager.add_cannot_link(a, b)

    for track in tracks:
        track.enrollment_candidates = (
            identity_manager.find_enrollment_candidates(track.evidence)
        )

    candidate_edges = []
    for track in tracks:
        if not track.has_reliable_embedding:
            identity_manager.keep_unresolved(track)
            continue

        for cluster in identity_manager.clusters:
            if identity_manager.has_cannot_link(track, cluster):
                continue

            p_same = calibrated_same_speaker_score(
                track=track,
                cluster=cluster,
                enrollment=track.enrollment_candidates,
                temporal_bridge=bridge_matches,
            )
            candidate_edges.append((track, cluster, p_same))

    assignments = constrained_assignment(
        tracks=tracks,
        clusters=identity_manager.clusters,
        candidate_edges=candidate_edges,
        cannot_link=identity_manager.cannot_links,
    )

    for track in tracks:
        match = assignments.get(track.id)

        if (
            match is not None
            and match.p_same >= AUTO_LINK_THRESHOLD
            and track.quality >= MIN_QUALITY
            and match.margin >= MIN_MARGIN
            and not identity_manager.has_cannot_link(track, match.cluster)
        ):
            identity_manager.attach(track, match.cluster, status="confirmed")

        elif match is not None and match.p_same >= REVIEW_THRESHOLD:
            identity_manager.attach_provisionally(
                track, match.cluster, status="tentative"
            )

        else:
            identity_manager.create_provisional_identity(track)

    identity_manager.update_prototypes(
        tracks,
        only_high_quality=True,
    )
    identity_manager.store_window_tracks(tracks)
```

### 9.10. Periodic cluster reconciliation

Không chỉ dùng online greedy matching. Kết hợp:

- incremental assignment để cập nhật live;
- periodic constrained agglomerative clustering để sửa provisional clusters;
- hard must-link/cannot-link;
- multi-prototype cluster scoring;
- cluster consistency check sau từng merge.

Pseudocode:

```python
def reconcile_clusters(identity_manager):
    clusters = identity_manager.get_non_final_clusters()

    for a, b in identity_manager.must_link_edges:
        if not identity_manager.conflicts_with_cannot_link(a, b):
            identity_manager.union(a, b)

    edges = []
    for cluster_a, cluster_b in all_cluster_pairs(clusters):
        if identity_manager.has_hard_conflict(cluster_a, cluster_b):
            continue

        score = calculate_cluster_similarity(
            cluster_a,
            cluster_b,
            method="multi_prototype",
        )
        margin = calculate_best_candidate_margin(
            cluster_a, cluster_b, clusters
        )

        if (
            score >= identity_manager.merge_threshold
            and margin >= identity_manager.margin_threshold
            and cluster_quality_is_valid(cluster_a, cluster_b)
        ):
            edges.append((score, cluster_a, cluster_b))

    edges.sort(reverse=True)

    for score, cluster_a, cluster_b in edges:
        # Re-check because previous merges may have changed clusters.
        if identity_manager.has_hard_conflict(cluster_a, cluster_b):
            continue
        if not passes_cluster_consistency_check(cluster_a, cluster_b):
            continue

        identity_manager.merge(
            cluster_a,
            cluster_b,
            preserve_revision_history=True,
        )

    return identity_manager
```

Không dùng connected components trên pairwise edges một cách ngây thơ. Ví dụ A match B, B match C nhưng A conflicts C: connected components sẽ merge cả ba sai. Phải kiểm tra constraint sau từng merge.

### 9.11. Pending Identity Pool

Khi local track chưa match được:

- không lập tức tạo confirmed identity;
- giữ provisional entity nếu UI cần hiển thị;
- lưu embedding evidence độc lập;
- so sánh lại với clusters trong các windows tiếp theo;
- chỉ promote khi có đủ evidence về novelty và uniqueness;
- nếu hết meeting vẫn không đủ evidence thì giữ `unknown/unresolved`, không ép merge.

Cần giới hạn thời gian/kích thước pool để không phình vô hạn.

---

## 10. Live vs near-live architecture

### 10.1. Latency semantics

Phân biệt:

- **Diarization label latency:** thời gian từ lúc speech xuất hiện đến khi có provisional speaker label.
- **Stable identity latency:** thời gian đến khi đủ evidence để xác nhận global speaker identity.

Provisional label dưới 2 giây có thể khả thi nếu streaming inference đáp ứng. Stable identity dưới 2 giây không thực tế cho mọi utterance, đặc biệt khi người nói chỉ phát biểu 0.5–1 giây hoặc xuất hiện ngắt quãng.

Không nên ép global identity quyết định khi evidence chưa đủ.

### 10.2. Latency budget — engineering targets

| Component | Target thiết kế |
|---|---:|
| Audio frame collection/buffering | 100–300 ms |
| VAD/overlap estimation | 50–150 ms |
| Nemotron streaming output | Đo trên runtime thực |
| Provisional diarization update | P95 ≤2 s nếu model đáp ứng |
| Identity matching | Mục tiêu <100 ms trên CPU |
| Near-live correction | 10–30 s |
| Final reconciliation | Sau offline processing |

Đây là target, không phải benchmark performance đã đo trên RTX 3060.

### 10.3. Cách chạy Nemotron

| Mode | Cách chạy |
|---|---|
| Live | Một persistent Nemotron streaming session |
| Near-live repair | Rolling/offline windows trên audio buffer |
| Final | Offline full-meeting processing |

Không reset Nemotron live mỗi 20 giây vì sẽ mất temporal context và tăng identity permutation. Không chạy hai Nemotron instances trên cùng mixed audio để kỳ vọng tăng capacity; hai instances không có nguồn thông tin độc lập để tạo thêm speaker capacity.

### 10.4. Live path

```text
Browser
  |
  | 16 kHz mono PCM
  v
WebSocket Audio Ingestion
  |
  v
Audio Ring Buffer
  |
  +-----------------------------+
  |                             |
  v                             v
Persistent Nemotron          VAD / Overlap Detector
  |                             |
  v                             v
Local stream speaker slots   Speech activity events
  |                             |
  +--------------+--------------+
                 |
                 v
           Turn Aggregator
                 |
                 v
        ResNet34 Embeddings
                 |
                 v
       Global Identity Manager
                 |
                 v
      Provisional Transcript/UI
```

Không chạy ResNet34 cho từng audio frame. Gom các segments liên tiếp theo local slot, đợi đủ speech duration, kiểm tra VAD/overlap, rồi mới embed.

### 10.5. Slot mapping

Tách ba lớp:

```text
Nemotron stream slot
        |
        v
Local stream speaker reference
        |
        v
Global speaker reference
```

Ví dụ `Nemotron slot 3 -> stream_speaker_03 -> global_speaker_07`.

Không dùng Nemotron slot làm global ID. Cần kiểm tra slot có được tái sử dụng sau khi speaker không active hay không và local ID ổn định đến đâu trong streaming state.

### 10.6. Near-live path

```text
Audio ring buffer
       |
       v
Window scheduler
       |
       v
20 s window / 16 s hop / 4 s overlap
       |
       v
Nemotron offline inference
       |
       v
Local tracks
       |
       v
Overlap bridge matching
       |
       v
Global Identity Manager
       |
       v
Revision events
```

Có thể chạy định kỳ, theo sự kiện khi confidence thấp, khi slot gần saturation, hoặc khi identity fragmentation xuất hiện. Giai đoạn đầu nên kích hoạt theo sự kiện để tránh GPU cost không cần thiết.

### 10.7. Identity states và revision events

States:

| State | Ý nghĩa |
|---|---|
| `provisional` | Mới tạo, chưa đủ evidence |
| `tentative` | Có candidate match nhưng chưa đạt auto-link threshold |
| `confirmed` | Đủ evidence để xác nhận |
| `unknown` | Không đủ evidence hoặc over-capacity |
| `final` | Đã được final reconciliation chốt |

Transcript segment nên reference immutable speaker entity key, không phụ thuộc trực tiếp vào label hiển thị.

Ví dụ:

```json
{
  "segment_id": "seg_00125",
  "speaker_ref": "speaker_entity_07",
  "speaker_revision": 3,
  "identity_status": "provisional",
  "text": "Chúng ta sẽ triển khai vào tuần sau."
}
```

Khi merge:

```json
{
  "event": "speaker.identity_merged",
  "old_speaker_ref": "speaker_entity_07",
  "canonical_speaker_ref": "speaker_entity_02",
  "revision": 4
}
```

Nguyên tắc UI:

- Không renumber speaker IDs sau mỗi lần merge.
- Không đổi label liên tục vì một embedding mới có similarity nhỉnh hơn.
- Chỉ auto-merge trường hợp high-confidence.
- Giữ revision history để audit/debug.
- Final diarization có thể sửa provisional labels qua explicit revision events.
- Khi chưa chắc, `unknown`/`tentative` tốt hơn gán nhầm người.

Event types có thể dùng:

```text
speaker.provisional
speaker.candidate_updated
speaker.confirmed
speaker.merged
speaker.alias_updated
segment.reassigned
speaker.finalized
```

---

## 11. MSDD và targeted TS-VAD cho ambiguous regions

### 11.1. MSDD-on-ambiguous-windows

Có thể dùng MSDD như ambiguity resolver, không phải live backend thứ hai.

Trigger candidates:

- window có 7–8 local identities hoặc slot saturation;
- overlap/count detector báo độ phức tạp cao;
- cluster scorer có hai candidates gần bằng nhau;
- embedding quality thấp;
- enrollment và global cluster mâu thuẫn;
- số speaker IDs tăng bất thường tại window boundary;
- một speaker bị split thành nhiều identities trong vùng ngắn.

Workflow:

1. Mở rộng crop quanh vùng lỗi, ví dụ 5–10 s mỗi phía.
2. Chọn top-2/top-3 candidate speakers từ Global Identity Manager.
3. Chạy pairwise MSDD cho cặp cần phân biệt nếu checkpoint/model interface hỗ trợ.
4. Kết hợp MSDD output với embedding và temporal evidence.
5. Chỉ sửa affected region.
6. Gửi revision vào global reconciliation.

RTF MSDD hiện có 1.6–1.8 nghĩa là:

| Audio đưa vào MSDD | Thời gian ước lượng |
|---:|---:|
| 10 phút | 16–18 phút |
| 20 phút | 32–36 phút |
| 60 phút | 96–108 phút |

Nếu chỉ xử lý 10% duration, chi phí lý tưởng giảm tương ứng xuống khoảng 10% các con số này, chưa tính scheduling/crop overhead và duplicated context. Đây là ước lượng tuyến tính từ RTF đã cung cấp.

Checkpoint telephonic-domain có thể mismatch với Vietnamese meeting audio wideband. DER 8.0% hiện có không đảm bảo trên 16-speaker real meeting.

### 11.2. Target-speaker VAD

TS-VAD nhận speaker representations làm điều kiện và dự đoán speech activity cho từng target speaker. Hữu ích khi:

- đã có candidate speakers;
- candidate có enrollment/prototypes đủ tốt;
- cần phân biệt ai nói trong overlap;
- số target cần kiểm tra trong crop không quá lớn.

TS-VAD không tự giải quyết cold-start speaker discovery. Nếu speaker mới chưa có prototype/enrollment, target conditioning không tự xác định được họ.

Thử top-4 candidates trước thay vì thiết kế ngay 16 targets.

### 11.3. Resolver flow

```text
Unknown / ambiguous segment
           |
           v
Global Identity Manager
           |
           v
Top 2–4 candidate speakers
           |
           +------> Pairwise MSDD
           |
           +------> Target-conditioned VAD
           |
           v
Evidence fusion
           |
           v
Local segment revision
```

Benchmark MSDD và TS-VAD như hai resolver riêng; không mặc định phải triển khai cả hai.

---

## 12. Evaluation design cho 16 speakers

### 12.1. Dataset matrix

| Dimension | Mức thử nghiệm |
|---|---|
| Total speakers | 3, 5, 8, 10, 12, 16 |
| Max concurrent speakers | 1–2, 3–4, 5–6, 7–8, 9–12 |
| Meeting duration | 2, 10, 20, 30, 60 phút |
| Overlap ratio | 0%, 5%, 15%, 30% |
| Overlap type | 2-way, 3-way, 4-way, 8+ nếu khả thi |
| Turn duration | 0.5–2 s, 2–5 s, 5–15 s, 15 s+ |
| SNR | Clean, high, medium, low |
| Acoustic environment | Dry, reverberant, noisy, distant mic |
| Enrollment | None, one-sample, multi-sample |
| Session mismatch | Same session, different session/microphone |

Không cần tạo mọi tổ hợp Cartesian ngay. Cần các strata đủ để bóc tách failure modes.

### 12.2. Hai nhóm benchmark cần tách riêng

**Group A — Nhiều người nhưng ít concurrent speakers:** 16 participants, max concurrent count khoảng 3. Đây là bài test speaker discovery và identity persistence.

**Group B — Nhiều concurrent speakers:** 10–16 participants, có đoạn 8–12 người nói đồng thời. Đây là bài test capacity và overload handling.

Không gộp hai nhóm vào một DER duy nhất rồi diễn giải chung.

### 12.3. Synthetic benchmark

Synthetic TTS hữu ích vì có thể tạo ground truth chính xác, nhưng không nên là benchmark duy nhất.

Bổ sung:

- room impulse response;
- background noise từ quạt, điều hòa, bàn phím, distant speech;
- reverberation và microphone distance;
- channel gain khác nhau giữa speakers;
- overlap có chủ đích theo turn-taking patterns;
- short interruptions, backchannels, laughter, fragments;
- multiple acoustic sessions cho cùng identities.

Đặc biệt với cross-session identity, không chỉ thêm noise vào cùng một TTS utterance. Cần recording sessions độc lập cho cùng speaker và điều kiện mic/channel khác nhau.

### 12.4. Real benchmark

13 recordings hiện tại chưa đủ để kết luận generalization cho 16 speakers.

Đề xuất:

- thu meetings có 8–16 participants;
- cùng participants xuất hiện ở nhiều recordings nếu đánh giá cross-session;
- có speakers chỉ xuất hiện trong test, không xuất hiện development;
- có enrollment và no-enrollment conditions;
- annotation speaker-level timestamps và overlap đủ chính xác cho collar 250 ms;
- đo annotator agreement, đặc biệt overlap và short utterances.

Chia train/dev/test theo speaker identities, không chỉ theo meeting files. Nếu cùng voice xuất hiện ở train và test, speaker matching có thể lạc quan giả tạo.

### 12.5. Metrics

| Metric | Mục đích |
|---|---|
| DER | Metric chính, collar 0.25 s, overlap included |
| Miss / FA / Confusion | Phân rã DER |
| JER | Bổ sung góc nhìn speaker-level |
| SCA | Speaker Count Accuracy theo frame |
| Speaker Count MAE | Sai số tuyệt đối trung bình về concurrent count |
| ID Switch Rate | Identity switches trên 100 reference turns |
| Split Rate | Hypothesis identities trung bình trên mỗi reference identity |
| Merge Rate | Reference identities bị gộp vào mỗi hypothesis identity |
| Pairwise / B³ Precision, Recall, F1 | Đo over-splitting và over-merging |
| Boundary MAE | Sai số onset/offset |
| Boundary F1 | F1 tại tolerance 100 ms và 250 ms |
| Overlap Precision / Recall | Đánh giá overlap detection |
| Overlap DER | DER riêng tại overlapped regions |
| RTF | Processing time / audio duration |
| GPU Peak Memory | Khả năng chạy trên RTX 3060 12 GB |
| P50/P95 Latency | Live output delay và stable identity delay |
| Window Overload Rate | Tỷ lệ windows vượt capacity |
| Overload Detection Recall | Tỷ lệ overload thật được phát hiện |
| Revision Rate | Tỷ lệ segments đổi identity sau khi hiển thị |
| Bridge Coverage | Tỷ lệ tracks có bridge evidence đủ dùng |

Định nghĩa:

\[
SCA=\frac{\text{Frames with exact estimated speaker count}}{\text{Total evaluated frames}}
\]

\[
MAE=\frac{1}{N}\sum_{i=1}^{N}|\hat{C}_i-C_i|
\]

Trong đó `C_i` là số speakers thực sự đang nói tại frame `i`.

Với ID Switch Rate, đếm số lần một reference speaker bị đổi sang hypothesis identity khác trong cùng reference turn hoặc giữa các turns liên tục mà không có evidence hợp lý cho identity change.

**DER phải được tính với global speaker mapping trên toàn recording, không remap riêng từng window.** Remap từng window sẽ che mất chính lỗi identity persistence cần đo.

### 12.6. Hai loại overload metrics

Concurrent overload:

\[
O_c=\frac{\#\{W:\max_{t\in W}C(t)>8\}}{\#windows}
\]

Unique speaker overload:

\[
O_u=\frac{\#\{W:U(W)>8\}}{\#windows}
\]

`C(t)` là concurrent count; `U(W)` là distinct speakers xuất hiện trong window. Hai metric trả lời hai câu hỏi khác nhau.

### 12.7. Baselines

| Baseline | Vai trò |
|---|---|
| Nemotron raw | Streaming capacity baseline |
| Nemotron + ResNet34 live linker | Live baseline tốt nhất hiện tại |
| Fixed 20 s + current centroid merge | Prototype baseline |
| Rolling windows + overlap bridge | Đo lợi ích temporal overlap |
| pyannote VAD + ResNet34 + AHC | Simple cascade baseline |
| MSDD full audio | Offline quality reference |
| MSDD-on-ambiguous-windows | Selective refinement |
| Online cascade mới | Live architecture candidate |

Giữ cùng audio, reference, collar, overlap setting và speaker mapping protocol.

---

## 13. Ablation experiments

### 13.1. Windowing ablation

Dùng W0–W6 tại Mục 7.5. Không thay embedding/clustering đồng thời khi đánh giá tác động của windowing.

### 13.2. Embedding và cluster ablation

| Experiment | Embedding | Clustering |
|---|---|---|
| E0 | Một embedding/track | Duration-weighted centroid |
| E1 | Nhiều utterance embeddings | Duration-weighted centroid |
| E2 | Nhiều embeddings | Multi-prototype |
| E3 | Quality-filtered embeddings | Multi-prototype |
| E4 | Quality-filtered + enrollment | Multi-prototype |
| E5 | Quality-filtered + overlap bridge | Constrained agglomerative |

Giữ windowing cố định trong nhóm này. Thử embedding durations 2, 4, 6, 8, 10 giây; thử overlap exclusion thresholds 10%, 20%, 30% như các biến số cần calibration, không phải chuẩn cố định.

### 13.3. Identity-linking ablation

1. Cosine threshold đơn giản.
2. Cosine + duration-weighted centroid.
3. Cosine + multi-prototype.
4. Multi-prototype + temporal evidence.
5. Multi-prototype + overlap bridge.
6. Calibrated pairwise scorer + hard constraints.
7. Constrained global reconciliation.

Đo riêng tác động của cannot-link, enrollment, unknown/provisional state, greedy vs batch constrained assignment và cluster consistency check.

### 13.4. Refinement ablation

| Experiment | Processing |
|---|---|
| R0 | Không refinement |
| R1 | MSDD toàn recording |
| R2 | MSDD top 10% ambiguous duration |
| R3 | MSDD top 20% ambiguous duration |
| R4 | TS-VAD top 2 candidates |
| R5 | TS-VAD top 4 candidates |
| R6 | Hybrid scorer + MSDD selective refinement |

Đo tỷ lệ selected regions thực sự cần sửa và phần trăm cải thiện DER thu được trên mỗi giây GPU compute.

---

## 14. Ranking các lựa chọn kiến trúc

| Rank | Option | Use case | Đánh giá |
|---:|---|---|---|
| 1 | Online cascaded pipeline | Live, ≤8 concurrent speakers | Kiến trúc chính nên phát triển |
| 2 | Rolling-window orchestrator | Near-live, nhiều total speakers | Hữu ích cho context và identity linking |
| 3 | MSDD-on-ambiguous-windows | Near-live/final refinement | Tận dụng accuracy, giảm lượng audio xử lý |
| 4 | Targeted TS-VAD | Overlap với candidate identities | Đáng benchmark, nhất là có enrollment |
| 5 | Fixed-window orchestrator | Baseline/diagnostic | Không nên là production architecture cuối cùng |

Với 16 participants nhưng tối đa 4–6 concurrent speakers: online cascade + rolling orchestrator phù hợp.

Với 9–12 concurrent speakers thực sự: cả hai vẫn không biến Nemotron 8-slot thành 12-slot. Cần model có capacity phù hợp hoặc target-conditioned multi-speaker approach.

---

## 15. GPU scheduling trên RTX 3060 12 GB

Workloads:

| Workload | Đặc điểm | Priority |
|---|---|---|
| Nemotron streaming diarization | Continuous | Critical |
| Nemotron 3.5 ASR streaming | Continuous/draft | High |
| faster-whisper large-v3 | GPU-intensive/batch | High |
| ResNet34 embedding | Small, batchable | Medium |
| Nemotron offline windows | Burst | Low/Medium |
| MSDD | Slow, long-running | Background |

### 15.1. GPU admission controller

Priority đề xuất:

```text
1. Live diarization
2. Live ASR
3. Final ASR / user-triggered critical work
4. Speaker embeddings
5. Rolling windows
6. MSDD refinement
```

Live inference không được block bởi MSDD. Tuy nhiên scheduler không tự giải quyết CUDA memory fragmentation, model loading overhead hoặc OOM. Phải benchmark coexistence thực tế.

### 15.2. Rolling throughput

Window duration 20 s, hop 16 s. Một window mới đến mỗi 16 s.

Để xử lý tuần tự mà không backlog:

\[
T_{inference}\leq16s
\]

Do đó:

\[
RTF_{window}\leq\frac{16}{20}=0.8
\]

Đây là throughput condition cho một worker tuần tự, không phải latency của từng segment. Nếu inference RTF = 1.0, worker không kịp lịch; nếu RTF = 1.5, backlog tăng.

MSDD RTF 1.6–1.8 không phù hợp làm rolling worker thường xuyên; chỉ dùng selected crops trong background.

### 15.3. GPU metrics

Mỗi experiment ghi:

```text
gpu_name
gpu_memory_before
gpu_memory_peak
gpu_utilization
gpu_temperature
model_load_time
inference_time
audio_duration
RTF
queue_wait_time
P50_latency
P95_latency
OOM_count
```

Đo ba trạng thái:

1. Nemotron đơn độc.
2. Nemotron + live ASR.
3. Nemotron + live ASR + embedding workload.

Chỉ khi cấu hình thứ ba ổn định mới nên lên kế hoạch rolling inference đồng thời live path.

---

## 16. Module boundaries và interface

Không tạo một class `WindowedOrchestrator` chứa toàn bộ logic. Tách theo trách nhiệm:

```text
diarization/
|
+-- audio/
|   +-- ring_buffer.py
|   +-- window_scheduler.py
|   +-- vad.py
|   +-- overlap_detector.py
|
+-- engines/
|   +-- nemotron_streaming.py
|   +-- nemotron_offline.py
|   +-- resnet34_embedder.py
|   +-- msdd_refiner.py
|   +-- ts_vad_refiner.py
|
+-- identity/
|   +-- evidence.py
|   +-- prototype_manager.py
|   +-- bridge_matcher.py
|   +-- identity_scorer.py
|   +-- constraint_graph.py
|   +-- global_identity_manager.py
|   +-- cluster_reconciler.py
|
+-- orchestration/
|   +-- live_orchestrator.py
|   +-- rolling_orchestrator.py
|   +-- ambiguity_resolver.py
|   +-- finalizer.py
|
+-- evaluation/
    +-- der.py
    +-- identity_metrics.py
    +-- latency_metrics.py
    +-- benchmark_runner.py
    +-- error_analysis.py
```

Mọi inference engine phải trả về normalized representation, với global timestamps ngay từ normalization layer.

```python
from dataclasses import dataclass

@dataclass
class DiarizationResult:
    window_id: str
    start: float
    end: float
    segments: list
    model_name: str
    model_version: str
    processing_time: float
    rtf: float
    warnings: list[str]
```

Interface Global Identity Manager:

```python
identity_manager.process(
    window=window,
    local_tracks=local_tracks,
    enrollment_profiles=enrollment_profiles,
)
```

Output:

```python
IdentityUpdate(
    assignments=...,
    created_speakers=...,
    merged_speakers=...,
    unresolved_tracks=...,
    revision_events=...,
)
```

Nhờ vậy có thể thay Nemotron/pyannote/MSDD mà không phải viết lại identity manager.

---

## 17. Three-phase implementation plan

### Phase 1 — Prototype và benchmark chẩn đoán

**Ưu tiên cao nhất.** Không xây thêm pipeline lớn trước khi giải thích được 22 identities của Stress10.

Tasks:

1. Kiểm tra chính xác semantics của 8 slots bằng controlled tests: 8/9 sequential, 8/9 concurrent, 12 total với max concurrent 3, slot reuse.
2. Audit toàn bộ 22 global identities: windows nguồn, duration, embedding quality, reference speaker, merge/split mistakes.
3. Tạo 16-speaker benchmark với hai nhóm: nhiều total speakers/ít concurrent và nhiều concurrent thực sự.
4. Chạy lại baselines theo cùng annotation/DER protocol.
5. Tạo pairwise embedding evaluation: same/different speaker, short/long, clean/noisy/overlap, same/cross session.

**Deliverable:** error attribution cho segmentation, embedding quality, matching, over-merge và over-split.

### Phase 2 — Hybrid orchestrator prototype

**A. Live cascade**

```text
PCM
 |
 +--> VAD
 |
 +--> Local overlap detector
 |
 +--> Persistent Nemotron streaming
 |
 +--> Turn buffer
 |
 +--> Quality-filtered ResNet34 embeddings
 |
 +--> Online Global Identity Manager
 |
 +--> Provisional / Confirmed speaker labels
```

Starting parameters:

- persistent Nemotron stream;
- embedding từ utterance 2–8 s;
- exclude high-overlap embeddings;
- confidence-based assignment;
- không ép global identity khi thiếu evidence;
- primary live path phải đạt RTF <1.

**B. Near-live rolling orchestrator**

```text
Audio ring buffer
       |
       v
20 s window, 16 s hop, 4 s overlap
       |
       v
Nemotron offline
       |
       v
Local tracks
       |
       v
Overlap bridge matching
       |
       v
Embedding quality filtering
       |
       v
Constrained global linking
       |
       v
Global identity updates
```

Bổ sung adaptive split khi đạt 7 local speaker IDs hoặc có dấu hiệu slot saturation; chỉ thực hiện sau khi xác minh semantics của cap.

**C. Ambiguity resolver**

- chỉ chọn regions confidence thấp/overload;
- mở rộng crop 5–10 s mỗi phía;
- xét top-2/top-3 candidate speakers;
- MSDD selective refinement làm baseline vì checkpoint đã có;
- benchmark TS-VAD riêng khi có candidate prototypes.

**Deliverable:** pipeline end-to-end chạy trên RTX 3060, có live labels, near-live revisions và final output.

### Phase 3 — Production và final reconciliation

Service responsibilities:

| Component | Responsibility |
|---|---|
| `AudioStreamService` | WebSocket PCM ingestion |
| `LiveDiarizationService` | Persistent Nemotron streaming |
| `SpeechActivityService` | VAD và overlap/count detection |
| `WindowOrchestrator` | Rolling windows và adaptive splitting |
| `EmbeddingService` | ResNet34 inference/evidence extraction |
| `GlobalIdentityManager` | Linking, constraints, clustering |
| `AmbiguityResolver` | MSDD/TS-VAD selected regions |
| `DiarizationFinalizer` | Full-meeting reconciliation |
| `SpeakerRevisionService` | Identity revision events cho UI |

Production acceptance gates đề xuất:

| Nhóm | Tiêu chí |
|---|---|
| Live responsiveness | P95 provisional-label latency ≤2 s nếu streaming inference đáp ứng |
| Near-live | Identity correction trong 10–30 s |
| 3/5 speakers | Không suy giảm đáng kể so với existing baseline |
| 10 speakers | Tốt hơn baseline Nemotron + linker 14.8% DER |
| 16 speakers | Cải thiện có ý nghĩa so với baseline mạnh nhất trong từng concurrency group |
| Identity linking | Split rate và merge rate đều giảm |
| Runtime | Primary live path RTF <1 |
| Stability | GPU headroom, không OOM khi ASR chạy cùng |
| UI | Không renumber speaker IDs, có revision history |

Có thể đặt mục tiêu thử nghiệm Stress10: giảm relative DER ít nhất 20% so với baseline 14.8%, hướng tới khoảng 11.8% hoặc thấp hơn. Đây chỉ là target, không phải kết quả bảo đảm.

---

## 18. Experiment đầu tiên: Stress10 Identity Linking V2

### 18.1. Mục tiêu

Giữ nguyên audio và diarization output nếu có thể; thay đổi từng thành phần để xác định cải thiện đến từ đâu.

Baseline hiện tại:

- DER 22.9%;
- 22 global identities;
- 10 reference speakers.

Ma trận 2×2:

| Experiment | Window | Identity linking |
|---|---|---|
| A0 | 20 s / 20 s | Centroid hiện tại |
| A1 | 20 s / 16 s | Centroid hiện tại |
| A2 | 20 s / 20 s | Multi-prototype + constraints |
| A3 | 20 s / 16 s | Multi-prototype + constraints |

So sánh:

- A1 − A0: tác động overlap windows.
- A2 − A0: tác động identity linking mới.
- A3 − A2: lợi ích bổ sung của overlap bridges.

Không thay đổi cùng lúc window length, embedding model, threshold và clustering rồi kết luận thành phần nào tạo cải thiện.

### 18.2. Lưu artifacts và cache

Trước khi chạy, freeze baseline và export:

- audio và manifest;
- window definitions;
- raw Nemotron outputs;
- normalized local tracks/segments;
- embeddings hiện có;
- cluster assignments;
- reference annotations;
- config và code version;
- evaluation outputs.

Khi thử threshold/clustering, không chạy lại Nemotron nếu không cần. Cache inference artifacts giúp tiết kiệm GPU và bảo đảm so sánh công bằng.

### 18.3. Starting config

```yaml
diarization:
  sample_rate: 16000
  channels: 1
  nemotron:
    mode: offline
    max_speaker_slots: 8

window:
  duration_seconds: 20
  hop_seconds: 16
  overlap_seconds: 4
  timestamp_resolution_ms: 10
  output_core_only: true

embedding:
  model: wespeaker_resnet34
  min_duration_seconds: 2
  preferred_duration_seconds: [4, 8]
  max_duration_seconds: 10
  max_prototypes_per_speaker: 5
  normalize_embeddings: true
  exclude_high_overlap: true

bridge:
  enabled: true
  shared_region_bins_ms: 100
  min_clean_speech_seconds: 1.5
  use_activity_iou: true
  use_embedding_similarity: true
  use_hungarian_assignment: true
  allow_unmatched: true

identity:
  strategy: constrained_multi_prototype
  assignment: incremental
  reconciliation: periodic
  use_enrollment: true
  use_temporal_evidence: true
  use_cluster_quality: true
  hard_constraints:
    must_link_from_verified_bridge: true
    cannot_link_from_concurrent_speech: true
  uncertain_assignment:
    enabled: true
    status: tentative
  prototype_update:
    high_quality_only: true
  preserve_revision_history: true

evaluation:
  collar_seconds: 0.25
  include_overlap: true
  global_speaker_mapping: true
```

Threshold của embedding scorer và cluster scorer phải nằm trong experiment config riêng, được calibration trên development set. Không hardcode cosine threshold 0.60–0.68 như fixed truth.

### 18.4. Go/no-go cho Stress10 V2

**GO — tiếp tục rolling orchestrator nếu:**

- DER giảm rõ rệt so với 22.9%;
- split rate giảm;
- merge rate không tăng đáng kể;
- không có một số speakers bị merge sai hàng loạt;
- Bridge Coverage và RTF/GPU memory chấp nhận được.

**NO-GO — không tiếp tục tối ưu windowing nếu:**

- Bridge Coverage thấp;
- multi-prototype có lợi nhưng DER không cải thiện đủ;
- over-splitting chủ yếu do ResNet34 quality/domain issue;
- offline window RTF không đáp ứng throughput;
- overlap làm duplicate/boundary errors tăng.

---

## 19. Task breakdown cho coding agent

| Task | Nội dung | Deliverable |
|---|---|---|
| T1 | Freeze/export Stress10 baseline | Baseline artifacts |
| T2 | Audit 22 identities | Split/merge analysis |
| T3 | Implement 20 s / 16 s window scheduler | Rolling windows |
| T4 | Implement core ownership/timestamp deduplication | Segment normalization |
| T5 | Implement utterance-level ResNet34 extraction | Embedding evidence |
| T6 | Implement multi-prototype storage | Prototype manager |
| T7 | Implement overlap bridge matcher | Bridge matching report |
| T8 | Implement constrained identity assignment | Global Identity Manager V2 |
| T9 | Implement reconciliation | Cluster consistency report |
| T10 | Run A0–A3 ablations | Comparative benchmark |
| T11 | Run MSDD selective refinement | Refinement report |

---

## 20. Những việc chưa nên triển khai ngay

Tạm hoãn:

- speaker-count model mới;
- adaptive window splitting phức tạp;
- TS-VAD;
- pairwise MSDD orchestration;
- multi-instance Nemotron;
- global clustering model phức tạp dùng GNN/Transformer.

Lý do không phải các hướng này không có giá trị. Chưa có bằng chứng chúng giải quyết bottleneck hiện tại. Nếu identity linker chưa tốt, thêm nhiều model sẽ làm hệ thống phức tạp, tốn GPU và khó attribution lỗi.

---

## 21. Các giả định cần challenge

### 21.1. 8-slot cap thực sự giới hạn điều gì?

Phải xác minh là unique identities trong inference context, concurrent speakers, hay streaming state. Đây là câu hỏi kiến trúc đầu tiên.

### 21.2. 20 giây có phải window length phù hợp?

Window dài làm tăng số unique identities nhưng có thể cung cấp nhiều speech để embed. Window ngắn giảm unique identities nhưng có thể tạo quá nhiều utterances ngắn. Đánh giá cả DER, embedding quality và throughput.

### 21.3. Enrollment một mẫu có đủ không?

Kết quả 4–5/13 cho thấy chưa đủ để xem enrollment là oracle. Nếu enrollment là thành phần quan trọng, cần multi-sample enrollment và cross-session test.

### 21.4. Live UI có cần identity chắc chắn ngay lập tức không?

Không nhất thiết. Có thể hiển thị local speaker label sớm, xác nhận global identity sau 10–30 giây. Đây là trade-off tốt hơn ép hệ thống gán nhầm identity dưới 2 giây.

### 21.5. 16 participants có đồng nghĩa với 16 concurrent speakers không?

Không. Product acceptance và benchmark phải phân loại rõ total participants và peak concurrent speakers.

---

## 22. Kết luận và quyết định kỹ thuật

Kiến trúc khuyến nghị:

- **Live:** persistent Nemotron + VAD/overlap detection + ResNet34 online embedding + provisional Global Identity Manager.
- **Near-live:** 20 s rolling windows, 16 s hop, 4 s overlap + overlap bridge matching + constrained multi-prototype clustering.
- **Ambiguous regions:** selective MSDD; thử targeted TS-VAD khi có candidate identities.
- **Final:** full-meeting reconciliation, revision history và final transcript.

### Việc nên làm đầu tiên

Nếu chỉ chọn một experiment:

**20 s window / 16 s hop / 4 s overlap + multi-prototype ResNet34 + overlap-based must-link + constrained clustering**, so sánh trực tiếp với prototype 20 s / 20 s hiện tại trên đúng Stress10.

Trình tự triển khai:

1. Audit 22 identities của Stress10.
2. Chạy A0–A3 để tách tác động của overlap và multi-prototype.
3. Nếu identity linking cải thiện, biến nó thành Global Identity Manager dùng chung cho live và near-live.
4. Sau đó mới đầu tư count estimator, adaptive split và TS-VAD để xử lý overload thực sự.

**Ranh giới kỹ thuật:** windowed orchestrator có thể giải quyết tình huống 16 participants lần lượt xuất hiện nếu mỗi inference context nằm trong giới hạn model có thể biểu diễn. Nó không thể xử lý đầy đủ 9–12 concurrent speakers chỉ bằng cách chia audio thành windows nhỏ hơn.

Mục tiêu đúng là cải thiện identity correctness trước, rồi mới mở rộng speaker capacity.


## Quyết định và việc cần làm

- [ ] Audit 22 global identities của Stress10 (window nguồn, duration, embedding quality, merge/split)
- [ ] Chạy A0–A3: 20/20 vs 20/16 window, centroid vs multi-prototype + constraints
- [ ] Thử overlap bridge + multi-prototype + constrained clustering trên Stress10
- [ ] Tạo benchmark 16 speaker, tách total participants và peak concurrent speakers
- [ ] Chỉ sau đó mới làm count estimator / adaptive split / targeted MSDD-TS-VAD
- [ ] Cập nhật `windowed_diarize.py` hoặc tạo Global Identity Manager worker

## Ghi chú

- Prototype mới chạy offline; chưa đo latency live.
- Số liệu synthetic TTS; cần xác nhận trên meeting thật.
