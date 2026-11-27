#!/usr/bin/env python3
"""Generate a hard 10-speaker Vietnamese meeting for stress testing.

Voices: 10 distinct VieNeu presets. Scenario includes:
  * 10 speakers (above Nemotron's 8-slot cap)
  * 2- and 3-way overlaps / cross-talk
  * rapid short turns
  * 5-10 s silences (hallucination traps)
  * speaker re-entry after long gaps
  * a noisy section at 8 dB SNR

Outputs under /tmp/diar-bench/clips:
  stress10.wav, stress10.rttm, stress10.json (script + silence intervals)

Run:
  /tmp/vieneu-venv/bin/python tools/diar-web/demo/generate_stress10.py
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import soxr

from vieneu import Vieneu

SR = 16000
LEAD = 0.6
GAP = 0.25
OUT = Path("/tmp/diar-bench/clips")

VOICES = {
    "S01": "Mai Anh",
    "S02": "Thiện Minh",
    "S03": "Thùy Dung",
    "S04": "Quang Sơn",
    "S05": "Ngọc Trân",
    "S06": "Hải Đăng",
    "S07": "Ngọc Huyền",
    "S08": "Thái Sơn",
    "S09": "Minh Triết",
    "S10": "Mỹ Duyên",
}

# speaker, text, overlap_seconds, pause_before_seconds
LINES = [
    ("S01", "Chào mọi người, đây là buổi all-hands nhanh về demo meeting note. Hôm nay có mười người tham gia.", 0, 0),
    ("S02", "Phần ingest audio đã xong, em đang xử lý trường hợp mạng chập chờn và mất kết nối.", 0, 0),
    ("S03", "Bộ test tiếng Việt đã có ba mươi file, nhưng tên riêng và số liệu vẫn sai khá nhiều.", 0, 0),
    ("S04", "Giao diện timeline đã xong, em còn phần hiển thị tên người nói và trạng thái đang xử lý.", 0, 0),
    ("S05", "Hạ tầng chỉ có một GPU mười hai gigabyte, nếu chạy nhiều phiên phải xếp hàng.", 0, 0),
    ("S06", "Em đã chuẩn bị dashboard theo dõi độ trễ và số segment bị đánh dấu độ tin cậy thấp.", 0, 0),
    ("S01", "Vậy chốt ba việc: ổn định audio, sửa tên riêng và hoàn thiện giao diện trước thứ Sáu.", 0, 0),
    ("S02", "Em cần thêm thời gian cho phần retry, vì hiện tại nếu mất mạng thì mất luôn đoạn audio.", 2.0, 0),
    ("S03", "Đúng rồi, bên test cũng thấy có đoạn bị mất chữ khi mạng chậm, đặc biệt là lúc có nhiều người nói.", 2.5, 0),
    ("S06", "Em đề xuất lưu buffer theo phút và gửi lại theo chunk, như vậy sẽ không mất dữ liệu.", 1.5, 0),
    ("S07", "Về bảo mật, transcript và audio phải ở trong mạng nội bộ, không được gửi ra ngoài.", 0, 0),
    ("S08", "Bản mobile cần thêm nút dừng khẩn cấp và thông báo khi microphone bị ngắt.", 0, 0),
    ("S09", "Em sẽ kiểm tra lại GPU và đặt cảnh báo khi VRAM vượt tám mươi phần trăm.", 0, 0),
    ("S10", "Khách hàng muốn xem bản tóm tắt ngay sau khi họp, không cần chờ quá một phút.", 0, 0),
    ("S07", "Đồng ý.", 0, 0),
    ("S08", "Rõ.", 0, 0),
    ("S09", "Ok.", 0, 0),
    ("S10", "Chốt.", 0, 0),
    ("S01", "Quay lại phần audio, ai chịu trách nhiệm kiểm tra chất lượng trên Windows?", 0, 5.0),
    ("S04", "Em nhận phần Windows, nhưng cần thêm một tai nghe để test system audio.", 0, 8.0),
    ("S05", "Em có thể đặt thiết bị test trước thứ Năm.", 0, 0),
    ("S02", "Còn Linux thì em đã chạy được, riêng PulseAudio đôi lúc không thấy thiết bị.", 0, 0),
    ("S03", "Bên QA sẽ chạy lại bộ mười file nhiễu và so sánh với bản trước.", 0, 0),
    ("S01", "Nhớ ghi lại số speaker phát hiện được, đừng chỉ nhìn transcript.", 0, 0),
    ("S06", "Em sẽ thêm biểu đồ số speaker theo thời gian để dễ phát hiện speaker ảo.", 0, 0),
    ("S07", "Nếu speaker vượt quá tám thì sao? Nemotron chỉ có tám slot.", 0, 0),
    ("S09", "Đúng, cần thêm lớp linker để gộp hoặc tách identity khi slot bị tái sử dụng.", 0, 0),
    ("S02", "Em đề xuất thử trên cuộc họp mười người, có người nói chồng và quay lại sau vài phút.", 0, 0),
    ("S01", "Vậy lấy luôn buổi này làm test case. Mọi người nói tự nhiên, có thể chồng tiếng.", 0, 0),
    ("S03", "Em bắt đầu trước nhé, phần transcript cần giữ đúng tên dự án và số liệu.", 1.2, 0),
    ("S04", "Còn phần giao diện, em muốn hiển thị độ tin cậy thấp bằng màu vàng.", 1.8, 0),
    ("S05", "Nhưng đừng làm rối màn hình, chỉ nên cảnh báo khi thật sự cần.", 1.0, 0),
    ("S06", "Em sẽ thêm bộ lọc để ẩn các segment có độ tin cậy thấp.", 0, 0),
    ("S07", "Và cần log lại để debug, nhưng không được ghi nội dung cuộc họp.", 0, 0),
    ("S08", "Bản mobile sẽ hiển thị cảnh báo nếu microphone bị tắt giữa chừng.", 0, 0),
    ("S09", "Em kiểm tra lại chi phí GPU theo phút audio và đặt hạn mức.", 0, 0),
    ("S10", "Khách hàng hỏi có thể xuất biên bản ra PDF không?", 0, 0),
    ("S01", "Có, nhưng để sau demo. Trước mắt là transcript và action item.", 0, 0),
    ("S02", "Em sẽ bổ sung action item có người phụ trách và thời hạn.", 0, 0),
    ("S03", "Nhớ dùng đúng tên người, đừng để speaker một, speaker hai.", 0, 0),
    ("S04", "Nếu có voice enrollment thì có thể hiện tên thật.", 0, 0),
    ("S05", "Nhưng phải xin phép và lưu voiceprint an toàn.", 0, 0),
    ("S06", "Em sẽ để enrollment là tính năng tùy chọn.", 0, 0),
    ("S07", "Về compliance, cần ghi rõ thời gian lưu audio và transcript.", 0, 0),
    ("S08", "Em sẽ thêm màn hình cấu hình thời gian lưu.", 0, 4.0),
    ("S09", "Hạ tầng có thể dọn file cũ tự động sau ba mươi ngày.", 0, 0),
    ("S10", "Vậy chốt: demo thứ Sáu, có transcript, speaker, action item và cảnh báo độ tin cậy.", 0, 0),
    ("S01", "Cảm ơn mọi người. Hết nội dung.", 0, 0),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tts = Vieneu()
    model_rate = getattr(tts, "sample_rate", 48000) or 48000

    timeline: list[tuple[float, np.ndarray]] = []
    truth: list[tuple[str, float, float]] = []
    silences: list[tuple[float, float]] = []
    script: list[dict] = []

    cursor = LEAD
    for index, (speaker, text, overlap, pause_before) in enumerate(LINES):
        if pause_before:
            silences.append((cursor, cursor + pause_before))
            cursor += pause_before
        audio = np.asarray(tts.infer(text, voice=VOICES[speaker]), dtype=np.float32)
        if model_rate != SR:
            audio = soxr.resample(audio, model_rate, SR).astype(np.float32)
        duration = len(audio) / SR
        start = cursor if overlap <= 0 else max(0.0, cursor - overlap)
        end = start + duration
        timeline.append((start, audio))
        truth.append((speaker, start, end))
        script.append(
            {
                "index": index,
                "speaker": speaker,
                "voice": VOICES[speaker],
                "text": text,
                "start": round(start, 3),
                "end": round(end, 3),
                "overlap": overlap,
            }
        )
        cursor = max(cursor, end) + GAP

    total = cursor + 1.0
    mixed = np.zeros(int(total * SR), dtype=np.float32)
    for start, samples in timeline:
        offset = int(start * SR)
        mixed[offset : offset + len(samples)] += samples

    # Noisy section: last 45 seconds, 8 dB SNR (harder than the old 12 dB set).
    noise_start = max(0.0, total - 46.0)
    noise_end = max(0.0, total - 1.0)
    active = np.zeros_like(mixed, dtype=bool)
    for _, start, end in truth:
        if end > noise_start:
            active[int(max(start, noise_start) * SR) : int(min(end, noise_end) * SR)] = True
    speech_rms = float(np.sqrt(np.mean(mixed[active] ** 2))) if active.any() else 0.05
    noise = np.random.default_rng(11).normal(0, 1, len(mixed)).astype(np.float32)
    noise *= speech_rms / (10 ** (8 / 20)) / max(float(np.sqrt(np.mean(noise**2))), 1e-9)
    mask = np.zeros_like(mixed, dtype=bool)
    mask[int(noise_start * SR) : int(noise_end * SR)] = True
    mixed[mask] += noise[mask]

    peak = float(np.max(np.abs(mixed))) or 1.0
    if peak > 0.98:
        mixed *= 0.98 / peak

    with wave.open(str(OUT / "stress10.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((mixed * 32767).astype("<i2").tobytes())

    with open(OUT / "stress10.rttm", "w", encoding="utf-8") as handle:
        for speaker, start, end in truth:
            handle.write(
                f"SPEAKER stress10 1 {start:.3f} {end-start:.3f} <NA> <NA> {speaker} <NA> <NA>\n"
            )

    with open(OUT / "stress10.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "sample_rate": SR,
                "duration_s": round(total, 1),
                "speakers": sorted(VOICES),
                "silences": [[round(a, 3), round(b, 3)] for a, b in silences],
                "noise": [round(noise_start, 1), round(noise_end, 1), 8],
                "lines": script,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"stress10: {total:.1f}s, {len(truth)} turns, {len(VOICES)} speakers, "
        f"{len(silences)} silences, noise {noise_start:.0f}-{noise_end:.0f}s @ 8 dB"
    )


if __name__ == "__main__":
    main()
