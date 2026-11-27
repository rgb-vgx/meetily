#!/usr/bin/env python3
"""Generate a diverse Vietnamese diarization benchmark with ground truth.

Scenarios cover 2-5 speakers, fast short turns, background noise and overlaps.
Outputs WAV + RTTM under /tmp/diar-bench/clips.
"""

import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

OUT = Path("/tmp/diar-bench/clips")
EDGE_TTS = Path("/tmp/tts-venv/bin/edge-tts")
SR = 16000
GAP = 0.35
LEAD = 0.6

PM = ("PM", "vi-VN-HoaiMyNeural", "+0Hz")
DEV = ("Dev", "vi-VN-NamMinhNeural", "+0Hz")
QA = ("QA", "en-US-AvaMultilingualNeural", "+0Hz")
DESIGN = ("Design", "en-US-AndrewMultilingualNeural", "+0Hz")
OPS = ("Ops", "en-US-BrianMultilingualNeural", "+0Hz")

# (speaker tuple, text, overlap_prev_seconds)
SCENARIOS = {
    "vi_2spk_60": {
        "rate": "+0%",
        "lines": [
            (PM, "Chào anh, hôm nay mình chốt nhanh phần API meeting note nhé.", 0),
            (DEV, "Vâng. Em đã xong endpoint tạo meeting và nhận audio. Còn phần phân quyền tenant thì đang làm.", 0),
            (PM, "Bao giờ xong phần phân quyền?", 0),
            (DEV, "Dự kiến thứ Năm. Em cần anh xác nhận cách map user từ OIDC sang tenant.", 0),
            (PM, "Dùng claim organization_id, nếu thiếu thì trả lỗi.", 0),
            (DEV, "Rõ. Em sẽ thêm validation và test.", 0),
            (PM, "Còn rủi ro gì không?", 0),
            (DEV, "GPU hiện chỉ chạy một phiên, nếu demo nhiều người cần giới hạn.", 0),
            (PM, "Ok, chốt vậy. Cảm ơn anh.", 0),
        ],
        "noise_snr": None,
    },
    "vi_3spk_90": {
        "rate": "+0%",
        "lines": [
            (PM, "Chào mọi người, đây là buổi sync nhanh về meeting note. Hôm nay có ba việc: API, chất lượng transcript và giao diện.", 0),
            (DEV, "API tạo meeting và nhận audio đã xong. Em đang thêm xác thực tenant và xử lý khi client mất kết nối.", 0),
            (QA, "Em chạy thử hai mươi file họp tiếng Việt. Transcript khá tốt nhưng tên riêng hay sai, nhất là tên tiếng Anh.", 0),
            (PM, "Vậy ưu tiên thêm hotword cho tên dự án và tên người.", 0),
            (DEV, "Em sẽ cho phép cấu hình hotword theo tenant. Cần thêm một trường trong bảng settings.", 0),
            (QA, "Ngoài ra diarization đôi lúc gộp hai người nam. Em đề xuất thử thêm model khác trước khi chốt.", 0),
            (PM, "Ok, chốt thử nghiệm thêm hai model trên bộ test này.", 0),
            (DEV, "Về hạ tầng, một GPU chỉ nên chạy một phiên demo. Nếu cần nhiều phiên phải xếp hàng.", 0),
            (QA, "Em sẽ đo thời gian xử lý và ghi lại để so sánh.", 0),
            (PM, "Tốt. Hết nội dung, cảm ơn mọi người.", 0),
        ],
        "noise_snr": None,
    },
    "vi_4spk_noisy_90": {
        "rate": "+0%",
        "lines": [
            (PM, "Chào cả nhà, họp nhanh về bản demo meeting note trước thứ Sáu.", 0),
            (DEV, "Phần ingest audio đã ổn. Em còn thiếu xử lý khi mạng chập chờn.", 0),
            (QA, "Em test trên bốn file có nhiễu văn phòng. Từ chuyên môn bị sai khoảng mười phần trăm.", 0),
            (DESIGN, "Em đề xuất hiển thị độ tin cậy thấp bằng màu vàng để người dùng biết.", 0),
            (PM, "Đồng ý, nhưng không làm rối giao diện.", 0),
            (DEV, "Em sẽ thêm cảnh báo và cho phép sửa nhanh tên người nói.", 0),
            (QA, "Cần thêm nút tải transcript và biên bản để test luồng export.", 0),
            (DESIGN, "Em làm nút tải ở góc phải, kèm trạng thái đang xử lý.", 0),
            (PM, "Chốt: Dev xử lý mạng chập chờn, QA chuẩn bị bộ mười file nhiễu, Design làm export.", 0),
            (PM, "Hết nội dung, cảm ơn mọi người.", 0),
        ],
        "noise_snr": 12,
    },
    "vi_5spk_overlap_100": {
        "rate": "+0%",
        "lines": [
            (PM, "Chào mọi người, hôm nay chốt kế hoạch demo cho khách hàng.", 0),
            (DEV, "Backend đã chạy được, nhưng phần xác thực chưa xong.", 0),
            (QA, "Em đã có bộ test, nhưng cần thêm thời gian.", 1.5),
            (DESIGN, "Giao diện timeline đã xong, còn phần tên người nói.", 0),
            (OPS, "Hạ tầng chỉ có một GPU, cần đặt lịch demo.", 2.0),
            (PM, "Vậy chốt demo vào chiều thứ Sáu, giới hạn hai người thử.", 0),
            (DEV, "Em sẽ khóa API trong buổi demo để tránh quá tải.", 0),
            (QA, "Em sẽ chạy lại bộ test trước buổi demo.", 1.0),
            (OPS, "Em đặt cảnh báo GPU và chuẩn bị phương án dự phòng.", 0),
            (DESIGN, "Em sẽ làm màn hình chờ và thông báo khi đang xử lý.", 0),
            (PM, "Action item: Dev khóa API, QA test lại, Ops chuẩn bị GPU, Design làm màn hình chờ.", 0),
            (PM, "Cảm ơn mọi người, hết nội dung.", 0),
        ],
        "noise_snr": None,
    },
    "vi_4spk_fast_70": {
        "rate": "+15%",
        "lines": [
            (PM, "Chốt nhanh ba việc.", 0),
            (DEV, "API xong.", 0),
            (QA, "Test xong.", 0),
            (DESIGN, "UI xong.", 0),
            (PM, "Rủi ro?", 0),
            (DEV, "GPU một phiên.", 0),
            (QA, "Tên riêng sai.", 0),
            (PM, "Ai làm gì?", 0),
            (DEV, "Em thêm hotword.", 0),
            (QA, "Em đo lại.", 0),
            (DESIGN, "Em sửa màu.", 0),
            (PM, "Chốt. Tan họp.", 0),
        ],
        "noise_snr": None,
    },
}


def synth(text, voice, pitch, rate, dest):
    cmd = [str(EDGE_TTS), "--voice", voice, "--text", text, "--write-media", str(dest)]
    if pitch != "+0Hz":
        cmd += ["--pitch", pitch]
    if rate != "+0%":
        cmd += ["--rate", rate]
    subprocess.run(cmd, check=True, capture_output=True)


def pcm_from_mp3(path):
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, scenario in SCENARIOS.items():
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            timeline = []
            gt = []
            prev_end = LEAD
            for index, (speaker, text, overlap) in enumerate(scenario["lines"]):
                label, voice, pitch = speaker
                mp3 = tmp / f"{index}.mp3"
                synth(text, voice, pitch, scenario["rate"], mp3)
                samples = pcm_from_mp3(mp3)
                duration = len(samples) / SR
                start = prev_end + GAP if overlap == 0 else max(LEAD, prev_end - overlap)
                end = start + duration
                timeline.append((start, samples))
                gt.append((label, start, end))
                prev_end = end

        total = max(end for _, _, end in gt) + 1.0
        audio = np.zeros(int(total * SR), dtype=np.float32)
        for start, samples in timeline:
            offset = int(start * SR)
            audio[offset:offset + len(samples)] += samples

        snr = scenario.get("noise_snr")
        if snr:
            active = np.zeros_like(audio, dtype=bool)
            for _, start, end in gt:
                active[int(start * SR):int(end * SR)] = True
            speech_rms = float(np.sqrt(np.mean(audio[active] ** 2))) if active.any() else 0.05
            noise = np.random.default_rng(7).normal(0, 1, len(audio)).astype(np.float32)
            noise *= speech_rms / (10 ** (snr / 20)) / max(float(np.sqrt(np.mean(noise ** 2))), 1e-9)
            audio += noise

        peak = float(np.max(np.abs(audio))) or 1.0
        if peak > 0.98:
            audio *= 0.98 / peak
        pcm16 = (audio * 32767).astype("<i2")

        with wave.open(str(OUT / f"{name}.wav"), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SR)
            handle.writeframes(pcm16.tobytes())

        with open(OUT / f"{name}.rttm", "w", encoding="utf-8") as handle:
            for label, start, end in gt:
                handle.write(
                    f"SPEAKER {name} 1 {start:.3f} {end-start:.3f} <NA> <NA> {label} <NA> <NA>\n"
                )

        speakers = len({label for label, _, _ in gt})
        print(f"{name}: {total:.1f}s, {speakers} speakers, {len(gt)} turns, snr={snr}")


if __name__ == "__main__":
    main()
