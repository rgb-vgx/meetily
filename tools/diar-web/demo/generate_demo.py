#!/usr/bin/env python3
"""Generate a scripted Vietnamese demo meeting with edge-tts.

Outputs:
  static/demo/demo_meeting.wav  (16 kHz mono PCM16, ready for the web demo)
  static/demo/script.json       (speaker, text, start/end for reference)

Run with the edge-tts virtualenv, e.g.:
  /tmp/tts-venv/bin/python tools/diar-web/demo/generate_demo.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT.parent / "static" / "demo"
SAMPLE_RATE = 16000
GAP_SECONDS = 0.35
TOPIC_GAP_SECONDS = 0.75

EDGE_TTS = os.environ.get("EDGE_TTS_BIN") or shutil.which("edge-tts") or "/tmp/tts-venv/bin/edge-tts"

LINES = [
    ("PM", "vi-VN-HoaiMyNeural", "+0Hz",
     "Chào mọi người, hôm nay chúng ta họp về Service Meeting Note. Mục tiêu là chốt phạm vi bản demo trước thứ Sáu."),
    ("Dev", "vi-VN-NamMinhNeural", "+0Hz",
     "Phần thu âm đã chạy được mic và system audio trên Linux. Diarization realtime dùng Nemotron, độ trễ khoảng một giây."),
    ("QA", "en-US-AvaMultilingualNeural", "+0Hz",
     "Em đã test mười file họp tiếng Việt. Transcript khá tốt, nhưng lúc im lặng Whisper thỉnh thoảng sinh câu tiếng Anh."),
    ("Design", "en-US-AndrewMultilingualNeural", "+0Hz",
     "Về giao diện, em đề xuất timeline speaker ở trên và transcript ở dưới, có nút copy biên bản."),
    ("Ops", "en-US-BrianMultilingualNeural", "+0Hz",
     "Hạ tầng hiện có một GPU mười hai gigabyte. Nếu chạy Whisper lớn cùng diarization thì chỉ nên một phiên đồng thời."),
    ("PM", "vi-VN-HoaiMyNeural", "+0Hz",
     "Chốt là bản demo mặc định tiếng Việt, có cảnh báo khi độ tin cậy thấp."),
    ("Dev", "vi-VN-NamMinhNeural", "+0Hz",
     "Phần tóm tắt em gọi LiteLLM nội bộ; nếu chưa có thì dùng Ollama. Template lấy từ Meetily gồm tóm tắt, quyết định và action item."),
    ("QA", "en-US-AvaMultilingualNeural", "+0Hz",
     "Em cần thêm thời gian xử lý trên UI và log lỗi khi model không phản hồi."),
    ("Design", "en-US-AndrewMultilingualNeural", "+0Hz",
     "Em sẽ bổ sung trạng thái đang xử lý và nút tải biên bản."),
    ("Ops", "en-US-BrianMultilingualNeural", "+0Hz",
     "Em đề xuất đo chi phí theo phút audio và đặt cảnh báo khi GPU quá tải."),
    ("PM", "vi-VN-HoaiMyNeural", "+0Hz",
     "Action item: Dev hoàn thiện API trong tuần này; QA chuẩn bị hai mươi file test trước thứ Tư; Design làm UI timeline; Ops đo GPU."),
    ("Dev", "vi-VN-NamMinhNeural", "+0Hz",
     "Một rủi ro là nhận nhầm ngôn ngữ; em sẽ mặc định tiếng Việt và cho chọn lại."),
    ("PM", "vi-VN-HoaiMyNeural", "+0Hz",
     "Ghi nhận. Hôm nay hết nội dung, cảm ơn mọi người."),
]


def synthesize(text: str, voice: str, pitch: str, dest: Path) -> None:
    cmd = [EDGE_TTS, "--voice", voice, "--text", text, "--write-media", str(dest)]
    if pitch and pitch != "+0Hz":
        cmd += ["--pitch", pitch]
    subprocess.run(cmd, check=True, capture_output=True)


def mp3_to_pcm(mp3: Path) -> bytes:
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(mp3),
            "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return result.stdout


def main() -> int:
    if not Path(EDGE_TTS).exists() and not shutil.which(EDGE_TTS):
        print(f"edge-tts not found: {EDGE_TTS}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pcm = bytearray()
    pcm += b"\x00\x00" * int(SAMPLE_RATE * 0.5)  # lead-in

    script = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for index, (speaker, voice, pitch, text) in enumerate(LINES):
            mp3 = tmp_dir / f"line-{index}.mp3"
            synthesize(text, voice, pitch, mp3)
            line_pcm = mp3_to_pcm(mp3)
            start = len(pcm) / 2 / SAMPLE_RATE
            pcm += line_pcm
            end = len(pcm) / 2 / SAMPLE_RATE
            script.append(
                {
                    "index": index,
                    "speaker": speaker,
                    "voice": voice,
                    "pitch": pitch,
                    "text": text,
                    "start": round(start, 3),
                    "end": round(end, 3),
                }
            )
            gap = TOPIC_GAP_SECONDS if index in (2, 5, 8, 10) else GAP_SECONDS
            pcm += b"\x00\x00" * int(SAMPLE_RATE * gap)

    pcm += b"\x00\x00" * int(SAMPLE_RATE * 0.5)  # tail

    wav_path = OUT_DIR / "demo_meeting.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(bytes(pcm))

    (OUT_DIR / "script.json").write_text(
        json.dumps({"sample_rate": SAMPLE_RATE, "lines": script}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    duration = len(pcm) / 2 / SAMPLE_RATE
    print(f"wrote {wav_path} ({duration:.1f}s), {len(script)} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
