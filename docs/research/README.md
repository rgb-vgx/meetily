# Research Q&A

Nơi lưu các câu hỏi gửi cho AI bên ngoài (ChatGPT/Claude/…), câu trả lời nhận
được, và quyết định kỹ thuật rút ra. Dùng cho các chủ đề kiến trúc, model,
benchmark và hướng phát triển của service-only.

## Quy ước

- Mỗi buổi một cặp file:
  - `YYYY-MM-DD-<topic>.prompt.md` — bối cảnh + prompt đã gửi
  - `YYYY-MM-DD-<topic>.answer.md` — câu trả lời + quyết định
- Template: [TEMPLATE.prompt.md](TEMPLATE.prompt.md), [TEMPLATE.answer.md](TEMPLATE.answer.md)
- Ghi rõ:
  - câu hỏi/prompt đã gửi
  - câu trả lời đã nhận
  - quyết định/việc cần làm
  - số liệu benchmark liên quan
- Không đưa dữ liệu thật của cuộc họp, transcript, tên người, token, `.env`
  hay đường dẫn private vào file trong repo.

## Đã có

| Ngày | Chủ đề | Trạng thái |
| --- | --- | --- |
| 2026-12-01 | Windowed diarization cho >8 speaker | [Prompt](2026-12-01-windowed-diarization.prompt.md) · [Answer](2026-12-01-windowed-diarization.answer.md) — đã có đầy đủ |
| 2026-12-01 | Đánh giá research pipeline-improvement | [Review](2026-12-01-pipeline-research-review.md) |

## Liên kết code

- [windowed_diarize.py](../../tools/diar-web/windowed_diarize.py)
- [msdd_diarize.py](../../tools/diar-web/msdd_diarize.py)
- [global_recluster.py](../../tools/diar-web/global_recluster.py)
