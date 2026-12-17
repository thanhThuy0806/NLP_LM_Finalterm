# Định dạng dữ liệu dùng chung (CIRAG-vi)

Tất cả file dữ liệu dùng định dạng JSONL (mỗi dòng một JSON object), mã hóa UTF-8. Văn bản tiếng Việt bắt buộc chuẩn hóa Unicode **NFC**.

## 1. Input Dataset (`data/processed/{en,vi}/<dataset>_{eval,train}.jsonl`)
Mỗi dòng là một câu hỏi:

```json
{
  "id": "2wiki_0001",
  "question": "...",
  "answers": ["..."],
  "lang": "en",
  "supporting": [
    {"doc_id": "d12", "sent_ids": [0, 2]}
  ]
}
