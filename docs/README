# A4 — Schema dữ liệu dùng chung (CIRAG-vi)

## Quy ước chung
- **Định dạng & mã hóa:** Tất cả file dữ liệu dùng **JSONL** (mỗi dòng là một JSON object), mã hóa **UTF-8**. Văn bản tiếng Việt bắt buộc chuẩn hóa **Unicode NFC**.
- **Tính tái lập:** Các bước lấy mẫu/chia tập cố định `seed=42`, lưu danh sách ID gốc trong `data/splits/`.
- **Tag điều khiển parser:** Giữ nguyên `<no question>` (kết thúc vòng lặp Integration) và `Unanswerable` (không đủ căn cứ trả lời).
- **Ghi nối khi chạy dài:** Khi chạy trên Colab/Kaggle, ưu tiên ghi nối từng dòng (`append_jsonl`) để có thể resume nếu bị ngắt phiên.

## 1. Input Dataset (`data/processed/{en,vi}/<dataset>_{eval,train}.jsonl`)
Mỗi dòng là một câu hỏi:
- `id` (`str`): định danh duy nhất toàn project (VD: `2wiki_eval_0001`, `vihermes_eval_0001`, `vidar_eval_0001`).
- `question` (`str`): câu hỏi đầu vào (chuẩn NFC).
- `answers` (`list[str]`): danh sách đáp án chuẩn.
- `lang` (`str`): `"en"` hoặc `"vi"`.
- `supporting` (`list[dict]`): danh sách `{"doc_id": "...", "sent_ids": [...]}` khớp với corpus để tính Recall@3, Recall@5.

## 2. Corpus (`data/processed/{en,vi}/<dataset>_corpus.jsonl`)
Mỗi dòng là một văn bản hoặc đơn vị pháp lý:
- `doc_id` (`str`): khớp chính xác với `supporting[].doc_id` và `triples_cache`.
- `title` (`str`): tiêu đề văn bản/đơn vị.
- `sentences` (`list[str]`): danh sách câu tách sẵn (0-indexed) để ánh xạ `triple -> sent_id -> doc_id`.
- `text` (`str`): toàn văn đoạn hoặc đơn vị pháp lý.

## 3. Triple Cache (`outputs/triples_cache/<dataset>.jsonl`)
Mỗi dòng lưu bộ ba trích xuất offline cho một `doc_id`:
- `doc_id` (`str`): mã tài liệu khớp với corpus.
- `triples` (`list[dict]`): danh sách `{"triple": ["s", "r", "o"], "sent_id": 0}`.

## 4. Prediction Output (`outputs/predictions/<system>__<dataset>.jsonl`)
Mọi hệ thống (`Baselines`, `CIRAG-lite`, `CIRAG+Student`, `Ablation`) xuất cùng định dạng:
- `id` (`str`): khớp `id` của câu hỏi đầu vào.
- `system` (`str`): tên hệ thống (VD: `cirag_student`).
- `pred` (`str`): câu trả lời dự đoán cuối cùng.
- `retrieved_doc_ids` (`list[str]`): danh sách `doc_id` đã truy xuất/lọc.
- `core_triples` (`list[list[str]] | null`): danh sách bộ ba cốt lõi `[s, r, o]` (`null` nếu baseline không có).
- `granularity` (`str | null`): thuộc `{"triple", "sentence", "document", "default"}` (`null` nếu baseline không có).
- `steps` (`list[dict] | null`): lịch sử từng bước `{"t", "query", "thought", "core_triples", "next_query"}` (`null` nếu baseline không có).
- `n_llm_calls` (`int`): tổng số lần gọi LLM cho mẫu này.
- `latency_s` (`float`): thời gian xử lý tính bằng giây.
