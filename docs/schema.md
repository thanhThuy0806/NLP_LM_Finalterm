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
```

- `id` (`str`): định danh duy nhất toàn project (VD: `2wiki_eval_0001`, `vihermes_eval_0001`, `vidar_eval_0001`).
- `answers` (`list[str]`): danh sách đáp án chuẩn.
- `lang` (`str`): `"en"` hoặc `"vi"`.
- `supporting` (`list[dict]`): bằng chứng gốc ở mức `doc_id` và chỉ số câu `sent_ids` khớp với `corpus.jsonl` để tính `Recall@3`, `Recall@5`.

## 2. Corpus (`data/processed/{en,vi}/<dataset>_corpus.jsonl`)
Mỗi dòng là một văn bản/đơn vị pháp lý:

```json
{
  "doc_id": "d12",
  "title": "...",
  "sentences": ["câu 0", "câu 1"],
  "text": "..."
}
```

- `doc_id` (`str`): khớp chính xác với `supporting[].doc_id` và `triples_cache`.
- `sentences` (`list[str]`): danh sách câu đã tách sẵn (0-indexed) để ánh xạ provenance `triple -> sent_id -> doc_id`.
- `text` (`str`): toàn văn đoạn/đơn vị pháp lý.

## 3. Triple Cache (`outputs/triples_cache/<dataset>.jsonl`)
Mỗi dòng lưu toàn bộ triple trích offline cho một `doc_id` (B phụ trách chạy):

```json
{
  "doc_id": "d12",
  "triples": [
    {"triple": ["s", "r", "o"], "sent_id": 0}
  ]
}
```

- `triple` (`list[str]`): bộ ba `[subject, relation, object]`.
- `sent_id` (`int`): chỉ số câu tương ứng trong `corpus.sentences`.

## 4. Prediction Output (`outputs/predictions/<system>__<dataset>.jsonl`)
Mọi hệ thống (Baselines, CIRAG-lite, CIRAG+Student, Ablation) xuất cùng định dạng để A chấm bằng một script duy nhất:

```json
{
  "id": "2wiki_0001",
  "system": "cirag_student",
  "pred": "...",
  "retrieved_doc_ids": ["d12", "d7"],
  "core_triples": [["michael curtiz", "born on", "december 24 1886"]],
  "granularity": "triple",
  "steps": [
    {"t": 1, "query": "...", "thought": "...", "core_triples": [], "next_query": "..."}
  ],
  "n_llm_calls": 5,
  "latency_s": 12.3
}
```

- `granularity` thuộc `{"triple", "sentence", "document", "default"}`.
- Với các baseline không có trường nào (như `core_triples`, `granularity`, `steps`), để giá trị `null`.
- Khi chạy dài trên Kaggle/Colab, bắt buộc ghi nối từng dòng (`append_jsonl`) để có thể resume nếu bị ngắt session.
