# Định dạng dữ liệu dùng chung

## Input: `data/processed/{en,vi}/<dataset>_eval.jsonl` (mỗi dòng một câu hỏi)
```json
{"id": "2wiki_0001", "question": "...", "answers": ["..."], "lang": "en",
 "supporting": [{"doc_id": "d12", "sent_ids": [0, 2]}]}
```
Corpus riêng: `data/processed/{en,vi}/<dataset>_corpus.jsonl`
```json
{"doc_id": "d12", "title": "...", "sentences": ["câu 0", "câu 1"], "text": "..."}
```

## Output: `outputs/predictions/<system>__<dataset>.jsonl`
```json
{"id": "2wiki_0001", "system": "cirag_student", "pred": "...",
 "retrieved_doc_ids": ["d12", "d7"],
 "core_triples": [["michael curtiz", "born on", "december 24 1886"]],
 "granularity": "triple",
 "steps": [{"t": 1, "query": "...", "thought": "...", "core_triples": [], "next_query": "..."}],
 "n_llm_calls": 5, "latency_s": 12.3}
```
`granularity` ∈ {triple, sentence, document, default}. Baseline không có trường nào thì để `null`.

## Triple cache: `outputs/triples_cache/<dataset>.jsonl`
```json
{"doc_id": "d12", "triples": [{"triple": ["s", "r", "o"], "sent_id": 0}]}
```
