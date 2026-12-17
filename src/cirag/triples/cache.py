"""Cache triple theo doc_id; ghi nối JSONL, resume được khi session ngắt (B5, B6)."""

import json
import os
from cirag.triples.extract import extract_triples
from cirag.utils.io import append_jsonl


def load_cache(path: str):
    """Đọc file outputs/triples_cache/<dataset>.jsonl -> dict[doc_id -> list[{"triple", "sent_id"}]]."""
    cache = {}
    if not path or not os.path.exists(path):
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                doc_id = row["doc_id"]
                cache[doc_id] = row.get("triples", [])
            except Exception:
                continue
    return cache


def save_cache_entry(path: str, doc_id: str, triples):
    """Ghi nối 1 dòng đúng schema docs/schema.md."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    clean_triples = [
        {"triple": item["triple"], "sent_id": item.get("sent_id", -1)}
        for item in triples
    ]
    append_jsonl(path, {"doc_id": doc_id, "triples": clean_triples})


def get_or_extract(cache, backend, doc, cache_path=None, lang="en"):
    """Lấy triple từ cache; nếu chưa có thì trích mới và ghi nối ngay vào file."""
    doc_id = doc["doc_id"]
    if doc_id in cache:
        return cache[doc_id]
    items = extract_triples(backend, doc, lang=lang)
    clean = [
        {"triple": it["triple"], "sent_id": it.get("sent_id", -1)}
        for it in items
    ]
    cache[doc_id] = clean
    if cache_path:
        save_cache_entry(cache_path, doc_id, clean)
    return clean
