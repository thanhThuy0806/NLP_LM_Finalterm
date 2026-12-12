"""Đọc/ghi jsonl và cấu hình."""

import json, yaml

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def append_jsonl(path, row):
    """Ghi nối từng dòng để không mất dữ liệu khi session bị ngắt."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def load_config(path="configs/default.yaml"):
    return yaml.safe_load(open(path, encoding="utf-8"))

