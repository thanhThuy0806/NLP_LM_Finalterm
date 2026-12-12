"""Đọc file predictions jsonl và xuất bảng điểm (A)."""

def evaluate(pred_path, gold_path):
    """Trả về dict {EM, F1, R@3, R@5, n}. Schema pred: xem docs/schema.md."""
    raise NotImplementedError

