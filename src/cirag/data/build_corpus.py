"""Dựng subset và corpus theo cách IRCoT (A)."""

def build_subset(dataset_name, n, seed=42):
    """Lấy n câu dev, seed cố định, lưu danh sách id vào data/splits/."""
    raise NotImplementedError

def build_corpus(questions):
    """Gộp paragraph supporting + unsupporting của các câu đã chọn thành corpus retrieval."""
    raise NotImplementedError

