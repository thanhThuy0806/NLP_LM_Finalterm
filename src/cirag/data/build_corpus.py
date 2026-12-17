"""Dựng subset và corpus theo cách IRCoT (A)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cirag.data.build_2wikimqa import (
    _build_split,
    _write_jsonl,
    build_2wikimqa,
)
import json
import random


def build_subset(dataset_name: str, n: int = 200, seed: int = 42, n_train: int = 250):
    """Lấy n câu dev (+ n_train câu train nếu có), seed cố định, lưu danh sách id vào data/splits/."""
    if dataset_name == "2wikimqa":
        return build_2wikimqa(
            raw_dev_path=Path("data/raw/2wikimqa/dev.json"),
            raw_train_path=Path("data/raw/2wikimqa/train.json"),
            out_dir=Path("data/processed/en"),
            splits_dir=Path("data/splits"),
            seed=seed,
            n_eval=n,
            n_train=n_train,
        )
    raise ValueError(f"Chưa hỗ trợ dataset: {dataset_name}")


def build_corpus(questions):
    """Gộp paragraph supporting + unsupporting của các câu đã chọn thành corpus retrieval.
    (Với 2wikimqa, corpus đã được build_2wikimqa() gom và khử trùng lặp cùng lúc trong 2wikimqa_corpus.jsonl)
    """
    return questions


if __name__ == "__main__":
    stats = build_subset("2wikimqa", n=200, seed=42, n_train=250)
    print("Done 2WikiMQA:", stats)
