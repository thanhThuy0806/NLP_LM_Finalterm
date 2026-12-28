"""EM, F1, Recall@k hỗ trợ song ngữ EN/VI (chuẩn hóa Unicode NFC)."""

import re
import string
import unicodedata
from collections import Counter

_EN_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation + "“”‘’–—…«»")


def normalize_answer(s: str, lang: str = "en") -> str:
    """Lowercase, chuẩn hóa NFC, bỏ dấu câu và mạo từ (EN)."""
    if s is None:
        return ""
    text = unicodedata.normalize("NFC", str(s)).lower()
    text = text.translate(_PUNCT_TABLE)
    if lang == "en":
        text = _EN_ARTICLES.sub(" ", text)
    text = " ".join(text.split())
    return text


def exact_match(pred: str, golds: list[str], lang: str = "en") -> float:
    norm_pred = normalize_answer(pred, lang=lang)
    return float(any(norm_pred == normalize_answer(g, lang=lang) for g in golds))


def _single_f1(pred: str, gold: str, lang: str = "en") -> float:
    pred_tokens = normalize_answer(pred, lang=lang).split()
    gold_tokens = normalize_answer(gold, lang=lang).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def f1_score(pred: str, golds: list[str], lang: str = "en") -> float:
    if not golds:
        return 0.0
    return max(_single_f1(pred, g, lang=lang) for g in golds)


def recall_at_k(retrieved_ids: list[str] | None, gold_ids: list[str], k: int) -> float | None:
    """Tính Recall@k trên danh sách doc_id (giữ thứ tự, loại trùng)."""
    if not gold_ids or retrieved_ids is None:
        return None
    seen = set()
    top_k = []
    for doc_id in retrieved_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            top_k.append(doc_id)
        if len(top_k) >= k:
            break
    gold_set = set(gold_ids)
    hits = len(gold_set & set(top_k))
    return hits / len(gold_set)