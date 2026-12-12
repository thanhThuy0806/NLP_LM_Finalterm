"""EM, F1, Recall@k (A)."""

def normalize_answer(s):
    """Lowercase, bỏ dấu câu và mạo từ; Unicode NFC cho tiếng Việt."""
    raise NotImplementedError

def exact_match(pred, golds): raise NotImplementedError
def f1_score(pred, golds): raise NotImplementedError
def recall_at_k(retrieved_ids, gold_ids, k): raise NotImplementedError

