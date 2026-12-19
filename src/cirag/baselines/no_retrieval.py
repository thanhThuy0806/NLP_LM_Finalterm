"""Baseline 0: LLM trả lời trực tiếp không truy hồi (B7)."""

import re
import time
import unicodedata


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _parse_answer(raw: str) -> str:
    text = _nfc(raw)
    m = re.search(r"(?:Answer|Đáp án|Trả lời)\s*:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        return ans
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _build_messages(question: str, lang: str = "en"):
    q = _nfc(question)
    if lang == "vi":
        sys_msg = (
            "Bạn là trợ lý hỏi đáp chính xác. Trả lời ngắn gọn, trực tiếp vào câu hỏi, "
            "kết thúc bằng dòng 'Answer: <câu trả lời ngắn gọn>'."
        )
        user_msg = f"Câu hỏi: {q}\n\nHãy suy luận ngắn gọn sau 'Thought: ' và kết thúc bằng 'Answer: '."
    else:
        sys_msg = (
            "You are a concise question answering assistant. Think briefly after 'Thought: ' "
            "and end with 'Answer: <short direct answer>' with no extra explanation."
        )
        user_msg = f"Question: {q}\n\nThought:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def run(question, retriever, backend, cfg):
    """Chạy 1 câu; hỗ trợ question là dict (schema input) hoặc str."""
    item = question if isinstance(question, dict) else {"id": "", "question": question, "lang": "en"}
    return run_batch([item], retriever, backend, cfg)[0]


def run_batch(items, retriever, backend, cfg, max_new_tokens=192):
    """Chạy theo lô (batch=4) trả về list[dict] đúng docs/schema.md."""
    if not items:
        return []
    t0 = time.time()
    batch_msgs = [_build_messages(it["question"], lang=it.get("lang", "en")) for it in items]
    if hasattr(backend, "chat_batch") and len(items) > 1:
        raw_outs = backend.chat_batch(batch_msgs, max_new_tokens=max_new_tokens)
    else:
        raw_outs = [backend.chat(m, max_new_tokens=max_new_tokens) for m in batch_msgs]
    per_item_s = round((time.time() - t0) / len(items), 3)

    results = []
    for it, raw in zip(items, raw_outs):
        results.append(
            {
                "id": it.get("id", ""),
                "system": "no_retrieval",
                "pred": _parse_answer(raw),
                "retrieved_doc_ids": [],
                "core_triples": None,
                "granularity": None,
                "steps": None,
                "n_llm_calls": 1,
                "latency_s": per_item_s,
            }
        )
    return results
