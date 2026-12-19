"""Baseline 1: NativeRAG truy hồi một lần (top-K) rồi sinh câu trả lời (B7)."""

import re
import time
import unicodedata


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _parse_answer(raw: str) -> str:
    text = _nfc(raw)
    m = re.search(r"(?:Answer|Đáp án|Trả lời)\s*:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip().splitlines()[0].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _format_context(docs, max_chars=7500) -> str:
    parts = []
    total = 0
    for idx, d in enumerate(docs, 1):
        title = _nfc(d.get("title", ""))
        text = _nfc(d.get("text", ""))
        block = f"[{idx}] {title}: {text}" if title else f"[{idx}] {text}"
        if total + len(block) > max_chars:
            remain = max_chars - total
            if remain > 120:
                parts.append(block[:remain] + "...")
            break
        parts.append(block)
        total += len(block) + 2
    return "\n\n".join(parts)


def _build_messages(question: str, docs, lang: str = "en"):
    q = _nfc(question)
    ctx = _format_context(docs)
    if lang == "vi":
        sys_msg = (
            "Bạn là trợ lý đọc hiểu chuyên sâu. Chỉ dựa vào các đoạn văn bản được cung cấp "
            "để trả lời câu hỏi. Bắt đầu lập luận ngắn sau 'Thought: ' và kết thúc bằng "
            "'Answer: <câu trả lời ngắn gọn, dứt khoát>'."
        )
        user_msg = f"Các đoạn văn bản:\n{ctx}\n\nCâu hỏi: {q}\n\nThought:"
    else:
        sys_msg = (
            "You are a reading comprehension assistant. Use the provided passages to answer "
            "the question. Reason briefly after 'Thought: ' and end with 'Answer: <short direct answer>'."
        )
        user_msg = f"Passages:\n{ctx}\n\nQuestion: {q}\n\nThought:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def run(question, retriever, backend, cfg):
    item = question if isinstance(question, dict) else {"id": "", "question": question, "lang": "en"}
    return run_batch([item], retriever, backend, cfg)[0]


def run_batch(items, retriever, backend, cfg, max_new_tokens=256):
    """Chạy theo lô (batch=4) trả về list[dict] đúng docs/schema.md."""
    if not items:
        return []
    k = cfg.get("retrieval", {}).get("K", 10)
    t0 = time.time()

    all_docs = [retriever.topk(it["question"], k=k) for it in items]
    batch_msgs = [
        _build_messages(it["question"], docs, lang=it.get("lang", "en"))
        for it, docs in zip(items, all_docs)
    ]
    if hasattr(backend, "chat_batch") and len(items) > 1:
        raw_outs = backend.chat_batch(batch_msgs, max_new_tokens=max_new_tokens)
    else:
        raw_outs = [backend.chat(m, max_new_tokens=max_new_tokens) for m in batch_msgs]
    per_item_s = round((time.time() - t0) / len(items), 3)

    results = []
    for it, docs, raw in zip(items, all_docs, raw_outs):
        results.append(
            {
                "id": it.get("id", ""),
                "system": "native_rag",
                "pred": _parse_answer(raw),
                "retrieved_doc_ids": [d["doc_id"] for d in docs],
                "core_triples": None,
                "granularity": None,
                "steps": None,
                "n_llm_calls": 1,
                "latency_s": per_item_s,
            }
        )
    return results
