"""Baseline 2: iRAG tuyến tính greedy chọn duy nhất 1 triple mỗi bước (kiểu KiRAG/IRCoT) (B8)."""

import re
import time
import unicodedata


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _triple_key(t):
    return tuple(_nfc(str(x)).lower() for x in t)


def _fmt_triple(t) -> str:
    return f"({t[0]}, {t[1]}, {t[2]})"


def _build_step_messages(question: str, chain, candidates, lang: str = "en"):
    q = _nfc(question)
    chain_str = "; ".join(_fmt_triple(t) for t in chain) if chain else ("Chưa có" if lang == "vi" else "None")
    cand_lines = [f"[{i}] {_fmt_triple(c['triple'])}" for i, c in enumerate(candidates, 1)]
    cand_str = "\n".join(cand_lines) if cand_lines else ("Không có" if lang == "vi" else "None")

    if lang == "vi":
        sys_msg = (
            "Bạn là hệ thống suy luận đa bước tuyến tính. Ở mỗi bước, chỉ chọn DUY NHẤT 1 bộ ba (triple) "
            "hữu ích nhất từ danh sách ứng viên để nối vào chuỗi suy luận, rồi đặt câu hỏi bước tiếp theo "
            "hoặc xuất <no question> nếu chuỗi đã đủ trả lời câu hỏi gốc."
        )
        user_msg = (
            f"Câu hỏi gốc: {q}\n"
            f"Chuỗi triple đã chọn: {chain_str}\n"
            f"Danh sách triple ứng viên:\n{cand_str}\n\n"
            "Trả về đúng định dạng 3 dòng:\n"
            "Thought: <phân tích ngắn>\n"
            "Selected: <số thứ tự 1..N của ĐÚNG 1 triple tốt nhất, hoặc 0 nếu không có>\n"
            "Next Question: <câu hỏi tiếp theo, hoặc <no question> nếu đã đủ thông tin>"
        )
    else:
        sys_msg = (
            "You are a linear single-path multi-hop reasoning assistant. At each step, pick ONLY ONE "
            "most useful candidate triple to extend the reasoning chain, then propose the next query "
            "or output <no question> if the chain is already sufficient to answer the original question."
        )
        user_msg = (
            f"Original Question: {q}\n"
            f"Selected Triple Chain: {chain_str}\n"
            f"Candidate Triples:\n{cand_str}\n\n"
            "Respond strictly in 3 lines:\n"
            "Thought: <brief reasoning>\n"
            "Selected: <single integer index 1..N of the ONE best triple, or 0 if none>\n"
            "Next Question: <next hop query, or <no question> if sufficient>"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _parse_step_output(raw: str, n_cands: int):
    text = _nfc(raw)
    thought_m = re.search(r"Thought\s*:\s*(.+?)(?=\n\s*Selected\s*:|\Z)", text, flags=re.I | re.S)
    sel_m = re.search(r"Selected\s*:\s*\[?(\d+)\]?", text, flags=re.I)
    q_m = re.search(r"Next Question\s*:\s*(.+)", text, flags=re.I)

    thought = thought_m.group(1).strip() if thought_m else ""
    sel_idx = int(sel_m.group(1)) if sel_m else (1 if n_cands > 0 else 0)
    if sel_idx < 0 or sel_idx > n_cands:
        sel_idx = 1 if n_cands > 0 else 0

    next_q = q_m.group(1).strip().splitlines()[0].strip() if q_m else "<no question>"
    if "<no question>" in next_q.lower() or not next_q:
        next_q = None
    return thought, sel_idx, next_q


def _build_answer_messages(question: str, chain, fallback_docs, lang: str = "en"):
    q = _nfc(question)
    if chain:
        ctx = "\n".join(f"- {_fmt_triple(t)}" for t in chain)
        ctx_label = "Chuỗi bộ ba tri thức (Triples)" if lang == "vi" else "Reasoning Chain Triples"
    else:
        ctx = "\n\n".join(_nfc(d.get("text", ""))[:1200] for d in fallback_docs[:3])
        ctx_label = "Đoạn văn bản" if lang == "vi" else "Passages"

    if lang == "vi":
        sys_msg = (
            "Bạn là trợ lý hỏi đáp. Chỉ dựa vào thông tin được cung cấp để trả lời câu hỏi. "
            "Lập luận ngắn sau 'Thought: ' và kết thúc bằng 'Answer: <câu trả lời ngắn gọn, dứt khoát>'."
        )
        user_msg = f"{ctx_label}:\n{ctx}\n\nCâu hỏi: {q}\n\nThought:"
    else:
        sys_msg = (
            "You are a concise QA assistant. Use the provided triples to answer the question. "
            "Reason briefly after 'Thought: ' and end with 'Answer: <short direct answer>'."
        )
        user_msg = f"{ctx_label}:\n{ctx}\n\nQuestion: {q}\n\nThought:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _parse_answer(raw: str) -> str:
    text = _nfc(raw)
    m = re.search(r"(?:Answer|Đáp án|Trả lời)\s*:\s*(.+)", text, flags=re.I | re.S)
    if m:
        return m.group(1).strip().splitlines()[0].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def run(question, retriever, backend, cfg, triple_cache=None):
    item = question if isinstance(question, dict) else {"id": "", "question": question, "lang": "en"}
    return run_batch([item], retriever, backend, cfg, triple_cache=triple_cache)[0]


def run_batch(items, retriever, backend, cfg, triple_cache=None, max_new_tokens=192):
    """Chạy theo lô từng bước (step-batched) để nhanh gấp ~3x trên T4."""
    if not items:
        return []
    triple_cache = triple_cache or {}
    K = cfg.get("retrieval", {}).get("K", 10)
    # Giới hạn top-15 ứng viên mỗi bước cho baseline greedy (đỡ tốn context)
    N = min(cfg.get("ici", {}).get("N", 30), 15)
    L = cfg.get("ici", {}).get("L", 4)

    t0 = time.time()
    states = []
    for it in items:
        states.append(
            {
                "item": it,
                "lang": it.get("lang", "en"),
                "query": it["question"],
                "done": False,
                "chain": [],
                "seen": set(),
                "selected_doc_ids": [],
                "retrieved_doc_ids": [],
                "first_docs": [],
                "steps": [],
                "n_calls": 0,
            }
        )

    for step_t in range(1, L + 1):
        active = [st for st in states if not st["done"]]
        if not active:
            break

        step_cands = []
        batch_msgs = []
        for st in active:
            docs = retriever.topk(st["query"], k=K)
            if step_t == 1:
                st["first_docs"] = docs
            for d in docs:
                if d["doc_id"] not in st["retrieved_doc_ids"]:
                    st["retrieved_doc_ids"].append(d["doc_id"])

            raw_cands = []
            for d in docs:
                for entry in triple_cache.get(d["doc_id"], []):
                    t = entry["triple"]
                    if _triple_key(t) not in st["seen"]:
                        raw_cands.append(
                            {"triple": t, "doc_id": d["doc_id"], "sent_id": entry.get("sent_id", -1)}
                        )
            ranked = retriever.rank_triples(st["query"], raw_cands, n=N) if raw_cands else []
            step_cands.append(ranked)
            batch_msgs.append(_build_step_messages(st["item"]["question"], st["chain"], ranked, lang=st["lang"]))

        if hasattr(backend, "chat_batch") and len(batch_msgs) > 1:
            raw_outs = backend.chat_batch(batch_msgs, max_new_tokens=max_new_tokens)
        else:
            raw_outs = [backend.chat(m, max_new_tokens=max_new_tokens) for m in batch_msgs]

        for st, cands, raw in zip(active, step_cands, raw_outs):
            st["n_calls"] += 1
            thought, sel_idx, next_q = _parse_step_output(raw, len(cands))
            chosen_list = []
            if sel_idx >= 1 and cands:
                picked = cands[sel_idx - 1]
                t = picked["triple"]
                st["chain"].append(t)
                st["seen"].add(_triple_key(t))
                chosen_list = [t]
                if picked["doc_id"] not in st["selected_doc_ids"]:
                    st["selected_doc_ids"].append(picked["doc_id"])

            st["steps"].append(
                {
                    "t": step_t,
                    "query": st["query"],
                    "thought": thought,
                    "core_triples": chosen_list,
                    "next_query": next_q if next_q else "<no question>",
                }
            )
            if not next_q or not cands:
                st["done"] = True
            else:
                st["query"] = next_q

    # Sinh đáp án cuối cùng dựa trên chuỗi triple đơn nhánh đã chọn (không có cascade ACMG)
    ans_msgs = [
        _build_answer_messages(st["item"]["question"], st["chain"], st["first_docs"], lang=st["lang"])
        for st in states
    ]
    if hasattr(backend, "chat_batch") and len(ans_msgs) > 1:
        ans_outs = backend.chat_batch(ans_msgs, max_new_tokens=256)
    else:
        ans_outs = [backend.chat(m, max_new_tokens=256) for m in ans_msgs]

    per_item_s = round((time.time() - t0) / len(items), 3)
    results = []
    for st, raw_ans in zip(states, ans_outs):
        st["n_calls"] += 1
        # Ưu tiên đưa doc_id của các triple đã chọn lên đầu danh sách retrieved_doc_ids
        ordered_docs = list(st["selected_doc_ids"])
        for did in st["retrieved_doc_ids"]:
            if did not in ordered_docs:
                ordered_docs.append(did)
        results.append(
            {
                "id": st["item"].get("id", ""),
                "system": "irag_greedy",
                "pred": _parse_answer(raw_ans),
                "retrieved_doc_ids": ordered_docs[:K],
                "core_triples": st["chain"],
                "granularity": None,
                "steps": st["steps"],
                "n_llm_calls": st["n_calls"],
                "latency_s": per_item_s,
            }
        )
    return results
