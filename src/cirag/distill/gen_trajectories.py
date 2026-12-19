"""
[Task D4] Sinh 500 quỹ đạo Teacher (Qwen2.5-14B-Instruct 4-bit) bằng vòng lặp ICI (C4).
=========================================================================================
Tích hợp trực tiếp với:
  - C4: cirag.ici_acmg.ici_loop.run_ici(question, retriever, backend, triple_cache, cfg)
  - B6: cirag.triples.cache.load_cache(path)
  - D2: data/splits/train_500.jsonl (250 EN 2WikiMQA + 250 VI ViHERMES)
  - D5: Xuất outputs/trajectories/teacher_trajectories.jsonl tương thích 100% với build_sft.py

Tính năng bắt buộc cho Kaggle 2x T4:
  - Ghi nối từng dòng (append JSONL) & tự động resume theo `id` nếu session ngắt.
  - Hỗ trợ chia lô (--lang en|vi|all, --start, --end) để chạy song song nhiều tài khoản Kaggle.
  - Tự động giải phóng VRAM retriever giữa 2 ngôn ngữ (EN -> VI) để tránh OOM.
  - Tự tính sẵn EM, Token F1 (chuẩn hóa Unicode NFC) từ câu trả lời ACMG/Teacher để D5 lọc ngay.
"""

import gc
import json
import os
import re
import string
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from cirag.ici_acmg.ici_loop import run_ici
from cirag.triples.cache import load_cache

try:
    from cirag.ici_acmg.acmg import run_acmg
except Exception:
    run_acmg = None

try:
    from prompts.prompts_vn import PROMPT_INTEGRATION_VN
except Exception:
    PROMPT_INTEGRATION_VN = None


# ==============================================================================
# 1. CHUẨN HÓA & TÍNH EM / TOKEN F1 NHANH (PHỤC VỤ LỌC REJECTION SAMPLING Ở D5)
# ==============================================================================

def _normalize_text(text: str, lang: str = "en") -> str:
    text = unicodedata.normalize("NFC", text or "").lower().strip()
    if lang == "en":
        text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Bỏ dấu câu
    punct = string.punctuation + "“”‘’…–—"
    text = text.translate(str.maketrans({c: " " for c in punct}))
    return " ".join(text.split())


def compute_em_f1(pred: str, golds: List[str], lang: str = "en") -> Tuple[float, float]:
    if not pred or not golds:
        return 0.0, 0.0
    norm_p = _normalize_text(pred, lang)
    p_toks = norm_p.split()
    best_em, best_f1 = 0.0, 0.0
    for g in golds:
        norm_g = _normalize_text(g, lang)
        if norm_p == norm_g:
            best_em = 1.0
        g_toks = norm_g.split()
        if not p_toks or not g_toks:
            continue
        common = Counter(p_toks) & Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(p_toks)
        rec = num_same / len(g_toks)
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
    return round(best_em, 4), round(best_f1, 4)


# ==============================================================================
# 2. CHUYỂN ĐỔI LỊCH SỬ ICI -> ĐỊNH DẠNG QUỸ ĐẠO (x, I, H, y_t) CHO D5
# ==============================================================================

def format_triples_text(triples: List[List[str]]) -> str:
    if not triples:
        return "[]"
    parts = []
    for t in triples:
        if isinstance(t, (list, tuple)) and len(t) == 3:
            parts.append(f"({t[0]!r}, {t[1]!r}, {t[2]!r})")
        else:
            parts.append(str(t))
    return "; ".join(parts)


def format_teacher_output(thought: str, core_triples: List[List[str]], next_query: Optional[str]) -> str:
    """Đóng gói quyết định y_t = (r_t, T~_t, a_{t+1}) đúng chuẩn 3 thẻ để D5 huấn luyện SFT."""
    facts_json = json.dumps({"fact": core_triples or []}, ensure_ascii=False)
    q_out = next_query.strip() if (next_query and str(next_query).strip()) else "<no question>"
    return (
        f"[[ ## thought ## ]] {(thought or '').strip()}\n"
        f"[[ ## fact_after_filter ## ]] {facts_json}\n"
        f"[[ ## question ## ]] {q_out}"
    )


def _fallback_answer_from_context(backend, question: str, C, S, D, lang: str = "en") -> Tuple[str, str]:
    """Sinh câu trả lời cuối nếu acmg.py chưa sẵn sàng, giúp chấm EM/F1 lọc quỹ đạo."""
    if D:
        ctx = "\n\n".join(d.get("text", "") for d in D[:5] if isinstance(d, dict))
        gran = "document"
    elif S:
        ctx = "\n".join(S[:15])
        gran = "sentence"
    else:
        ctx = format_triples_text(C)
        gran = "triple"

    if lang == "vi":
        prompt = (
            f"Dựa vào thông tin sau để trả lời ngắn gọn, chính xác câu hỏi.\n"
            f"Thông tin:\n{ctx[:4000]}\n\nCâu hỏi: {question}\nCâu trả lời:"
        )
    else:
        prompt = (
            f"Answer the question concisely based only on the context below.\n"
            f"Context:\n{ctx[:4000]}\n\nQuestion: {question}\nAnswer:"
        )
    msgs = [{"role": "user", "content": prompt}]
    ans = backend.chat(msgs, max_new_tokens=160) if hasattr(backend, "chat") else str(backend.generate(prompt))
    return ans.strip(), gran


def load_done_ids(output_path: str) -> set:
    done = set()
    if not output_path or not os.path.exists(output_path):
        return done
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def append_jsonl_safe(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


# ==============================================================================
# 3. HÀM CHÍNH SINH QUỸ ĐẠO TEACHER (TASK D4)
# ==============================================================================

def generate_trajectories_for_items(
    items: List[Dict[str, Any]],
    retriever: Any,
    backend: Any,
    triple_cache: Dict[str, Any],
    cfg: Dict[str, Any],
    output_path: str,
    run_final_answer: bool = True,
) -> Dict[str, int]:
    """
    Chạy vòng lặp ICI (C4) với Teacher 14B cho danh sách câu hỏi cùng 1 ngôn ngữ,
    ghi nối từng dòng vào `output_path` (hỗ trợ resume).
    """
    done_ids = load_done_ids(output_path)
    stats = {"total": len(items), "skipped_resume": 0, "generated": 0, "errors": 0}

    prompt_ref = (cfg.get("prompts") or {}).get("integration", "default")

    for idx, item in enumerate(items, start=1):
        qid = item["id"]
        if qid in done_ids:
            stats["skipped_resume"] += 1
            continue

        question = unicodedata.normalize("NFC", item["question"]).strip()
        lang = item.get("lang", "en").lower()
        gold_answers = item.get("answers") or ([item["answer"]] if "answer" in item else [])

        t0 = time.time()
        try:
            # 1) Chạy vòng lặp ICI (C4) với Teacher 14B
            C, S, D, history = run_ici(
                question=question,
                retriever=retriever,
                backend=backend,
                triple_cache=triple_cache,
                cfg=cfg,
            )

            # 2) Sinh câu trả lời cuối (ACMG hoặc fallback) để chấm chất lượng quỹ đạo ở D5
            pred, granularity = "", None
            if run_final_answer:
                if run_acmg is not None:
                    try:
                        pred, granularity = run_acmg(question, C, S, D, backend, cfg)
                    except TypeError:
                        pred, granularity = _fallback_answer_from_context(backend, question, C, S, D, lang)
                else:
                    pred, granularity = _fallback_answer_from_context(backend, question, C, S, D, lang)

            em, f1 = compute_em_f1(pred, gold_answers, lang=lang)

            # 3) Đóng gói từng bước quỹ đạo xi = {(y_t, o_{t+1})} khớp build_sft.py (D5)
            sft_steps = []
            for st in history:
                cands = st.get("candidates") or []
                core = st.get("core_triples") or []
                thought = st.get("thought") or ""
                next_q = st.get("next_query")
                sft_steps.append({
                    "step": st.get("t"),
                    "query": st.get("query"),
                    "candidates": cands,
                    "candidates_text": format_triples_text(cands),
                    "thought": thought,
                    "core_triples": core,
                    "next_query": next_q,
                    "teacher_output": format_teacher_output(thought, core, next_q),
                })

            record = {
                "id": qid,
                "lang": lang,
                "question": question,                 # x
                "answers": gold_answers,
                "instruction_ref": prompt_ref,        # I
                "num_steps": len(sft_steps),
                "steps": sft_steps,                   # lịch sử H + quyết định y_t từng bước
                "core_triples_cumulative": C,
                "retrieved_doc_ids": [d["doc_id"] for d in D if isinstance(d, dict) and "doc_id" in d],
                "pred": pred,
                "granularity": granularity,
                "em": em,
                "f1": f1,
                "latency_s": round(time.time() - t0, 2),
            }

            append_jsonl_safe(output_path, record)
            done_ids.add(qid)
            stats["generated"] += 1

            print(
                f"[{idx}/{len(items)}] {qid} ({lang}) | steps={len(sft_steps)} | "
                f"EM={em} F1={f1} | {record['latency_s']}s"
            )
        except Exception as e:
            stats["errors"] += 1
            print(f"[ERROR] {qid}: {type(e).__name__}: {e}")

        # Dọn cache GPU định kỳ mỗi 10 câu tránh phân mảnh VRAM trên T4
        if idx % 10 == 0:
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return stats
