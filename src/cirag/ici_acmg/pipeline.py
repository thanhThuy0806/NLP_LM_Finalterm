"""Ghép ICI + ACMG, trả về dict chuẩn predictions jsonl theo từng câu (C)."""

import time
from cirag.ici_acmg.ici_loop import run_ici
from cirag.ici_acmg.acmg import acmg


def run_cirag(
    question,
    retriever,
    backend,
    triple_cache,
    cfg,
    lang=None,
    qid=None,
    system="cirag",
):
    """Chạy trọn vẹn ICI + ACMG cho 1 câu hỏi và trả về dict đúng schema docs/schema.md."""
    t0 = time.time()
    lang = lang or cfg.get("lang", "en")

    C, S, D, history = run_ici(
        question, retriever, backend, triple_cache, cfg, lang=lang
    )
    pred, granularity, n_acmg_calls = acmg(
        backend, question, C, S, D, cfg, lang=lang
    )

    steps = [
        {k: step[k] for k in ("t", "query", "thought", "core_triples", "next_query")}
        for step in history
    ]
    return {
        "id": qid,
        "system": system,
        "pred": pred,
        "retrieved_doc_ids": [d["doc_id"] for d in D],
        "core_triples": C,
        "granularity": granularity,
        "steps": steps,
        "n_llm_calls": len(history) + n_acmg_calls,
        "latency_s": round(time.time() - t0, 2),
    }