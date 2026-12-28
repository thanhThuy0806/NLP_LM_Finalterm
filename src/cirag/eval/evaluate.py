"""Đọc file predictions jsonl và xuất bảng điểm chuẩn docs/schema.md."""

from collections import Counter
from pathlib import Path
from cirag.eval.metrics import exact_match, f1_score, recall_at_k
from cirag.utils.io import read_jsonl


def _extract_gold_doc_ids(gold_row: dict) -> list[str]:
    supporting = gold_row.get("supporting") or []
    return list(dict.fromkeys(item["doc_id"] for item in supporting if item.get("doc_id")))


def evaluate(pred_path: str | Path, gold_path: str | Path, return_details: bool = False) -> dict:
    """Trả về dict {EM, F1, R@3, R@5, avg_llm_calls, avg_latency_s, granularity_dist, n}."""
    preds = read_jsonl(pred_path)
    golds = read_jsonl(gold_path)
    gold_map = {row["id"]: row for row in golds}

    em_list, f1_list = [], []
    r3_list, r5_list = [], []
    calls_list, lat_list = [], []
    gran_counter = Counter()
    per_sample = []

    for p in preds:
        qid = p.get("id")
        if qid not in gold_map:
            continue
        g = gold_map[qid]
        lang = g.get("lang", "en")
        pred_text = p.get("pred") or ""
        answers = g.get("answers") or []
        gold_docs = _extract_gold_doc_ids(g)
        ret_docs = p.get("retrieved_doc_ids")

        em = exact_match(pred_text, answers, lang=lang)
        f1 = f1_score(pred_text, answers, lang=lang)
        r3 = recall_at_k(ret_docs, gold_docs, k=3)
        r5 = recall_at_k(ret_docs, gold_docs, k=5)

        em_list.append(em)
        f1_list.append(f1)
        if r3 is not None:
            r3_list.append(r3)
        if r5 is not None:
            r5_list.append(r5)
        if p.get("n_llm_calls") is not None:
            calls_list.append(float(p["n_llm_calls"]))
        if p.get("latency_s") is not None:
            lat_list.append(float(p["latency_s"]))
        if p.get("granularity"):
            gran_counter[p["granularity"]] += 1

        if return_details:
            per_sample.append({
                "id": qid,
                "lang": lang,
                "question": g.get("question", ""),
                "gold_answers": answers,
                "gold_doc_ids": gold_docs,
                "pred": pred_text,
                "retrieved_doc_ids": ret_docs,
                "granularity": p.get("granularity"),
                "steps": p.get("steps"),
                "core_triples": p.get("core_triples"),
                "em": em,
                "f1": f1,
                "r3": r3,
                "r5": r5,
                "n_llm_calls": p.get("n_llm_calls"),
                "latency_s": p.get("latency_s"),
            })

    n = len(em_list)
    def _avg(vals, scale=100.0):
        return round(sum(vals) / len(vals) * scale, 2) if vals else None

    summary = {
        "n": n,
        "EM": _avg(em_list, 100.0),
        "F1": _avg(f1_list, 100.0),
        "R@3": _avg(r3_list, 100.0),
        "R@5": _avg(r5_list, 100.0),
        "avg_llm_calls": _avg(calls_list, 1.0),
        "avg_latency_s": _avg(lat_list, 1.0),
        "granularity_dist": dict(gran_counter),
    }
    if return_details:
        summary["per_sample"] = per_sample
    return summary