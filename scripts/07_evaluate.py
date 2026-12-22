from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


def normalize_answer(text: str, lang: str = "vi") -> str:
    s = normalize_nfc(text).lower()
    if lang == "en":
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, golds: list[str], lang: str = "vi") -> float:
    p = normalize_answer(pred, lang)
    return 1.0 if any(p == normalize_answer(g, lang) for g in golds) else 0.0


def token_f1(pred: str, golds: list[str], lang: str = "vi") -> float:
    pred_tokens = normalize_answer(pred, lang).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    pred_cnt = Counter(pred_tokens)
    for g in golds:
        gold_tokens = normalize_answer(g, lang).split()
        if not gold_tokens:
            continue
        overlap = sum((pred_cnt & Counter(gold_tokens)).values())
        if overlap == 0:
            continue
        prec = overlap / len(pred_tokens)
        rec = overlap / len(gold_tokens)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def _extract_gold_sets(supporting: list[dict[str, Any]]) -> tuple[set[str], set[tuple[str, int]]]:
    gold_docs, gold_sents = set(), set()
    for item in supporting or []:
        doc_id = normalize_nfc(item.get("doc_id", ""))
        if not doc_id:
            continue
        gold_docs.add(doc_id)
        for sid in item.get("sent_ids") or []:
            gold_sents.add((doc_id, int(sid)))
    return gold_docs, gold_sents


def _extract_retrieved_sets(retrieved: list[Any], k: int) -> tuple[list[str], list[tuple[str, int]]]:
    docs, sents = [], []
    for entry in (retrieved or [])[:k]:
        if isinstance(entry, str):
            docs.append(normalize_nfc(entry))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            d = normalize_nfc(entry[0])
            docs.append(d)
            sents.append((d, int(entry[1])))
        elif isinstance(entry, dict):
            d = normalize_nfc(entry.get("doc_id", ""))
            docs.append(d)
            if entry.get("sent_id") is not None:
                sents.append((d, int(entry["sent_id"])))
    return docs, sents


def recall_at_k(supporting: list[dict[str, Any]], retrieved: list[Any], k: int) -> dict[str, float | None]:
    gold_docs, gold_sents = _extract_gold_sets(supporting)
    ret_docs, ret_sents = _extract_retrieved_sets(retrieved, k)
    return {
        "doc": (len(gold_docs & set(ret_docs)) / len(gold_docs)) if gold_docs else None,
        "sent": (len(gold_sents & set(ret_sents)) / len(gold_sents)) if gold_sents else None,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_predictions(eval_rows: list[dict[str, Any]], preds_by_id: dict[str, dict[str, Any]], default_lang: str = "vi"):
    per_sample = []
    em_s, f1_s, r3_d, r5_d, r3_s, r5_s = [], [], [], [], [], []
    for row in eval_rows:
        qid = normalize_nfc(row["id"])
        lang = normalize_nfc(row.get("lang") or default_lang) or default_lang
        golds = [normalize_nfc(a) for a in (row.get("answers") or []) if normalize_nfc(a)]
        supporting = row.get("supporting") or []
        pred_obj = preds_by_id.get(qid, {})
        pred_ans = normalize_nfc(pred_obj.get("prediction") or pred_obj.get("answer") or "")
        retrieved = pred_obj.get("retrieved") or pred_obj.get("contexts") or []

        em = exact_match(pred_ans, golds, lang) if golds else 0.0
        f1 = token_f1(pred_ans, golds, lang) if golds else 0.0
        r3 = recall_at_k(supporting, retrieved, 3)
        r5 = recall_at_k(supporting, retrieved, 5)

        em_s.append(em)
        f1_s.append(f1)
        for bucket, val in [(r3_d, r3["doc"]), (r5_d, r5["doc"]), (r3_s, r3["sent"]), (r5_s, r5["sent"])]:
            if val is not None:
                bucket.append(val)

        per_sample.append({
            "id": qid, "lang": lang, "em": em, "f1": f1,
            "recall@3_passage": r3["doc"], "recall@5_passage": r5["doc"],
            "recall@3_sentence": r3["sent"], "recall@5_sentence": r5["sent"],
        })

    avg = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0
    summary = {
        "n_samples": len(eval_rows),
        "em": avg(em_s),
        "token_f1": avg(f1_s),
        "recall@3_passage": avg(r3_d),
        "recall@5_passage": avg(r5_d),
        "recall@3_sentence": avg(r3_s),
        "recall@5_sentence": avg(r5_s),
        "n_sentence_gold": len(r3_s),
    }
    return summary, per_sample


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-file", type=Path, required=True)
    p.add_argument("--preds-file", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--per-sample-jsonl", type=Path, default=None)
    p.add_argument("--default-lang", type=str, default="vi")
    args = p.parse_args()

    eval_rows = load_jsonl(args.eval_file)
    preds_by_id = {normalize_nfc(r["id"]): r for r in load_jsonl(args.preds_file) if "id" in r}
    summary, per_sample = evaluate_predictions(eval_rows, preds_by_id, args.default_lang)
    if args.default_lang == "vi":
        summary["note"] = "VI report prioritizes token_f1, recall@k, and LLM-as-a-Judge over EM due to long answers."

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.per_sample_jsonl:
        args.per_sample_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(args.per_sample_jsonl, "w", encoding="utf-8") as f:
            for r in per_sample:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
