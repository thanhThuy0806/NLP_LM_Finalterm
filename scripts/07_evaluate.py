from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


def _normalize_answer(text: str, lang: str = "vi") -> str:
    s = _nfc(text).lower()
    if lang == "en":
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _exact_match(pred: str, golds: list[str], lang: str = "vi") -> float:
    p = _normalize_answer(pred, lang)
    return 1.0 if any(p == _normalize_answer(g, lang) for g in golds) else 0.0


def _token_f1(pred: str, golds: list[str], lang: str = "vi") -> float:
    p_toks = _normalize_answer(pred, lang).split()
    if not p_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    best = 0.0
    for g in golds:
        g_toks = _normalize_answer(g, lang).split()
        if not g_toks:
            continue
        ov = sum((p_cnt & Counter(g_toks)).values())
        if ov:
            prec = ov / len(p_toks)
            rec = ov / len(g_toks)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def _recall_at_k(
    supporting: list[dict[str, Any]],
    retrieved_doc_ids: list[str],
    k: int,
) -> float | None:
    gold_docs = {_nfc(s.get("doc_id", "")) for s in (supporting or []) if _nfc(s.get("doc_id", ""))}
    if not gold_docs:
        return None
    ret_docs = {_nfc(d) for d in (retrieved_doc_ids or [])[:k] if _nfc(d)}
    return len(gold_docs & ret_docs) / len(gold_docs)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(pred_path: str | Path, gold_path: str | Path) -> dict[str, float | int]:
    """Trả về dict {EM, F1, R@3, R@5, n}. Schema pred: xem docs/schema.md.

    Note (VI): ViHERMES/ViDAR có đáp án dài nên không dùng EM làm metric chính
    (vẫn giữ khóa EM trong dict để tương thích schema); đánh giá chính dựa trên
    Token F1 (NFC), Recall@3/5 (Passage) và Qwen2.5-14B-4bit Judge.
    """
    gold_rows = _load_jsonl(Path(gold_path))
    pred_rows = _load_jsonl(Path(pred_path))
    preds_by_id = {_nfc(r["id"]): r for r in pred_rows if "id" in r}

    ems: list[float] = []
    f1s: list[float] = []
    r3s: list[float] = []
    r5s: list[float] = []

    for row in gold_rows:
        qid = _nfc(row["id"])
        lang = _nfc(row.get("lang") or "vi")
        golds = [_nfc(a) for a in (row.get("answers") or []) if _nfc(a)]
        supporting = row.get("supporting") or []

        pred_obj = preds_by_id.get(qid, {})
        pred_text = _nfc(pred_obj.get("pred") or "")
        retrieved_doc_ids = pred_obj.get("retrieved_doc_ids") or []

        ems.append(_exact_match(pred_text, golds, lang) if golds else 0.0)
        f1s.append(_token_f1(pred_text, golds, lang) if golds else 0.0)

        r3 = _recall_at_k(supporting, retrieved_doc_ids, 3)
        r5 = _recall_at_k(supporting, retrieved_doc_ids, 5)
        if r3 is not None:
            r3s.append(r3)
        if r5 is not None:
            r5s.append(r5)

    avg = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0
    return {
        "EM": avg(ems),
        "F1": avg(f1s),
        "R@3": avg(r3s),
        "R@5": avg(r5s),
        "n": len(gold_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CIRAG-vi evaluator following docs/schema.md")
    parser.add_argument("--pred", type=Path, required=True, help="outputs/predictions/<system>__<dataset>.jsonl")
    parser.add_argument("--gold", type=Path, required=True, help="data/processed/{en,vi}/<dataset>_eval.jsonl")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    result = evaluate(args.pred, args.gold)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
