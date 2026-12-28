from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

GOLD_PATHS = {
    "2wikimqa": Path("data/processed/en/2wikimqa_eval.jsonl"),
    "vihermes": Path("data/processed/vi/vihermes_eval.jsonl"),
    "vidar": Path("data/processed/vi/vidar_eval.jsonl"),
}

SYSTEM_ORDER = {
    "no_retrieval": 0,
    "native_rag": 1,
    "irag_greedy": 2,
    "cirag_lite": 3,
    "cirag_student": 4,
}


def _nfc(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


def _normalize_answer(text: str, lang: str = "vi") -> str:
    s = _nfc(text).lower()
    lang_norm = _nfc(lang).lower()
    if lang_norm == "en":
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


def _extract_supporting_docs(supporting: Any) -> set[str]:
    docs: set[str] = set()
    for item in supporting or []:
        if isinstance(item, dict):
            doc_id = _nfc(item.get("doc_id", ""))
        else:
            doc_id = _nfc(item)
        if doc_id:
            docs.add(doc_id)
    return docs


def _recall_at_k(
    supporting: Any,
    retrieved_doc_ids: Any,
    k: int,
) -> float | None:
    gold_docs = _extract_supporting_docs(supporting)
    if not gold_docs:
        return None
    ret_list = retrieved_doc_ids if isinstance(retrieved_doc_ids, list) else []
    ret_docs: set[str] = set()
    for d in ret_list[:k]:
        doc_id = _nfc(d.get("doc_id", "")) if isinstance(d, dict) else _nfc(d)
        if doc_id:
            ret_docs.add(doc_id)
    return len(gold_docs & ret_docs) / len(gold_docs)


def _extract_id(row: dict[str, Any]) -> str:
    for key in ("id", "qid", "sample_id"):
        val = _nfc(row.get(key, ""))
        if val:
            return val
    return ""


def _extract_golds(row: dict[str, Any]) -> list[str]:
    raw = row.get("answers")
    if raw is None:
        raw = row.get("gold")
    if isinstance(raw, list):
        return [_nfc(a) for a in raw if _nfc(a)]
    if isinstance(raw, str) and _nfc(raw):
        return [_nfc(raw)]
    return []


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                malformed += 1
        except json.JSONDecodeError:
            malformed += 1
    return rows, malformed


def evaluate(
    pred_path: str | Path,
    gold_path: str | Path,
    *,
    strict_ids: bool = False,
) -> dict[str, Any]:
    """Đánh giá EM, F1, R@3, R@5 và xuất kèm thống kê chẩn đoán + chỉ số CIRAG."""
    gold_rows, gold_malformed = _load_jsonl(Path(gold_path))
    pred_rows, pred_malformed = _load_jsonl(Path(pred_path))

    preds_by_id: dict[str, dict[str, Any]] = {}
    dup_preds = 0
    missing_pred_id = 0
    for r in pred_rows:
        rid = _extract_id(r)
        if not rid:
            missing_pred_id += 1
            continue
        if rid in preds_by_id:
            dup_preds += 1
        preds_by_id[rid] = r

    gold_ids = {_extract_id(r) for r in gold_rows if _extract_id(r)}
    missing_ids = sorted(gold_ids - set(preds_by_id.keys()))

    ems: list[float] = []
    f1s: list[float] = []
    r3s: list[float] = []
    r5s: list[float] = []
    calls_list: list[float] = []
    lat_list: list[float] = []
    gran_counter: Counter[str] = Counter()

    empty_preds = 0
    unanswerable_preds = 0
    missing_supporting = 0
    missing_golds = 0

    for row in gold_rows:
        qid = _extract_id(row)
        lang = _nfc(row.get("lang") or "vi").lower()
        golds = _extract_golds(row)
        supporting = row.get("supporting")

        if not golds:
            missing_golds += 1

        pred_obj = preds_by_id.get(qid, {})
        pred_text = _nfc(pred_obj.get("pred") or "")
        retrieved_doc_ids = pred_obj.get("retrieved_doc_ids") or []

        if not pred_text:
            empty_preds += 1
        elif pred_text.lower() in {"unanswerable", "unanswerable."}:
            unanswerable_preds += 1

        ems.append(_exact_match(pred_text, golds, lang) if golds else 0.0)
        f1s.append(_token_f1(pred_text, golds, lang) if golds else 0.0)

        r3 = _recall_at_k(supporting, retrieved_doc_ids, 3)
        r5 = _recall_at_k(supporting, retrieved_doc_ids, 5)
        if r3 is None or r5 is None:
            missing_supporting += 1
        if r3 is not None:
            r3s.append(r3)
        if r5 is not None:
            r5s.append(r5)

        if pred_obj.get("n_llm_calls") is not None:
            calls_list.append(float(pred_obj["n_llm_calls"]))
        if pred_obj.get("latency_s") is not None:
            lat_list.append(float(pred_obj["latency_s"]))
        if pred_obj.get("granularity"):
            gran_counter[_nfc(pred_obj["granularity"]).lower()] += 1

    avg = lambda xs, ndigits=4: round(sum(xs) / len(xs), ndigits) if xs else 0.0

    diagnostics = {
        "pred_rows": len(pred_rows),
        "pred_malformed": pred_malformed,
        "gold_malformed": gold_malformed,
        "missing_pred_id": missing_pred_id,
        "dup_preds": dup_preds,
        "missing_ids_count": len(missing_ids),
        "missing_ids_sample": missing_ids[:10],
        "empty_preds": empty_preds,
        "unanswerable_preds": unanswerable_preds,
        "missing_golds": missing_golds,
        "missing_supporting": missing_supporting,
        "n_retrieval": len(r3s),
    }

    if strict_ids and (missing_ids or pred_malformed or gold_malformed):
        raise ValueError(f"Strict check failed: {diagnostics}")

    return {
        "EM": avg(ems),
        "F1": avg(f1s),
        "R@3": avg(r3s),
        "R@5": avg(r5s),
        "n": len(gold_rows),
        "avg_llm_calls": round(sum(calls_list) / len(calls_list), 2) if calls_list else None,
        "avg_latency_s": round(sum(lat_list) / len(lat_list), 2) if lat_list else None,
        "granularity_dist": dict(gran_counter),
        "diagnostics": diagnostics,
    }


def _warn_diagnostics(name: str, diag: dict[str, Any]) -> None:
    if diag["dup_preds"] or diag["missing_ids_count"] or diag["empty_preds"] or diag["pred_malformed"]:
        print(
            f"[WARN] {name}: missing_ids={diag['missing_ids_count']}, "
            f"dup_preds={diag['dup_preds']}, empty_preds={diag['empty_preds']}, "
            f"pred_malformed={diag['pred_malformed']}",
            file=sys.stderr,
        )


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100:.2f}"


def _fmt_num(val: float | None) -> str:
    return "-" if val is None else f"{val:.2f}"


def _run_batch(pred_dir: Path, out_dir: Path, *, strict_ids: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for pred_file in sorted(pred_dir.glob("*__*.jsonl")):
        stem = pred_file.stem
        if "__" not in stem:
            continue
        system, dataset = stem.split("__", 1)
        gold_path = GOLD_PATHS.get(dataset)
        if not gold_path or not gold_path.exists():
            print(f"[SKIP] Không tìm thấy gold cho dataset '{dataset}' ({pred_file.name})", file=sys.stderr)
            continue

        res = evaluate(pred_file, gold_path, strict_ids=strict_ids)
        _warn_diagnostics(pred_file.name, res["diagnostics"])

        rows.append({
            "dataset": dataset,
            "system": system,
            "n": res["n"],
            "EM": round(res["EM"] * 100, 2),
            "F1": round(res["F1"] * 100, 2),
            "R@3": round(res["R@3"] * 100, 2),
            "R@5": round(res["R@5"] * 100, 2),
            "avg_llm_calls": res["avg_llm_calls"],
            "avg_latency_s": res["avg_latency_s"],
            "granularity_dist": json.dumps(res["granularity_dist"], ensure_ascii=False) if res["granularity_dist"] else "",
            "missing_ids": res["diagnostics"]["missing_ids_count"],
            "dup_preds": res["diagnostics"]["dup_preds"],
        })

    if not rows:
        raise SystemExit(f"Không tìm thấy file prediction hợp lệ nào trong {pred_dir}")

    rows.sort(key=lambda r: (r["dataset"], SYSTEM_ORDER.get(r["system"], 99), r["system"]))

    csv_path = out_dir / "eval_summary.csv"
    fieldnames = [
        "dataset", "system", "n", "EM", "F1", "R@3", "R@5",
        "avg_llm_calls", "avg_latency_s", "granularity_dist", "missing_ids", "dup_preds",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| Dataset | System | N | EM (%) | F1 (%) | R@3 (%) | R@5 (%) | Avg Calls | Latency (s) | Granularity |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['dataset']} | {r['system']} | {r['n']} | {r['EM']:.2f} | {r['F1']:.2f} | "
            f"{r['R@3']:.2f} | {r['R@5']:.2f} | {_fmt_num(r['avg_llm_calls'])} | "
            f"{_fmt_num(r['avg_latency_s'])} | {r['granularity_dist']} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = out_dir / "eval_summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    print("\n=== KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP ===\n")
    print(md_text)
    print(f"Đã lưu:\n- {csv_path}\n- {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CIRAG evaluator (07_evaluate.py) — hỗ trợ cả chấm lẻ và chấm hàng loạt")
    # Chế độ chấm lẻ (tương thích 100% với bản của A)
    parser.add_argument("--pred", type=Path, default=None, help="Path to <system>__<dataset>.jsonl")
    parser.add_argument("--gold", type=Path, default=None, help="Path to <dataset>_eval.jsonl")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path (chế độ chấm lẻ)")
    # Chế độ chấm hàng loạt (cho bảng tổng hợp báo cáo)
    parser.add_argument("--pred_dir", type=Path, default=None, help="Thư mục chứa <system>__<dataset>.jsonl")
    parser.add_argument("--out_dir", type=Path, default=Path("report/tables"), help="Thư mục xuất eval_summary.csv/.md")
    parser.add_argument("--strict-ids", action="store_true", help="Fail if IDs are missing or lines are malformed")
    args = parser.parse_args()

    if args.pred_dir is not None:
        _run_batch(args.pred_dir, args.out_dir, strict_ids=args.strict_ids)
        return

    if args.pred is None or args.gold is None:
        parser.error("Cần truyền (--pred VÀ --gold) cho chế độ chấm lẻ, HOẶC --pred_dir cho chế độ chấm hàng loạt.")

    result = evaluate(args.pred, args.gold, strict_ids=args.strict_ids)
    _warn_diagnostics(args.pred.name, result["diagnostics"])

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()