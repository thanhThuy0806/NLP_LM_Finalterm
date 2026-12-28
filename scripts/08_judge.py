"""LLM-as-a-Judge dùng Qwen2.5-14B-Instruct (4-bit) cho ViHERMES / ViDAR."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID_DEFAULT = "Qwen/Qwen2.5-14B-Instruct"

JUDGE_SYSTEM_PROMPT = (
    "Bạn là giám khảo đánh giá QA tiếng Việt (ViHERMES / ViDAR). "
    "Chấm mức độ đúng ngữ nghĩa của câu trả lời dự đoán so với đáp án chuẩn theo thang điểm 0, 1, 2: "
    "2 = hoàn toàn chính xác và đủ ý cốt lõi; "
    "1 = đúng một phần hoặc thiếu chi tiết/điều kiện quan trọng; "
    "0 = sai, lạc đề, hoặc bịa thông tin. "
    'Chỉ trả về đúng một JSON hợp lệ dạng: {"score": 0|1|2, "verdict": "incorrect|partial|correct", "reason": "..."}'
)


def _nfc(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        for key in ("text", "answer", "pred", "prediction", "content"):
            if key in value and value[key] is not None:
                value = value[key]
                break
        else:
            value = json.dumps(value, ensure_ascii=False)
    elif isinstance(value, (list, tuple)):
        parts = [_nfc(item) for item in value]
        return " | ".join(p for p in parts if p)
    return unicodedata.normalize("NFC", str(value)).strip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL không hợp lệ tại {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Mỗi dòng JSONL phải là object tại {path}:{line_no}")
            rows.append(obj)
    return rows


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _extract_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _parse_judge_json(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", _nfc(raw), flags=re.MULTILINE).strip()
    obj = _extract_json_object(cleaned)
    if obj is not None:
        try:
            raw_score = obj.get("score", 0)
            score = max(0, min(2, int(raw_score)))
            verdict = _nfc(obj.get("verdict")) or {0: "incorrect", 1: "partial", 2: "correct"}[score]
            return {
                "score": score,
                "verdict": verdict,
                "reason": _nfc(obj.get("reason", "")),
            }
        except (TypeError, ValueError):
            pass
    return {"score": 0, "verdict": "parse_error", "reason": cleaned[:300]}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen2.5-14B-4bit LLM-as-a-Judge (schema.md compliant).")
    parser.add_argument("--gold", "--eval-file", dest="gold_path", type=Path, required=True)
    parser.add_argument("--pred", "--preds-file", dest="pred_path", type=Path, required=True)
    parser.add_argument("--out", "--out-jsonl", dest="out_path", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default=MODEL_ID_DEFAULT)
    parser.add_argument("--offset", type=int, default=0, help="Chỉ số bắt đầu trong tập gold.")
    parser.add_argument("--limit", type=int, default=20, help="Số mẫu tối đa (0 = toàn bộ).")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    gold_rows = _load_jsonl(args.gold_path)
    pred_rows = _load_jsonl(args.pred_path)
    preds_by_id = {
        _nfc(r["id"]): r
        for r in pred_rows
        if r.get("id") is not None and _nfc(r["id"])
    }

    existing_rows = _load_jsonl(args.out_path)
    done_ids = {
        _nfc(r["id"])
        for r in existing_rows
        if r.get("id") is not None and _nfc(r["id"])
    }

    start = max(0, args.offset)
    target_rows = gold_rows[start:] if args.limit <= 0 else gold_rows[start : start + args.limit]

    if done_ids:
        skipped = sum(1 for r in target_rows if _nfc(r.get("id")) in done_ids)
        print(
            f"[RESUME] {args.out_path} đã có {len(done_ids)} bản ghi "
            f"(bỏ qua {skipped}/{len(target_rows)} mẫu trong batch hiện tại)."
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    for row in target_rows:
        qid = _nfc(row.get("id"))
        if not qid or qid in done_ids:
            continue

        question = _nfc(row.get("question", ""))
        raw_answers = row.get("answers") or []
        if not isinstance(raw_answers, list):
            raw_answers = [raw_answers]
        golds = [g for g in (_nfc(a) for a in raw_answers) if g]

        pred_obj = preds_by_id.get(qid, {})
        prediction = _nfc(pred_obj.get("pred"))
        system_name = _nfc(pred_obj.get("system"))

        user_msg = (
            f"Câu hỏi: {question}\n"
            f"Đáp án chuẩn: {' | '.join(golds)}\n"
            f"Câu trả lời dự đoán: {prediction}"
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_text = tokenizer.decode(
            gen_ids[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        judged = _parse_judge_json(gen_text)

        score = int(judged["score"])
        record = {
            "id": qid,
            "system": system_name,
            "score": score,
            "normalized_score": round(score / 2.0, 4),
            "verdict": judged["verdict"],
            "reason": judged["reason"],
        }
        _append_jsonl(args.out_path, record)
        done_ids.add(qid)

    all_rows = _load_jsonl(args.out_path)
    avg_score = sum(int(r.get("score", 0)) for r in all_rows) / len(all_rows) if all_rows else 0.0
    print(
        f"Judged={len(all_rows)} | mean_score(0-2)={avg_score:.3f} "
        f"| normalized={avg_score / 2.0:.3f}"
    )


if __name__ == "__main__":
    main()
