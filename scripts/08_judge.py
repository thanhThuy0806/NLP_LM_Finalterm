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


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _parse_judge_json(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", _nfc(raw), flags=re.MULTILINE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            score = max(0, min(2, int(obj.get("score", 0))))
            verdict = obj.get("verdict") or {0: "incorrect", 1: "partial", 2: "correct"}[score]
            return {
                "score": score,
                "verdict": _nfc(verdict),
                "reason": _nfc(obj.get("reason", "")),
            }
        except Exception:
            pass
    return {"score": 0, "verdict": "parse_error", "reason": cleaned[:300]}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen2.5-14B-4bit LLM-as-a-Judge (schema.md compliant).")
    parser.add_argument("--gold", "--eval-file", dest="gold_path", type=Path, required=True)
    parser.add_argument("--pred", "--preds-file", dest="pred_path", type=Path, required=True)
    parser.add_argument("--out", "--out-jsonl", dest="out_path", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default=MODEL_ID_DEFAULT)
    parser.add_argument("--limit", type=int, default=20, help="Số mẫu tối đa (0 = toàn bộ).")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    gold_rows = _load_jsonl(args.gold_path)
    pred_rows = _load_jsonl(args.pred_path)
    preds_by_id = {_nfc(r["id"]): r for r in pred_rows if "id" in r}

    existing_rows = _load_jsonl(args.out_path)
    done_ids = {_nfc(r["id"]) for r in existing_rows if "id" in r}

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    target_rows = gold_rows[: args.limit] if args.limit and args.limit > 0 else gold_rows

    for row in target_rows:
        qid = _nfc(row["id"])
        if qid in done_ids:
            continue

        question = _nfc(row.get("question", ""))
        golds = [_nfc(a) for a in (row.get("answers") or []) if _nfc(a)]
        pred_obj = preds_by_id.get(qid, {})
        prediction = _nfc(pred_obj.get("pred") or "")
        system_name = _nfc(pred_obj.get("system") or "")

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
            )
        gen_text = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        judged = _parse_judge_json(gen_text)

        record = {
            "id": qid,
            "system": system_name,
            "score": judged["score"],
            "normalized_score": round(judged["score"] / 2.0, 4),
            "verdict": judged["verdict"],
            "reason": judged["reason"],
        }
        _append_jsonl(args.out_path, record)
        done_ids.add(qid)

    all_rows = _load_jsonl(args.out_path)
    avg_score = sum(r["score"] for r in all_rows) / len(all_rows) if all_rows else 0.0
    print(
        f"Judged={len(all_rows)} | mean_score(0-2)={avg_score:.3f} "
        f"| normalized={avg_score / 2.0:.3f}"
    )


if __name__ == "__main__":
    main()
