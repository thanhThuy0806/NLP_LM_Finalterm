"""Cascade triple -> sentence -> document (C)."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_FILES = {
    "triple": REPO_ROOT / "prompts" / "acmg_triple.txt",
    "sentence": REPO_ROOT / "prompts" / "acmg_sentence.txt",
    "document": REPO_ROOT / "prompts" / "acmg_document.txt",
}


def _format_context(g, C, S, D):
    if g == "triple":
        return "\n".join(f"({', '.join(t)})" for t in C)
    if g == "sentence":
        return "\n".join(S)
    if g == "document":
        return "\n\n".join(
            f"{d.get('title', '')}\n{d.get('text', '')}".strip() for d in D
        )
    return ""


def _load_acmg_prompt(g, cfg=None):
    custom = ((cfg or {}).get("prompts") or {}).get(f"acmg_{g}")
    target = Path(custom) if custom is not None else PROMPT_FILES[g]
    if not target.is_absolute() and not target.exists():
        target = REPO_ROOT / target
    return target.read_text(encoding="utf-8").strip()


def _build_acmg_messages(g, ctx, question, cfg=None):
    system_prompt = _load_acmg_prompt(g, cfg=cfg)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{ctx}\n\nQuestion: {question}\nThought:"},
    ]
    return messages


def _extract_answer_from_response(response):
    """Trích xuất answer từ response của model (giữ được đáp án nhiều dòng cho tiếng Việt)."""
    text = (response or "").strip()
    parts = re.split(r"answer\s*:", text, flags=re.IGNORECASE)
    if len(parts) > 1:
        return parts[-1].strip()
    return text


def acmg(backend, question, C, S, D, cfg):
    """Trả về (answer, granularity_used, n_calls)."""
    levels = cfg["acmg"]["levels"]
    refusal_token = cfg["acmg"]["refusal_token"].lower()
    n_calls = 0
    last_answer = ""

    for g in levels:
        ctx = _format_context(g, C, S, D)
        messages = _build_acmg_messages(g, ctx, question, cfg=cfg)
        raw_response = backend.chat(messages)
        n_calls += 1
        last_answer = _extract_answer_from_response(raw_response)

        if last_answer and refusal_token not in last_answer.lower():
            return last_answer, g, n_calls

    return last_answer, "default", n_calls


