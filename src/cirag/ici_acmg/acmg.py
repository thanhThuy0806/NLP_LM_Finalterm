"""Cascade triple -> sentence -> document (C)."""

import importlib.util
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VN_PROMPT_MODULE = REPO_ROOT / "prompts" / "prompts_vn.py"
PROMPT_FILES = {
    "triple": REPO_ROOT / "prompts" / "acmg_triple.txt",
    "sentence": REPO_ROOT / "prompts" / "acmg_sentence.txt",
    "document": REPO_ROOT / "prompts" / "acmg_document.txt",
    "passage": REPO_ROOT / "prompts" / "acmg_document.txt",
}
VN_PROMPT_KEYS = {
    "triple": ("acmg_triple", "{triples}"),
    "sentence": ("acmg_sentence", "{sentence}"),
    "document": ("acmg_passage", "{passage}"),
    "passage": ("acmg_passage", "{passage}"),
}


def _load_prompts_vn(module_path=None):
    """Nạp dict PROMPTS_VN từ prompts/prompts_vn.py (nhánh a/data-prompts)."""
    target = Path(module_path) if module_path is not None else DEFAULT_VN_PROMPT_MODULE
    if not target.is_absolute() and not target.exists():
        target = REPO_ROOT / target
    if not target.exists():
        return None
    spec = importlib.util.spec_from_file_location("cirag_prompts_vn", target)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "PROMPTS_VN", None)


def _format_context(g, C, S, D):
    if g == "triple":
        # Khớp ví dụ trong PROMPT_ACMG_TRIPLE_VN: ("s", "r", "o"), ("s2", "r2", "o2")
        return ", ".join(
            "(" + ", ".join(f'"{x}"' for x in t) + ")" for t in C
        )
    if g == "sentence":
        return "\n".join(S)
    if g in ("document", "passage"):
        return "\n\n".join(
            f"{d.get('title', '')}\n{d.get('text', '')}".strip() for d in D
        )
    return ""


def _load_acmg_prompt(g, cfg=None, lang="en"):
    custom = ((cfg or {}).get("prompts") or {}).get(f"acmg_{g}")
    if custom is not None:
        target = Path(custom)
        if not target.is_absolute() and not target.exists():
            target = REPO_ROOT / target
        if target.suffix == ".py":
            prompts_vn = _load_prompts_vn(target)
            vn_key, _ = VN_PROMPT_KEYS[g]
            if prompts_vn and vn_key in prompts_vn:
                return prompts_vn[vn_key].strip()
        return target.read_text(encoding="utf-8").strip()

    if str(lang).lower() in ("vi", "vn"):
        prompts_vn = _load_prompts_vn()
        vn_key, _ = VN_PROMPT_KEYS[g]
        if prompts_vn and vn_key in prompts_vn:
            return prompts_vn[vn_key].strip()

    return PROMPT_FILES[g].read_text(encoding="utf-8").strip()


def _build_acmg_messages(g, ctx, question, cfg=None, lang="en"):
    template = _load_acmg_prompt(g, cfg=cfg, lang=lang)
    _, placeholder = VN_PROMPT_KEYS[g]

    # Nếu là template kiểu prompts_vn.py (có sẵn placeholder {triples}/{sentence}/{passage} và {query})
    if placeholder in template and "{query}" in template:
        filled = template.replace(placeholder, ctx).replace("{query}", question)
        return [
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý trả lời câu hỏi quy chế Việt Nam. "
                    "LUÔN trả lời 100% bằng tiếng Việt, không dùng tiếng Trung. "
                    "Viết phần Thought ngắn gọn (tối đa 3 câu) rồi kết thúc bằng 'Answer: '."
                ),
            },
            {"role": "user", "content": filled},
        ]

    # Mặc định bản EN (system prompt + user message)
    return [
        {"role": "system", "content": template},
        {"role": "user", "content": f"{ctx}\n\nQuestion: {question}\nThought:"},
    ]


def _extract_answer_from_response(response):
    """Trích xuất answer từ response của model (giữ được đáp án nhiều dòng cho tiếng Việt)."""
    text = (response or "").strip()
    parts = re.split(r"answer\s*:", text, flags=re.IGNORECASE)
    if len(parts) > 1:
        return parts[-1].strip()
    return text


def acmg(backend, question, C, S, D, cfg, lang=None):
    """Trả về (answer, granularity_used, n_calls)."""
    levels = cfg["acmg"]["levels"]
    refusal_token = cfg["acmg"]["refusal_token"].lower()
    lang = lang or cfg.get("lang", "en")
    n_calls = 0
    last_answer = ""

    for g in levels:
        ctx = _format_context(g, C, S, D)
        if not ctx.strip():
            continue
        messages = _build_acmg_messages(g, ctx, question, cfg=cfg, lang=lang)
        raw_response = backend.chat(messages)
        n_calls += 1
        last_answer = _extract_answer_from_response(raw_response)

        if last_answer and refusal_token not in last_answer.lower():
            return last_answer, g, n_calls

    return last_answer, "default", n_calls



