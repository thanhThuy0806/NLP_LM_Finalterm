"""Integration phase (C): lọc triple + sinh next-hop query bằng K_D."""

import ast
import difflib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROMPT_PATH = REPO_ROOT / "prompts" / "integration.txt"

INPUT_START_TPL = (
    "[[ ## query ## ]]\n{question}\n\n"
    "[[ ## fact_before_filter ## ]]\n{fact_before_filter}"
)
INPUT_NEXT_TPL = "[[ ## fact_before_filter ## ]]\n{fact_before_filter}"
OUTPUT_TPL = (
    "[[ ## thought ## ]]\n{thought}\n\n"
    "[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n"
    "[[ ## question ## ]]\n{question}"
)

_SECTION_RE = re.compile(r"\[\[\s*##\s*(\w+)\s*##\s*\]\]")


def _format_facts(triples):
    """Chuyển list triple [[s, r, o], ...] thành chuỗi JSON chuẩn {"fact": [...]}."""
    clean = [list(t) for t in (triples or [])]
    return json.dumps({"fact": clean}, ensure_ascii=False)


def build(system_prompt, question, candidates_t, history=None):
    """
    Xây dựng danh sách `messages` cho pha Integration (tương ứng Công thức 1 & 2).
    Args:
        system_prompt (str): Prompt hướng dẫn I (EN hoặc VN).
        question (str): Câu hỏi gốc x (luôn giữ ở lượt đầu tiên).
        candidates_t (list): Tập triple ứng viên ở vòng hiện tại (T_hat_t).
        history (list[dict] | None): Lịch sử các vòng trước, mỗi phần tử dạng:
            {
                "candidates": list,       # T_hat_i đã đưa vào ở vòng i
                "thought": str,           # r_i
                "core_triples": list,     # T_tilde_i
                "next_query": str | None, # a_{i+1}
            }
    Returns:
        list[dict]: Danh sách messages truyền thẳng vào backend.chat(messages).
    """
    history = history or []
    messages = [{"role": "system", "content": system_prompt}]

    if not history:
        # t = 1: gửi câu hỏi gốc x + candidates_t
        messages.append({
            "role": "user",
            "content": INPUT_START_TPL.format(
                question=question,
                fact_before_filter=_format_facts(candidates_t),
            ),
        })
        return messages

    # t > 1: dựng lại lịch sử H_<t thành các cặp user/assistant
    for idx, step in enumerate(history):
        facts_in = _format_facts(step["candidates"])
        if idx == 0:
            user_content = INPUT_START_TPL.format(
                question=question,
                fact_before_filter=facts_in,
            )
        else:
            user_content = INPUT_NEXT_TPL.format(fact_before_filter=facts_in)

        assistant_content = OUTPUT_TPL.format(
            thought=step["thought"] or "",
            fact_after_filter=_format_facts(step["core_triples"]),
            question=step["next_query"] or "<no question>",
        )
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})

    messages.append({
        "role": "user",
        "content": INPUT_NEXT_TPL.format(
            fact_before_filter=_format_facts(candidates_t),
        ),
    })
    return messages


def load_prompt(path=None):
    target = Path(path) if path is not None else DEFAULT_PROMPT_PATH
    if not target.is_absolute() and not target.exists():
        target = REPO_ROOT / target
    return target.read_text(encoding="utf-8").strip()


def _parse_fact_list(raw_text):
    """Parse JSON hoặc Python literal cho trường fact_after_filter."""
    cleaned = raw_text.strip()
    # Bỏ markdown code fence nếu model bọc trong ```json ... ```
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    data = None
    for parser in (json.loads, ast.literal_eval):
        try:
            data = parser(cleaned)
            break
        except Exception:
            continue

    if data is None:
        # Thử trích đoạn {...} đầu tiên
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            for parser in (json.loads, ast.literal_eval):
                try:
                    data = parser(m.group(0))
                    break
                except Exception:
                    continue

    if isinstance(data, dict):
        items = data.get("fact", [])
    elif isinstance(data, list):
        items = data
    else:
        return []

    triples = []
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            triples.append([str(x).strip() for x in item])
    return triples


def _align_to_candidates(parsed_triples, candidates):
    """Khớp triple model sinh ra về đúng triple gốc trong `candidates` để giữ provenance."""
    if not candidates or not parsed_triples:
        return parsed_triples

    exact_map = {tuple(t): list(t) for t in candidates}
    lower_map = {tuple(str(x).strip().lower() for x in t): list(t) for t in candidates}
    str_to_cand = {" | ".join(str(x).strip().lower() for x in t): list(t) for t in candidates}
    cand_strs = list(str_to_cand.keys())

    aligned = []
    seen = set()
    for t in parsed_triples:
        key = tuple(t)
        matched = exact_map.get(key)
        if matched is None:
            lkey = tuple(str(x).strip().lower() for x in t)
            matched = lower_map.get(lkey)
        if matched is None:
            query_str = " | ".join(str(x).strip().lower() for x in t)
            close = difflib.get_close_matches(query_str, cand_strs, n=1, cutoff=0.85)
            matched = str_to_cand[close[0]] if close else list(t)

        mkey = tuple(matched)
        if mkey not in seen:
            seen.add(mkey)
            aligned.append(matched)
    return aligned


def parse_response(response, candidates=None):
    """Tách (thought, core_triples, next_query) từ chuỗi trả về của LLM."""
    sections = []
    current_key = None
    current_lines = []

    for line in (response or "").splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            if current_key is not None:
                sections.append((current_key, "\n".join(current_lines).strip()))
            current_key = m.group(1).strip().lower()
            current_lines = []
        else:
            current_lines.append(line)

    if current_key is not None:
        sections.append((current_key, "\n".join(current_lines).strip()))

    thought = ""
    core_triples = []
    next_query = None

    for key, value in sections:
        if key == "thought":
            thought = value
        elif key == "fact_after_filter":
            core_triples = _parse_fact_list(value)
        elif key == "question":
            q = value.splitlines()[0].strip() if value else ""
            if q and q.lower() != "<no question>":
                next_query = q
            else:
                next_query = None

    if candidates:
        core_triples = _align_to_candidates(core_triples, candidates)

    return thought, core_triples, next_query


def integrate(backend, question, candidates_t1, history=None, prompt_path=None):
    """Trả về (thought, core_triples, next_query). next_query=None khi model xuất <no question>."""
    instructions = load_prompt(prompt_path)
    prompt = build(instructions, question, candidates_t1, history)
    response = backend.chat(prompt)
    return parse_response(response, candidates=candidates_t1)

