"""Integration phase (C): lọc triple + sinh next-hop query bằng K_D."""

import ast
import difflib
import importlib.util
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROMPT_PATH = REPO_ROOT / "prompts" / "integration.txt"
DEFAULT_VN_PROMPT_MODULE = REPO_ROOT / "prompts" / "prompts_vn.py"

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

# Hỗ trợ cả hai định dạng:
# - EN: [[ ## thought ## ]]\n<nội dung>
# - VN (prompts_vn.py): [[ ## thought ## ]]: <nội dung cùng dòng hoặc dòng dưới>
_SECTION_RE = re.compile(r"^\[\[\s*##\s*(\w+)\s*##\s*\]\]\s*:?\s*(.*)$")


def _format_facts(triples):
    """Chuyển list triple [[s, r, o], ...] thành chuỗi JSON chuẩn {"fact": [...]}."""
    clean = [list(t) for t in (triples or [])]
    return json.dumps({"fact": clean}, ensure_ascii=False)


def _format_history_text(history):
    """Định dạng lịch sử H_<t thành chuỗi cho placeholder {historical_context} của PROMPT_INTEGRATION_VN."""
    if not history:
        return "Không có (bước đầu tiên)."
    blocks = []
    for step in history:
        t = step.get("t", "")
        facts_in = _format_facts(step.get("candidates", []))
        thought = step.get("thought") or ""
        facts_out = _format_facts(step.get("core_triples", []))
        next_q = step.get("next_query") or "<no question>"
        blocks.append(
            f"Bước {t}:\n"
            f"[[ ## fact_before_filter ## ]]: {facts_in}\n"
            f"[[ ## thought ## ]]: {thought}\n"
            f"[[ ## fact_after_filter ## ]]: {facts_out}\n"
            f"[[ ## question ## ]]: {next_q}"
        )
    return "\n\n".join(blocks)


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


def _is_vn_template(prompt_text):
    """Nhận diện template kiểu PROMPT_INTEGRATION_VN (có sẵn placeholder đầu vào)."""
    return (
        "{query}" in prompt_text
        and "{fact_before_filter}" in prompt_text
        and "{historical_context}" in prompt_text
    )


def build(system_prompt, question, candidates_t, history=None):
    """
    Xây dựng danh sách `messages` cho pha Integration (tương ứng Công thức 1 & 2).

    Hỗ trợ đồng thời:
    - Bản EN (multi-turn messages với system prompt Hình 11).
    - Bản VN (PROMPT_INTEGRATION_VN trong prompts/prompts_vn.py với placeholder
      {query}, {fact_before_filter}, {historical_context}).
    """
    history = history or []

    if _is_vn_template(system_prompt):
        facts_str = _format_facts(candidates_t)
        hist_str = _format_history_text(history)
        # Dùng replace đích danh ở phần "Đầu vào bước thứ i:" để không đụng {"fact": []} trong ví dụ
        filled = (
            system_prompt
            .replace("[[ ## Original Query ## ]]: {query}", f"[[ ## Original Query ## ]]: {question}")
            .replace("[[ ## fact_before_filter ## ]]: {fact_before_filter}", f"[[ ## fact_before_filter ## ]]: {facts_str}")
            .replace("[[ ## historical_context ## ]]: {historical_context}", f"[[ ## historical_context ## ]]: {hist_str}")
        )
        return [
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý phân tích văn bản pháp lý Việt Nam. "
                    "LUÔN trả lời 100% bằng tiếng Việt, tuyệt đối KHÔNG dùng tiếng Trung hay bất kỳ ngôn ngữ khác. "
                    "Phần [[ ## thought ## ]] viết thật ngắn gọn (tối đa 3 câu), KHÔNG liệt kê lại từng dữ kiện. "
                    "Luôn xuất đủ cả 3 mục: [[ ## thought ## ]], [[ ## fact_after_filter ## ]], [[ ## question ## ]]."
                ),
            },
            {"role": "user", "content": filled},
        ]

    messages = [{"role": "system", "content": system_prompt}]

    if not history:
        messages.append({
            "role": "user",
            "content": INPUT_START_TPL.format(
                question=question,
                fact_before_filter=_format_facts(candidates_t),
            ),
        })
        return messages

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


def load_prompt(path=None, lang="en"):
    """Đọc prompt Integration theo ngôn ngữ (`vi`/`vn` dùng prompts/prompts_vn.py, `en` dùng prompts/integration.txt)."""
    if path is not None:
        target = Path(path)
        if not target.is_absolute() and not target.exists():
            target = REPO_ROOT / target
        if target.suffix == ".py":
            prompts_vn = _load_prompts_vn(target)
            if prompts_vn and "integration" in prompts_vn:
                return prompts_vn["integration"].strip()
        return target.read_text(encoding="utf-8").strip()

    if str(lang).lower() in ("vi", "vn"):
        prompts_vn = _load_prompts_vn()
        if prompts_vn and "integration" in prompts_vn:
            return prompts_vn["integration"].strip()

    return DEFAULT_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _parse_fact_list(raw_text):
    """Parse JSON hoặc Python literal cho trường fact_after_filter.

    Trả về danh sách các phần tử có thể là:
    - list 3 chuỗi [s, r, o] (chuẩn triple), hoặc
    - chuỗi str (trường hợp model VN làm theo ví dụ trong prompts_vn.py) để _align_to_candidates khớp về triple gốc.
    """
    cleaned = raw_text.strip()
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

    parsed = []
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            parsed.append([str(x).strip() for x in item])
        elif isinstance(item, str) and item.strip():
            parsed.append(item.strip())
    return parsed


def _align_to_candidates(parsed_items, candidates):
    """Khớp triple/fact model sinh ra về đúng triple gốc trong `candidates` để giữ provenance."""
    if not parsed_items:
        return []
    if not candidates:
        return [t for t in parsed_items if isinstance(t, list) and len(t) == 3]

    exact_map = {tuple(t): list(t) for t in candidates}
    lower_map = {tuple(str(x).strip().lower() for x in t): list(t) for t in candidates}
    pipe_map = {" | ".join(str(x).strip().lower() for x in t): list(t) for t in candidates}
    space_map = {" ".join(str(x).strip().lower() for x in t): list(t) for t in candidates}
    pipe_strs = list(pipe_map.keys())
    space_strs = list(space_map.keys())

    aligned = []
    seen = set()
    for item in parsed_items:
        matched = None
        if isinstance(item, list) and len(item) == 3:
            matched = exact_map.get(tuple(item))
            if matched is None:
                matched = lower_map.get(tuple(str(x).strip().lower() for x in item))
            if matched is None:
                q_pipe = " | ".join(str(x).strip().lower() for x in item)
                close = difflib.get_close_matches(q_pipe, pipe_strs, n=1, cutoff=0.80)
                matched = pipe_map[close[0]] if close else list(item)
        elif isinstance(item, str):
            q_space = item.strip().lower()
            close = difflib.get_close_matches(q_space, space_strs, n=1, cutoff=0.60)
            if close:
                matched = space_map[close[0]]

        if matched is not None:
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
            inline_val = m.group(2).strip()
            current_lines = [inline_val] if inline_val else []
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
            if q and "no question" not in q.lower():
                next_query = q
            else:
                next_query = None

    core_triples = _align_to_candidates(core_triples, candidates)
    return thought, core_triples, next_query


def integrate(backend, question, candidates_t1, history=None, prompt_path=None, lang="en"):
    """Trả về (thought, core_triples, next_query). next_query=None khi model xuất <no question>."""
    instructions = load_prompt(path=prompt_path, lang=lang)
    prompt = build(instructions, question, candidates_t1, history)
    response = backend.chat(prompt, max_new_tokens=512)
    return parse_response(response, candidates=candidates_t1)


