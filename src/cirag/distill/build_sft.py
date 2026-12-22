"""
[Task D5] Lọc quỹ đạo Teacher (Rejection Sampling) & Dựng dataset SFT chuẩn CIRAG.
==================================================================================
Đầu vào:
  - outputs/trajectories/teacher_trajectories.jsonl (từ Task D4)
  - (Tùy chọn) prompts/integration.txt & prompts/prompts_vn.py

Đầu ra (trong --out_dir, mặc định outputs/sft/):
  - sft_train.jsonl            : ChatML `messages` (tương thích trực tiếp D6 train_qlora.py)
  - sft_sharegpt.jsonl         : ShareGPT `conversations` (from: system/human/gpt)
  - sft_alpaca.jsonl           : Alpaca `instruction` / `input` / `output` (theo từng bước)
  - rejected_trajectories.jsonl: Các quỹ đạo bị loại kèm mã lý do (phục vụ error analysis/báo cáo)
  - sft_filter_report.json     : Thống kê lọc chi tiết EN/VI để điền vào docs/03_qlora_plan.md

Cơ chế lọc Rejection Sampling (bám docs/03_qlora_plan.md + mở rộng chống lặp):
  1. Sai format / lỗi parse 3 thẻ `[[ ## thought ## ]]`, `[[ ## fact_after_filter ## ]]`, `[[ ## question ## ]]`,
     hoặc JSON `{"fact": [[s, r, o], ...]}` không hợp lệ, hoặc `thought` quá ngắn / rỗng.
  2. Mọi bước đều lọc ra `{"fact": []}` (tránh dạy Student hành vi xóa trắng triple bắc cầu).
  3. Lặp vô hạn: lặp lại y hệt hoặc gần trùng `next_query` (Jaccard >= 0.85), câu hỏi phụ lặp lại
     câu hỏi gốc ở bước >= 2 (Jaccard >= 0.90), câu hỏi phụ dài bất thường (> 300 ký tự),
     hoặc lặp câu trong `thought`.
  4. Điều kiện dừng:
     - `--stop_policy clean_or_max` (mặc định, khớp docs/03_qlora_plan.md): kết thúc bằng `<no question>`
       HOẶC đạt tối đa L=4 bước mà không bị lặp vô hạn.
     - `--stop_policy strict`: bắt buộc bước cuối có `<no question>`.
  5. Chất lượng đáp án:
     - Loại câu trả lời từ chối ("cannot answer", "does not contain", "không có thông tin", ...).
     - EN (2WikiMQA): `em >= 1.0` hoặc `f1 >= --en_f1_min` (mặc định 0.60).
     - VI (ViHERMES): `f1 >= --vi_f1_min` (mặc định 0.30).
     - Tùy chọn `--use_judge`: chạy LLM-as-a-Judge (Qwen2.5 4-bit) trên dải VI giáp biên
       `[--vi_judge_min, --vi_f1_min)` để cứu thêm các mẫu trả lời đúng ngữ nghĩa (`score = 1`).

Ví dụ chạy:
  # 1. Test nhanh trên dữ liệu giả (check checklist mục 10 của 03_qlora_plan.md):
  python src/cirag/distill/build_sft.py --make_dummy --out_dir outputs/sft_dummy --verify_mask

  # 2. Chỉ thống kê nhanh (không xuất file):
  python src/cirag/distill/build_sft.py --input teacher_trajectories.jsonl --analyze_only

  # 3. Lọc nhanh CPU (EN: EM=1 hoặc F1>=0.6; VI: F1>=0.30):
  python src/cirag/distill/build_sft.py \
      --input teacher_trajectories.jsonl \
      --out_dir outputs/sft \
      --vi_f1_min 0.30

  # 4. Kết hợp F1>=0.40 + LLM-as-a-Judge cứu dải giáp biên [0.15, 0.40) (khuyến nghị cho báo cáo):
  python src/cirag/distill/build_sft.py \
      --input teacher_trajectories.jsonl \
      --out_dir outputs/sft \
      --vi_f1_min 0.40 \
      --use_judge --vi_judge_min 0.15 \
      --judge_model Qwen/Qwen2.5-14B-Instruct \
      --judge_cache outputs/sft/judge_scores_vi.jsonl
"""

import argparse
import ast
import importlib.util
import json
import os
import random
import re
import string
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ==============================================================================
# 1. HẰNG SỐ & PROMPT DỰ PHÒNG (KHỚP 100% VỚI integration.py Ở D4)
# ==============================================================================

_SECTION_RE = re.compile(r"^\[\[\s*##\s*(\w+)\s*##\s*\]\]\s*:?\s*(.*)$")

INPUT_START_TPL_EN = (
    "[[ ## query ## ]]\n{question}\n\n"
    "[[ ## fact_before_filter ## ]]\n{fact_before_filter}"
)
INPUT_NEXT_TPL_EN = "[[ ## fact_before_filter ## ]]\n{fact_before_filter}"
OUTPUT_TPL_EN = (
    "[[ ## thought ## ]]\n{thought}\n\n"
    "[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n"
    "[[ ## question ## ]]\n{question}"
)

DEFAULT_PROMPT_EN = r"""Your task is to iteratively collect and filter knowledge triples to answer a multi-hop query until enough facts are gathered.

In each turn, you receive:
- [[ ## query ## ]] (in the first turn): the original multi-hop question.
- [[ ## fact_before_filter ## ]]: a JSON object {"fact": [[subject, relation, object], ...]} containing candidate triples retrieved in the current step.

You MUST respond using the EXACT three sections below:
[[ ## thought ## ]]
Analyze the candidate triples based on the original query and previous steps. Identify which triples are useful (including intermediate/bridge triples that connect entities to the query, even if they do not directly contain the final answer). Decide whether the collected facts are sufficient to answer the original query; if not, explain what information is still missing.

[[ ## fact_after_filter ## ]]
Return a valid JSON object {"fact": [[subject, relation, object], ...]} containing ONLY the useful triples copied verbatim from [[ ## fact_before_filter ## ]]. If none are useful, return {"fact": []}.

[[ ## question ## ]]
Propose a concise next-hop sub-question to retrieve the missing information. If the collected facts across all steps are already sufficient to answer the original query, output exactly: <no question>

Example (Step 1):
[[ ## query ## ]]
Which film has the director who is older, God's Gift to Women or Aldri Annet Enn Bråk?

[[ ## fact_before_filter ## ]]
{"fact": [["God's Gift to Women", "directed by", "Michael Curtiz"], ["Aldri annet enn bråk", "directed by", "Edith Carlmar"], ["God's Gift to Women", "genre", "comedy film"]]}

[[ ## thought ## ]]
The first two triples identify the directors of both films: Michael Curtiz and Edith Carlmar. These are essential bridge facts and must be kept. The genre triple is irrelevant. To determine who is older, we still need the birth dates of Michael Curtiz and Edith Carlmar.

[[ ## fact_after_filter ## ]]
{"fact": [["God's Gift to Women", "directed by", "Michael Curtiz"], ["Aldri annet enn bråk", "directed by", "Edith Carlmar"]]}

[[ ## question ## ]]
When were Michael Curtiz and Edith Carlmar born?

Example (Step 2):
[[ ## fact_before_filter ## ]]
{"fact": [["Michael Curtiz", "born on", "December 24, 1886"], ["Edith Carlmar", "born on", "November 15, 1911"], ["Michael Curtiz", "nationality", "Hungarian"]]}

[[ ## thought ## ]]
We now have the birth dates of both directors: Michael Curtiz (1886) and Edith Carlmar (1911). Combining this with Step 1, we have enough facts to answer the original query.

[[ ## fact_after_filter ## ]]
{"fact": [["Michael Curtiz", "born on", "December 24, 1886"], ["Edith Carlmar", "born on", "November 15, 1911"]]}

[[ ## question ## ]]
<no question>""".strip()

DEFAULT_PROMPT_VN = (
    'Nhiệm vụ của bạn là lặp qua các bước thu thập và lọc bộ ba dữ kiện (triples) để giải quyết câu hỏi nhiều bước tiếng Việt cho đến khi đủ thông tin.\n\n'
    'Trong mỗi bước:\n'
    '- [[ ## fact_before_filter ## ]]: đối tượng JSON {"fact": [["chủ thể", "quan hệ", "tân ngữ"], ...]} chứa các bộ ba ứng viên vừa truy hồi được.\n'
    '- [[ ## thought ## ]]: chỉ dựa vào dữ kiện đã có và lịch sử các bước trước, phân tích bộ ba nào hữu ích (BẮT BUỘC giữ lại cả các bộ ba bắc cầu/trung gian dù chưa chứa đáp án cuối). Xác định xem đã đủ thông tin trả lời câu hỏi gốc chưa; nếu chưa, nêu rõ thông tin còn thiếu.\n'
    '- [[ ## fact_after_filter ## ]]: trả về JSON hợp lệ {"fact": [["chủ thể", "quan hệ", "tân ngữ"], ...]} chứa ĐÚNG các bộ ba hữu ích sao chép nguyên văn từ [[ ## fact_before_filter ## ]], KHÔNG tự ý viết lại thành câu văn. Nếu không có bộ ba nào liên quan, trả về {"fact": []}.\n'
    '- [[ ## question ## ]]: đặt 1 câu hỏi phụ ngắn gọn để tìm thông tin còn thiếu ở bước tiếp theo. Nếu thông tin tích lũy đã đủ để trả lời câu hỏi gốc, xuất chính xác: <no question>\n\n'
    'Ví dụ (Bước 1 - chưa đủ thông tin, cần giữ bộ ba bắc cầu):\n'
    '[[ ## Original Query ## ]]: Sinh viên thuộc diện cảnh báo học vụ mức 2 có được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?\n'
    '[[ ## fact_before_filter ## ]]: {"fact": [["sinh viên có điểm trung bình học kỳ dưới 1,00", "bị xử lý", "cảnh báo học vụ"], ["sinh viên bị cảnh báo học vụ mức 2", "thuộc nhóm", "hạn chế khối lượng học tập"], ["điểm rèn luyện", "được đánh giá", "cuối học kỳ"]]}\n'
    '[[ ## historical_context ## ]]: Không có (bước đầu tiên).\n'
    '[[ ## thought ## ]]: Bộ ba thứ hai cho biết sinh viên bị cảnh báo học vụ mức 2 thuộc nhóm hạn chế khối lượng học tập. Đây là bộ ba bắc cầu quan trọng cần giữ lại. Tuy nhiên, chưa có thông tin về số tín chỉ tối đa của nhóm hạn chế khối lượng học tập.\n'
    '[[ ## fact_after_filter ## ]]: {"fact": [["sinh viên bị cảnh báo học vụ mức 2", "thuộc nhóm", "hạn chế khối lượng học tập"]]}\n'
    '[[ ## question ## ]]: Nhóm hạn chế khối lượng học tập được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?\n\n'
    'Ví dụ (Bước 2 - đã đủ thông tin):\n'
    '[[ ## Original Query ## ]]: Sinh viên thuộc diện cảnh báo học vụ mức 2 có được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?\n'
    '[[ ## fact_before_filter ## ]]: {"fact": [["nhóm hạn chế khối lượng học tập", "được đăng ký tối đa", "14 tín chỉ mỗi học kỳ"], ["phòng đào tạo", "phụ trách", "xếp lịch thi"]]}\n'
    '[[ ## historical_context ## ]]: Bước 1 đã xác định sinh viên bị cảnh báo học vụ mức 2 thuộc nhóm hạn chế khối lượng học tập.\n'
    '[[ ## thought ## ]]: Bộ ba đầu tiên cho biết nhóm hạn chế khối lượng học tập được đăng ký tối đa 14 tín chỉ mỗi học kỳ. Kết hợp với Bước 1, đã đủ thông tin trả lời câu hỏi gốc.\n'
    '[[ ## fact_after_filter ## ]]: {"fact": [["nhóm hạn chế khối lượng học tập", "được đăng ký tối đa", "14 tín chỉ mỗi học kỳ"]]}\n'
    '[[ ## question ## ]]: <no question>\n\n'
    'Đầu vào bước thứ i:\n'
    '[[ ## Original Query ## ]]: {query}\n'
    '[[ ## fact_before_filter ## ]]: {fact_before_filter}\n'
    '[[ ## historical_context ## ]]: {historical_context}\n\n'
    'Đầu ra bước thứ i:\n'
    '[[ ## thought ## ]]:\n'
    '[[ ## fact_after_filter ## ]]:\n'
    '[[ ## question ## ]]:'
)

REFUSAL_PATTERNS_EN = [
    "does not contain any information",
    "do not contain enough information",
    "cannot answer",
    "can't answer",
    "no information provided",
    "not mentioned in the",
    "context provided does not",
    "unable to answer",
]

REFUSAL_PATTERNS_VI = [
    "không có thông tin",
    "không chứa thông tin",
    "không tìm thấy thông tin",
    "không thể trả lời",
    "không đủ thông tin",
    "chưa có thông tin",
]


# ==============================================================================
# 2. TIỆN ÍCH ĐỌC/GHI & CHUẨN HÓA VĂN BẢN
# ==============================================================================

def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _norm_for_cmp(text: str) -> str:
    s = _nfc(text).lower()
    punct = string.punctuation + "“”‘’…–—?"
    s = s.translate(str.maketrans({c: " " for c in punct}))
    return " ".join(s.split())


def _jaccard(a: str, b: str) -> float:
    ta = set(_norm_for_cmp(a).split())
    tb = set(_norm_for_cmp(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _format_facts(triples: Any) -> str:
    clean = [list(t) for t in (triples or [])]
    return json.dumps({"fact": clean}, ensure_ascii=False)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def load_prompts(repo_root: Optional[Path] = None) -> Tuple[str, str, Dict[str, str]]:
    """Nạp prompt EN/VN từ repo nếu hợp lệ (không phải stub TODO); ngược lại dùng bản chuẩn D4."""
    sources = {"en": "builtin_2hop_en", "vi": "builtin_2hop_vn"}
    en_prompt = DEFAULT_PROMPT_EN
    vn_prompt = DEFAULT_PROMPT_VN

    roots = [repo_root] if repo_root else []
    roots.extend([Path("."), Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path(".")])

    for root in roots:
        if not root:
            continue
        p_en = root / "prompts" / "integration.txt"
        if p_en.exists():
            txt = p_en.read_text(encoding="utf-8").strip()
            if len(txt) > 200 and not txt.startswith("# TODO"):
                en_prompt = txt
                sources["en"] = str(p_en)
                break

    for root in roots:
        if not root:
            continue
        p_vn = root / "prompts" / "prompts_vn.py"
        if p_vn.exists():
            try:
                spec = importlib.util.spec_from_file_location("cirag_prompts_vn_d5", p_vn)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    pdict = getattr(mod, "PROMPTS_VN", {}) or {}
                    cand = (pdict.get("integration") or getattr(mod, "PROMPT_INTEGRATION_VN", "")).strip()
                    if (
                        "{query}" in cand
                        and "{fact_before_filter}" in cand
                        and "{historical_context}" in cand
                        and '[["' in cand
                    ):
                        vn_prompt = cand
                        sources["vi"] = str(p_vn)
                        break
            except Exception:
                pass

    return en_prompt, vn_prompt, sources


# ==============================================================================
# 3. KIỂM TRA CHẤT LƯỢNG (REJECTION SAMPLING — TASK D5)
# ==============================================================================

def _parse_teacher_output(raw: str) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Tách 3 section chuẩn; trả về (sections_dict, error_reason)."""
    found: Dict[str, str] = {}
    cur_key: Optional[str] = None
    cur_lines: List[str] = []

    for line in (raw or "").splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            if cur_key is not None:
                found[cur_key] = "\n".join(cur_lines).strip()
            cur_key = m.group(1).strip().lower()
            inline = m.group(2).strip()
            cur_lines = [inline] if inline else []
        else:
            if cur_key is not None:
                cur_lines.append(line)

    if cur_key is not None:
        found[cur_key] = "\n".join(cur_lines).strip()

    for req in ("thought", "fact_after_filter", "question"):
        if req not in found:
            return None, f"missing_tag_{req}"
    return found, None


def _validate_fact_json(raw_fact: str) -> Tuple[Optional[List[List[str]]], Optional[str]]:
    cleaned = raw_fact.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    data = None
    for parser in (json.loads, ast.literal_eval):
        try:
            data = parser(cleaned)
            break
        except Exception:
            continue

    if data is None or not isinstance(data, dict) or "fact" not in data:
        return None, "invalid_fact_json"
    if not isinstance(data["fact"], list):
        return None, "fact_not_list"

    triples = []
    for item in data["fact"]:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return None, "fact_item_not_triple"
        triple = [_nfc(str(x)) for x in item]
        if any(not x for x in triple):
            return None, "fact_empty_element"
        triples.append(triple)
    return triples, None


def _has_text_repetition(text: str) -> bool:
    """Phát hiện lỗi lặp câu / lặp n-gram vô hạn trong `thought`."""
    sents = [s.strip().lower() for s in re.split(r"[.!?\n]+", text) if len(s.strip()) >= 20]
    if len(sents) >= 4:
        counts = Counter(sents)
        if max(counts.values()) >= 3:
            return True

    toks = _norm_for_cmp(text).split()
    if len(toks) >= 40:
        ngrams = [tuple(toks[i : i + 6]) for i in range(len(toks) - 5)]
        if ngrams and (len(set(ngrams)) / len(ngrams)) < 0.45:
            return True
    return False


def _is_refusal(pred: str, lang: str, golds: List[str]) -> bool:
    p_low = _nfc(pred).lower()
    if not p_low:
        return True
    g_low = " ".join(_nfc(g).lower() for g in golds)
    # Nếu đáp án vàng bản thân là unanswerable thì không coi là từ chối sai
    if "unanswerable" in g_low or "không có thông tin" in g_low:
        return False
    pats = REFUSAL_PATTERNS_EN if lang == "en" else REFUSAL_PATTERNS_VI
    return any(pat in p_low for pat in pats)


def check_trajectory_structure(
    row: Dict[str, Any],
    max_steps: int = 4,
    stop_policy: str = "clean_or_max",
    min_thought_chars: int = 10,
    max_subq_chars: int = 300,
    query_loop_jaccard: float = 0.85,
    allow_all_empty_core: bool = False,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Kiểm tra cấu trúc, định dạng, lặp vô hạn và điều kiện dừng (không xét điểm EM/F1).
    Trả về (ok, reason, meta).
    """
    steps = row.get("steps") or []
    question = _nfc(row.get("question", ""))
    meta: Dict[str, Any] = {"has_clean_stop": False, "num_steps": len(steps), "non_empty_core_steps": 0}

    if not steps or len(steps) > max_steps:
        return False, "bad_num_steps", meta

    prev_subqs: List[str] = []
    non_empty_core_steps = 0

    for idx, st in enumerate(steps):
        raw_out = st.get("teacher_output", "")
        sections, err = _parse_teacher_output(raw_out)
        if err:
            return False, f"bad_format:{err}", meta

        thought = sections["thought"]
        if len(thought) < min_thought_chars:
            return False, "empty_or_short_thought", meta
        if _has_text_repetition(thought):
            return False, "thought_loop", meta

        triples, ferr = _validate_fact_json(sections["fact_after_filter"])
        if ferr:
            return False, f"bad_format:{ferr}", meta
        if triples:
            non_empty_core_steps += 1

        q_line = sections["question"].splitlines()[0].strip() if sections["question"] else ""
        is_stop = q_line.lower() == "<no question>"
        if idx < len(steps) - 1 and is_stop:
            return False, "stop_before_last_step", meta

        if not is_stop:
            if "<no question>" in q_line.lower():
                return False, "malformed_stop_tag", meta
            if not q_line or len(q_line) > max_subq_chars:
                return False, "bad_subquery_length", meta
            # Kiểm tra lặp câu hỏi phụ với các bước trước
            for pq in prev_subqs:
                if _norm_for_cmp(q_line) == _norm_for_cmp(pq) or _jaccard(q_line, pq) >= query_loop_jaccard:
                    return False, "query_loop_repeated", meta
            # Kiểm tra lặp nguyên câu hỏi gốc (bước 1: >=0.95, bước >=2: >=0.90)
            orig_thr = 0.95 if idx == 0 else 0.90
            if _jaccard(q_line, question) >= orig_thr:
                return False, "query_loop_original", meta
            prev_subqs.append(q_line)

        if idx == len(steps) - 1:
            meta["has_clean_stop"] = is_stop

    meta["non_empty_core_steps"] = non_empty_core_steps

    if not allow_all_empty_core and non_empty_core_steps == 0:
        return False, "all_empty_core_triples", meta

    if stop_policy == "strict" and not meta["has_clean_stop"]:
        return False, "no_clean_stop_tag", meta
    if stop_policy == "clean_or_max" and not meta["has_clean_stop"] and len(steps) < max_steps:
        return False, "incomplete_stop", meta

    return True, "ok", meta


# ==============================================================================
# 4. LLM-AS-A-JUDGE CHO VI (CỨU CÁC MẪU ĐÁP ÁN DÀI ĐÚNG NGỮ NGHĨA, F1 THẤP)
# ==============================================================================

JUDGE_PROMPT_VI = """Bạn là giám khảo chấm độ chính xác câu trả lời tiếng Việt cho hệ thống hỏi đáp quy chế.
So sánh "Câu trả lời dự đoán" với "Đáp án chuẩn" dựa trên "Câu hỏi".

Quy tắc chấm (chỉ trả về 1 hoặc 0):
- Trả về 1 nếu câu trả lời dự đoán chứa ĐÚNG và ĐỦ ý cốt lõi của đáp án chuẩn (có thể diễn đạt khác hoặc ngắn/dài hơn một chút, nhưng không sai số liệu, không thiếu điều kiện/ngoại lệ quan trọng, không mâu thuẫn).
- Trả về 0 nếu sai số liệu/đối tượng, trả lời lạc đề, thiếu ý chính quan trọng, hoặc nói không có thông tin.

Câu hỏi: {question}
Đáp án chuẩn: {gold}
Câu trả lời dự đoán: {pred}

Chỉ xuất duy nhất 1 dòng theo định dạng:
Score: 1
hoặc
Score: 0"""


def load_judge_cache(cache_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if not cache_path or not os.path.exists(cache_path):
        return cache
    for r in load_jsonl(cache_path):
        if "id" in r and "score" in r:
            cache[r["id"]] = r
    return cache


def parse_judge_score(raw: str) -> int:
    text = (raw or "").strip()
    m = re.search(r"score\s*:\s*([01])", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.match(r"^\s*([01])\b", text)
    if m2:
        return int(m2.group(1))
    return 0


def run_vi_judge(
    candidates: List[Dict[str, Any]],
    judge_model: str,
    cache_path: Optional[str],
    device_map: str = "auto",
    max_candidates: Optional[int] = None,
) -> Dict[str, int]:
    """Chấm các câu VI giáp biên bằng LLM-as-a-Judge (hỗ trợ cache & resume)."""
    cache = load_judge_cache(cache_path)
    scores: Dict[str, int] = {qid: int(v["score"]) for qid, v in cache.items()}

    to_score = [r for r in candidates if r["id"] not in scores]
    if max_candidates is not None:
        to_score = to_score[:max_candidates]

    print(f"[JUDGE] Tổng ứng viên VI giáp biên: {len(candidates)} | Đã có cache: {len(candidates) - len(to_score)} | Cần chấm mới: {len(to_score)}")
    if not to_score:
        return scores

    # Nạp HFBackend từ repo nếu có; nếu chạy độc lập thì tự nạp transformers 4-bit NF4
    backend = None
    for cand_root in [Path("."), Path("nlp_lm_finalterm"), Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path(".")]:
        src_dir = str(cand_root / "src")
        if (cand_root / "src" / "cirag" / "llm" / "backend.py").exists() and src_dir not in sys.path:
            sys.path.insert(0, src_dir)
    try:
        from cirag.llm.backend import HFBackend
        print(f"[JUDGE] Đang nạp model Judge qua HFBackend: {judge_model} (4-bit NF4, device_map={device_map})...")
        backend = HFBackend(model_id=judge_model, device_map=device_map)
    except Exception:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"[JUDGE] Chế độ độc lập — đang nạp Judge: {judge_model} (4-bit NF4, device_map={device_map})...")
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tok = AutoTokenizer.from_pretrained(judge_model)
        mdl = AutoModelForCausalLM.from_pretrained(
            judge_model, quantization_config=bnb, device_map=device_map, torch_dtype=torch.float16
        )
        mdl.eval()

        class _StandaloneJudge:
            @torch.no_grad()
            def chat(self, messages, max_new_tokens=32):
                txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                ids = tok(txt, return_tensors="pt").to(mdl.device)
                out = mdl.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
                return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

        backend = _StandaloneJudge()

    for idx, r in enumerate(to_score, start=1):
        gold_str = " | ".join(r.get("answers") or [])
        prompt = JUDGE_PROMPT_VI.format(
            question=_nfc(r.get("question", "")),
            gold=_nfc(gold_str),
            pred=_nfc(r.get("pred", "")),
        )
        raw = backend.chat([{"role": "user", "content": prompt}], max_new_tokens=32)
        sc = parse_judge_score(raw)
        scores[r["id"]] = sc
        if cache_path:
            append_jsonl(cache_path, {
                "id": r["id"],
                "f1": r.get("f1", 0.0),
                "score": sc,
                "raw": raw.strip()[:120],
            })
        if idx % 10 == 0 or idx == len(to_score):
            pos = sum(1 for item in to_score[:idx] if scores.get(item["id"]) == 1)
            print(f"[JUDGE] {idx}/{len(to_score)} | Đã duyệt đạt (score=1): {pos}/{idx}")

    return scores


# ==============================================================================
# 5. CHUYỂN ĐỔI SANG CHATML / SHAREGPT / ALPACA (KHỚP 100% integration.py)
# ==============================================================================

def _format_vi_history(steps_before: List[Dict[str, Any]], compact: bool = True) -> str:
    if not steps_before:
        return "Không có (bước đầu tiên)."
    blocks = []
    for st in steps_before:
        t = st.get("step", "")
        thought = _nfc(st.get("thought", ""))
        facts_out = _format_facts(st.get("core_triples", []))
        next_q = _nfc(st.get("next_query") or "") or "<no question>"
        if compact:
            blocks.append(
                f"Bước {t}:\n"
                f"[[ ## thought ## ]]: {thought}\n"
                f"[[ ## fact_after_filter ## ]]: {facts_out}\n"
                f"[[ ## question ## ]]: {next_q}"
            )
        else:
            facts_in = _format_facts(st.get("candidates", []))
            blocks.append(
                f"Bước {t}:\n"
                f"[[ ## fact_before_filter ## ]]: {facts_in}\n"
                f"[[ ## thought ## ]]: {thought}\n"
                f"[[ ## fact_after_filter ## ]]: {facts_out}\n"
                f"[[ ## question ## ]]: {next_q}"
            )
    return "\n\n".join(blocks)


def _fill_vn_template(template: str, question: str, candidates: Any, steps_before: List[Dict[str, Any]], compact: bool = True) -> str:
    facts_str = _format_facts(candidates)
    hist_str = _format_vi_history(steps_before, compact=compact)
    return (
        template
        .replace("[[ ## Original Query ## ]]: {query}", f"[[ ## Original Query ## ]]: {question}")
        .replace("[[ ## fact_before_filter ## ]]: {fact_before_filter}", f"[[ ## fact_before_filter ## ]]: {facts_str}")
        .replace("[[ ## historical_context ## ]]: {historical_context}", f"[[ ## historical_context ## ]]: {hist_str}")
    )


def _format_assistant_en(st: Dict[str, Any]) -> str:
    return OUTPUT_TPL_EN.format(
        thought=_nfc(st.get("thought", "")),
        fact_after_filter=_format_facts(st.get("core_triples", [])),
        question=_nfc(st.get("next_query") or "") or "<no question>",
    )


def _format_assistant_vi(st: Dict[str, Any]) -> str:
    return (
        f"[[ ## thought ## ]]: {_nfc(st.get('thought', ''))}\n"
        f"[[ ## fact_after_filter ## ]]: {_format_facts(st.get('core_triples', []))}\n"
        f"[[ ## question ## ]]: {_nfc(st.get('next_query') or '') or '<no question>'}"
    )


def build_chatml_records(
    row: Dict[str, Any],
    prompt_en: str,
    prompt_vn: str,
    filter_tag: str,
    en_mode: str = "multiturn",
    vi_mode: str = "stepwise",
    compact_vi_history: bool = True,
) -> List[Dict[str, Any]]:
    """
    Chuyển 1 quỹ đạo hợp lệ thành 1 hoặc nhiều bản ghi ChatML `messages`.
    - EN mặc định `multiturn`: 1 mẫu hội thoại đa lượt khớp 100% `integration.py`.
    - VI mặc định `stepwise`: mỗi bước 1 cặp (user filled PROMPT_INTEGRATION_VN, assistant) khớp 100% `integration.py`.
    """
    qid = row["id"]
    lang = row.get("lang", "en").lower()
    question = _nfc(row.get("question", ""))
    steps = row.get("steps") or []
    base_meta = {
        "id": qid,
        "lang": lang,
        "num_steps": len(steps),
        "em": row.get("em", 0.0),
        "f1": row.get("f1", 0.0),
        "filter_source": filter_tag,
    }

    records: List[Dict[str, Any]] = []

    if lang == "en":
        if en_mode == "multiturn":
            msgs = [{"role": "system", "content": prompt_en}]
            for idx, st in enumerate(steps):
                facts_in = _format_facts(st.get("candidates", []))
                if idx == 0:
                    u_txt = INPUT_START_TPL_EN.format(question=question, fact_before_filter=facts_in)
                else:
                    u_txt = INPUT_NEXT_TPL_EN.format(fact_before_filter=facts_in)
                msgs.append({"role": "user", "content": u_txt})
                msgs.append({"role": "assistant", "content": _format_assistant_en(st)})
            rec = dict(base_meta)
            rec["sample_id"] = qid
            rec["messages"] = msgs
            records.append(rec)
        else:  # stepwise
            for idx, st in enumerate(steps):
                msgs = [{"role": "system", "content": prompt_en}]
                for p_idx in range(idx):
                    pst = steps[p_idx]
                    p_facts = _format_facts(pst.get("candidates", []))
                    u_prev = (
                        INPUT_START_TPL_EN.format(question=question, fact_before_filter=p_facts)
                        if p_idx == 0
                        else INPUT_NEXT_TPL_EN.format(fact_before_filter=p_facts)
                    )
                    msgs.append({"role": "user", "content": u_prev})
                    msgs.append({"role": "assistant", "content": _format_assistant_en(pst)})
                c_facts = _format_facts(st.get("candidates", []))
                u_cur = (
                    INPUT_START_TPL_EN.format(question=question, fact_before_filter=c_facts)
                    if idx == 0
                    else INPUT_NEXT_TPL_EN.format(fact_before_filter=c_facts)
                )
                msgs.append({"role": "user", "content": u_cur})
                msgs.append({"role": "assistant", "content": _format_assistant_en(st)})
                rec = dict(base_meta)
                rec["sample_id"] = f"{qid}_step{idx + 1}"
                rec["step"] = idx + 1
                rec["messages"] = msgs
                records.append(rec)
    else:  # vi
        if vi_mode == "stepwise":
            for idx, st in enumerate(steps):
                u_txt = _fill_vn_template(
                    prompt_vn,
                    question=question,
                    candidates=st.get("candidates", []),
                    steps_before=steps[:idx],
                    compact=compact_vi_history,
                )
                a_txt = _format_assistant_vi(st)
                rec = dict(base_meta)
                rec["sample_id"] = f"{qid}_step{idx + 1}"
                rec["step"] = idx + 1
                rec["messages"] = [
                    {"role": "user", "content": u_txt},
                    {"role": "assistant", "content": a_txt},
                ]
                records.append(rec)
        else:  # multiturn VI
            sys_part = prompt_vn.split("Đầu vào bước thứ i:")[0].strip()
            msgs = [{"role": "system", "content": sys_part}]
            for idx, st in enumerate(steps):
                facts_in = _format_facts(st.get("candidates", []))
                u_txt = (
                    f"[[ ## Original Query ## ]]: {question}\n[[ ## fact_before_filter ## ]]: {facts_in}"
                    if idx == 0
                    else f"[[ ## fact_before_filter ## ]]: {facts_in}"
                )
                msgs.append({"role": "user", "content": u_txt})
                msgs.append({"role": "assistant", "content": _format_assistant_vi(st)})
            rec = dict(base_meta)
            rec["sample_id"] = qid
            rec["messages"] = msgs
            records.append(rec)

    return records


def to_sharegpt(chatml_rec: Dict[str, Any]) -> Dict[str, Any]:
    role_map = {"system": "system", "user": "human", "assistant": "gpt"}
    convs = [
        {"from": role_map.get(m["role"], m["role"]), "value": m["content"]}
        for m in chatml_rec["messages"]
    ]
    return {
        "id": chatml_rec["sample_id"],
        "trajectory_id": chatml_rec["id"],
        "lang": chatml_rec["lang"],
        "filter_source": chatml_rec["filter_source"],
        "conversations": convs,
    }


def to_alpaca_rows(
    row: Dict[str, Any],
    prompt_en: str,
    prompt_vn: str,
    filter_tag: str,
    compact_vi_history: bool = True,
) -> List[Dict[str, Any]]:
    """Xuất Alpaca (instruction / input / output) — mỗi bước ICI 1 dòng."""
    qid = row["id"]
    lang = row.get("lang", "en").lower()
    question = _nfc(row.get("question", ""))
    steps = row.get("steps") or []
    out = []

    if lang == "en":
        for idx, st in enumerate(steps):
            hist_blocks = []
            for p_idx in range(idx):
                pst = steps[p_idx]
                hist_blocks.append(
                    f"Step {p_idx + 1}:\n{_format_assistant_en(pst)}"
                )
            hist_str = "\n\n".join(hist_blocks) if hist_blocks else "None (first step)."
            inp = (
                f"[[ ## query ## ]]\n{question}\n\n"
                f"[[ ## history ## ]]\n{hist_str}\n\n"
                f"[[ ## fact_before_filter ## ]]\n{_format_facts(st.get('candidates', []))}"
            )
            out.append({
                "id": f"{qid}_step{idx + 1}",
                "trajectory_id": qid,
                "lang": "en",
                "filter_source": filter_tag,
                "instruction": prompt_en,
                "input": inp,
                "output": _format_assistant_en(st),
            })
    else:
        vn_inst = prompt_vn.split("Đầu vào bước thứ i:")[0].strip()
        for idx, st in enumerate(steps):
            hist_str = _format_vi_history(steps[:idx], compact=compact_vi_history)
            inp = (
                f"[[ ## Original Query ## ]]: {question}\n"
                f"[[ ## fact_before_filter ## ]]: {_format_facts(st.get('candidates', []))}\n"
                f"[[ ## historical_context ## ]]: {hist_str}"
            )
            out.append({
                "id": f"{qid}_step{idx + 1}",
                "trajectory_id": qid,
                "lang": "vi",
                "filter_source": filter_tag,
                "instruction": vn_inst,
                "input": inp,
                "output": _format_assistant_vi(st),
            })
    return out


# ==============================================================================
# 6. HÀM CHE LOSS (LABEL = -100) CHUẨN CÔNG THỨC 8 — DÙNG CHUNG CHO TASK D6
# ==============================================================================

def tokenize_and_mask_chatml(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: int = 2048,
) -> Dict[str, List[int]]:
    """
    Tokenize hội thoại ChatML đa lượt/đơn lượt và mask `label = -100` toàn bộ token
    ngoài lượt `assistant` (che system + observation o_t) theo Công thức 8 của paper.

    Thuật toán dựa trên prefix-slicing `apply_chat_template`, đảm bảo chính xác 100%
    cho Qwen2.5-7B-Instruct (kể cả đa lượt).
    """
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full_ids)

    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_prompt = tokenizer.apply_chat_template(
            messages[:i], tokenize=False, add_generation_prompt=True
        )
        prefix_with_asst = tokenizer.apply_chat_template(
            messages[: i + 1], tokenize=False, add_generation_prompt=False
        )
        start_idx = len(tokenizer(prefix_prompt, add_special_tokens=False)["input_ids"])
        end_idx = len(tokenizer(prefix_with_asst, add_special_tokens=False)["input_ids"])
        start_idx = min(start_idx, len(full_ids))
        end_idx = min(end_idx, len(full_ids))
        for j in range(start_idx, end_idx):
            labels[j] = full_ids[j]

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def verify_mask_on_samples(sft_rows: List[Dict[str, Any]], model_id: str = "Qwen/Qwen2.5-7B-Instruct", max_seq_len: int = 2048) -> None:
    """Kiểm chứng mask -100 và thống kê độ dài token (nếu không có HF tokenizer sẽ dùng bộ kiểm giả lập)."""
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
        print(f"[MASK CHECK] Đã nạp tokenizer: {model_id}")
    except Exception as e:
        print(f"[MASK CHECK] Không nạp được tokenizer '{model_id}' ({type(e).__name__}). Dùng ước tính theo ký tự & kiểm logic bằng ChatML giả lập.")

    if tok is None:
        class _DummyChatMLTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                out = ""
                for m in msgs:
                    out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                if add_generation_prompt:
                    out += "<|im_start|>assistant\n"
                return out

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": text.split()}

            def decode(self, ids):
                return " ".join(ids)

        tok = _DummyChatMLTok()

    lens, active_ratios, trunc_cnt = [], [], 0
    zero_label_cnt = 0
    for r in sft_rows:
        enc = tokenize_and_mask_chatml(r["messages"], tok, max_seq_len=999999)
        n_tot = len(enc["input_ids"])
        n_act = sum(1 for x in enc["labels"] if x != -100)
        lens.append(n_tot)
        active_ratios.append(n_act / max(n_tot, 1))
        if n_tot > max_seq_len:
            trunc_cnt += 1
        if n_act == 0:
            zero_label_cnt += 1

    lens.sort()
    p50 = lens[len(lens) // 2] if lens else 0
    p95 = lens[min(int(len(lens) * 0.95), len(lens) - 1)] if lens else 0
    avg_act = sum(active_ratios) / max(len(active_ratios), 1)
    print(f"[MASK CHECK] Số mẫu SFT kiểm tra: {len(sft_rows)} | Zero-label (lỗi): {zero_label_cnt}")
    print(f"[MASK CHECK] Độ dài (token/word)  : min={lens[0] if lens else 0} | p50={p50} | p95={p95} | max={lens[-1] if lens else 0}")
    trunc_3072 = sum(1 for x in lens if x > 3072)
    print(f"[MASK CHECK] Vượt max_seq_len={max_seq_len}: {trunc_cnt}/{len(sft_rows)} | Vượt 3072: {trunc_3072}/{len(sft_rows)}")
    print(f"[MASK CHECK] Tỉ lệ token tính loss (assistant): {avg_act * 100:.1f}%")

    # In minh họa 1 đoạn đã unmask để mắt thường kiểm chứng
    if sft_rows:
        sample = sft_rows[0]
        enc0 = tokenize_and_mask_chatml(sample["messages"], tok, max_seq_len=max_seq_len)
        active_ids = [x for x in enc0["labels"] if x != -100]
        print(f"[MASK CHECK] Mẫu {sample['sample_id']} ({sample['lang']}): {len(active_ids)}/{len(enc0['input_ids'])} token được tính loss.")
        print("  Trích 150 ký tự đầu của phần KHÔNG bị mask:", repr(tok.decode(active_ids)[:150]))


# ==============================================================================
# 7. TẠO DỮ LIỆU GIẢ (--make_dummy) ĐỂ CHECKLIST D5 & TEST MỌI NHÁNH LỌC
# ==============================================================================

def make_dummy_trajectories(path: Path) -> None:
    """Tạo 10 mẫu giả phủ đủ case tốt, giáp biên VI, sai format, lặp vô hạn, từ chối, v.v."""
    def _mk_out(th, facts, q):
        return (
            f"[[ ## thought ## ]] {th}\n"
            f"[[ ## fact_after_filter ## ]] {json.dumps({'fact': facts}, ensure_ascii=False)}\n"
            f"[[ ## question ## ]] {q}"
        )

    rows = [
        # 1. EN tốt 2 bước
        {
            "id": "dummy_en_ok", "lang": "en",
            "question": "Which film has the older director, Film A or Film B?",
            "answers": ["Film A"], "pred": "Film A", "em": 1.0, "f1": 1.0, "num_steps": 2,
            "steps": [
                {"step": 1, "query": "Which film has the older director, Film A or Film B?",
                 "candidates": [["Film A", "directed by", "Dir X"], ["Film B", "directed by", "Dir Y"]],
                 "thought": "Need directors first to compare their ages.",
                 "core_triples": [["Film A", "directed by", "Dir X"], ["Film B", "directed by", "Dir Y"]],
                 "next_query": "When were Dir X and Dir Y born?",
                 "teacher_output": _mk_out("Need directors first to compare their ages.", [["Film A", "directed by", "Dir X"], ["Film B", "directed by", "Dir Y"]], "When were Dir X and Dir Y born?")},
                {"step": 2, "query": "When were Dir X and Dir Y born?",
                 "candidates": [["Dir X", "born in", "1950"], ["Dir Y", "born in", "1975"]],
                 "thought": "Dir X is older than Dir Y. We have enough facts.",
                 "core_triples": [["Dir X", "born in", "1950"], ["Dir Y", "born in", "1975"]],
                 "next_query": None,
                 "teacher_output": _mk_out("Dir X is older than Dir Y. We have enough facts.", [["Dir X", "born in", "1950"], ["Dir Y", "born in", "1975"]], "<no question>")},
            ],
        },
        # 2. VI tốt F1=0.52 (2 bước, dừng sạch)
        {
            "id": "dummy_vi_ok", "lang": "vi",
            "question": "Sinh viên cảnh báo học vụ mức 2 được đăng ký tối đa bao nhiêu tín chỉ?",
            "answers": ["14 tín chỉ mỗi học kỳ"], "pred": "Tối đa 14 tín chỉ một học kỳ", "em": 0.0, "f1": 0.52, "num_steps": 2,
            "steps": [
                {"step": 1, "query": "Sinh viên cảnh báo học vụ mức 2 được đăng ký tối đa bao nhiêu tín chỉ?",
                 "candidates": [["cảnh báo mức 2", "thuộc", "hạn chế khối lượng"]],
                 "thought": "Giữ bộ ba bắc cầu về hạn chế khối lượng học tập.",
                 "core_triples": [["cảnh báo mức 2", "thuộc", "hạn chế khối lượng"]],
                 "next_query": "Nhóm hạn chế khối lượng đăng ký tối đa bao nhiêu tín chỉ?",
                 "teacher_output": _mk_out("Giữ bộ ba bắc cầu về hạn chế khối lượng học tập.", [["cảnh báo mức 2", "thuộc", "hạn chế khối lượng"]], "Nhóm hạn chế khối lượng đăng ký tối đa bao nhiêu tín chỉ?")},
                {"step": 2, "query": "Nhóm hạn chế khối lượng đăng ký tối đa bao nhiêu tín chỉ?",
                 "candidates": [["hạn chế khối lượng", "tối đa", "14 tín chỉ/học kỳ"]],
                 "thought": "Đã đủ thông tin để trả lời câu hỏi gốc.",
                 "core_triples": [["hạn chế khối lượng", "tối đa", "14 tín chỉ/học kỳ"]],
                 "next_query": None,
                 "teacher_output": _mk_out("Đã đủ thông tin để trả lời câu hỏi gốc.", [["hạn chế khối lượng", "tối đa", "14 tín chỉ/học kỳ"]], "<no question>")},
            ],
        },
        # 3. VI giáp biên F1=0.33 (giữ với vi_f1_min=0.30, loại với 0.40)
        {
            "id": "dummy_vi_border_033", "lang": "vi",
            "question": "Thời hạn nộp học phí gia hạn tối đa bao lâu?",
            "answers": ["30 ngày kể từ ngày kết thúc đợt thu"], "pred": "tối đa 30 ngày", "em": 0.0, "f1": 0.33, "num_steps": 2,
            "steps": [
                {"step": 1, "query": "Thời hạn nộp học phí gia hạn tối đa bao lâu?",
                 "candidates": [["gia hạn học phí", "thời hạn", "30 ngày"]],
                 "thought": "Bộ ba cung cấp trực tiếp mốc thời gian gia hạn.",
                 "core_triples": [["gia hạn học phí", "thời hạn", "30 ngày"]],
                 "next_query": None,
                 "teacher_output": _mk_out("Bộ ba cung cấp trực tiếp mốc thời gian gia hạn.", [["gia hạn học phí", "thời hạn", "30 ngày"]], "<no question>")},
            ],
        },
        # 4. Lỗi lặp vô hạn query
        {
            "id": "dummy_vi_loop", "lang": "vi",
            "question": "Điều kiện xét học bổng khuyến khích học tập?",
            "answers": ["GPA >= 3.2"], "pred": "GPA từ 3.2 trở lên", "em": 0.0, "f1": 0.55, "num_steps": 3,
            "steps": [
                {"step": 1, "query": "Điều kiện xét học bổng?", "candidates": [["học bổng", "cần", "GPA"]],
                 "thought": "Cần thêm ngưỡng điểm cụ thể.", "core_triples": [["học bổng", "cần", "GPA"]],
                 "next_query": "Ngưỡng GPA xét học bổng là bao nhiêu?",
                 "teacher_output": _mk_out("Cần thêm ngưỡng điểm cụ thể.", [["học bổng", "cần", "GPA"]], "Ngưỡng GPA xét học bổng là bao nhiêu?")},
                {"step": 2, "query": "Ngưỡng GPA xét học bổng là bao nhiêu?", "candidates": [["học bổng", "cần", "GPA"]],
                 "thought": "Vẫn chưa rõ ngưỡng điểm cụ thể.", "core_triples": [["học bổng", "cần", "GPA"]],
                 "next_query": "Ngưỡng GPA xét học bổng là bao nhiêu?",
                 "teacher_output": _mk_out("Vẫn chưa rõ ngưỡng điểm cụ thể.", [["học bổng", "cần", "GPA"]], "Ngưỡng GPA xét học bổng là bao nhiêu?")},
            ],
        },
        # 5. Lỗi sai format (thiếu thẻ)
        {
            "id": "dummy_en_badfmt", "lang": "en",
            "question": "Where was X born?", "answers": ["Paris"], "pred": "Paris", "em": 1.0, "f1": 1.0, "num_steps": 1,
            "steps": [{"step": 1, "query": "Where was X born?", "candidates": [], "thought": "ok", "core_triples": [], "next_query": None,
                       "teacher_output": "[[ ## thought ## ]] Paris is right."}],
        },
        # 6. Lỗi tất cả các bước đều lọc rỗng {"fact": []}
        {
            "id": "dummy_en_all_empty", "lang": "en",
            "question": "Who directed Y?", "answers": ["Nolan"], "pred": "Nolan", "em": 1.0, "f1": 1.0, "num_steps": 1,
            "steps": [{"step": 1, "query": "Who directed Y?", "candidates": [["Y", "year", "2010"]],
                       "thought": "No useful triples in candidates.", "core_triples": [], "next_query": None,
                       "teacher_output": _mk_out("No useful triples in candidates.", [], "<no question>")}],
        },
        # 7. Lỗi từ chối trả lời (refusal)
        {
            "id": "dummy_en_refusal", "lang": "en",
            "question": "When did Z die?", "answers": ["1999"],
            "pred": "The context provided does not contain any information about Z.", "em": 0.0, "f1": 0.0, "num_steps": 1,
            "steps": [{"step": 1, "query": "When did Z die?", "candidates": [["Z", "born", "1920"]],
                       "thought": "Only birth date found, checking death date.", "core_triples": [["Z", "born", "1920"]], "next_query": None,
                       "teacher_output": _mk_out("Only birth date found, checking death date.", [["Z", "born", "1920"]], "<no question>")}],
        },
        # 8. VI đạt L=4 không lặp nhưng không có <no question>
        {
            "id": "dummy_vi_max4_nolow", "lang": "vi",
            "question": "Nhiệm vụ hợp tác quốc tế của Trung tâm Y tế huyện?",
            "answers": ["Thực hiện hợp tác quốc tế theo quy định"], "pred": "Thực hiện hợp tác quốc tế về y tế",
            "em": 0.0, "f1": 0.58, "num_steps": 4,
            "steps": [
                {"step": i, "query": f"q{i}", "candidates": [["Trung tâm Y tế", "thực hiện", "hợp tác quốc tế"]],
                 "thought": f"Bước {i} thu thập thông tin về hoạt động hợp tác.",
                 "core_triples": [["Trung tâm Y tế", "thực hiện", "hợp tác quốc tế"]],
                 "next_query": f"Hoạt động hợp tác quốc tế phần {i} là gì?",
                 "teacher_output": _mk_out(f"Bước {i} thu thập thông tin về hoạt động hợp tác.", [["Trung tâm Y tế", "thực hiện", "hợp tác quốc tế"]], f"Hoạt động hợp tác quốc tế phần {i} là gì?")}
                for i in range(1, 5)
            ],
        },
    ]
    save_jsonl(path, rows)
    print(f"[DUMMY] Đã tạo {len(rows)} mẫu kiểm thử -> {path}")


# ==============================================================================
# 8. HÀM CHÍNH (CLI)
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="[Task D5] Filter Teacher trajectories & build SFT datasets.")
    parser.add_argument("--input", default="outputs/trajectories/teacher_trajectories.jsonl")
    parser.add_argument("--out_dir", default="outputs/sft")
    parser.add_argument("--max_steps", type=int, default=4)
    parser.add_argument("--stop_policy", choices=["clean_or_max", "strict"], default="clean_or_max",
                        help="clean_or_max: chấp nhận <no question> hoặc đạt L=4 không lặp (khớp 03_qlora_plan.md); strict: bắt buộc <no question>")
    parser.add_argument("--en_em_min", type=float, default=1.0)
    parser.add_argument("--en_f1_min", type=float, default=0.60)
    parser.add_argument("--vi_f1_min", type=float, default=0.30, help="Ngưỡng F1 tự động giữ cho VI (0.30 hoặc 0.40)")
    parser.add_argument("--allow_all_empty_core", action="store_true", help="Cho phép quỹ đạo mọi bước đều core_triples=[]")
    parser.add_argument("--use_judge", action="store_true", help="Chạy LLM-as-a-Judge cứu mẫu VI giáp biên [vi_judge_min, vi_f1_min)")
    parser.add_argument("--vi_judge_min", type=float, default=0.10, help="Cận dưới F1 đưa vào Judge")
    parser.add_argument("--judge_model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--judge_cache", default=None, help="File JSONL cache kết quả Judge (mặc định <out_dir>/judge_scores_vi.jsonl)")
    parser.add_argument("--judge_device_map", default="auto")
    parser.add_argument("--judge_max", type=int, default=None, help="Giới hạn số mẫu chạy Judge để test nhanh")
    parser.add_argument("--en_mode", choices=["multiturn", "stepwise"], default="multiturn")
    parser.add_argument("--vi_mode", choices=["stepwise", "multiturn"], default="stepwise")
    parser.add_argument("--keep_hist_candidates", action="store_true", help="Giữ lại 30 candidates cũ trong lịch sử VI (mặc định bỏ để gọn)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--analyze_only", action="store_true", help="Chỉ in thống kê dải điểm/lỗi, chưa ghi dataset")
    parser.add_argument("--make_dummy", action="store_true", help="Sinh dữ liệu giả để kiểm chứng dựng SFT & mask loss")
    parser.add_argument("--verify_mask", action="store_true", help="Kiểm chứng token mask label=-100 (Công thức 8)")
    parser.add_argument("--tokenizer_id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max_seq_len", type=int, default=2048)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.make_dummy:
        dummy_in = out_dir / "dummy_teacher_trajectories.jsonl"
        make_dummy_trajectories(dummy_in)
        args.input = str(dummy_in)

    rows = load_jsonl(args.input)
    print(f"[D5] Đã đọc {len(rows)} quỹ đạo từ {args.input}")

    prompt_en, prompt_vn, prompt_sources = load_prompts()
    print(f"[D5] Nguồn prompt: EN={prompt_sources['en']} | VI={prompt_sources['vi']}")

    # Bước 1: Lọc cấu trúc + lặp vô hạn + điều kiện dừng + refusal
    struct_ok: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    reject_reasons: Counter = Counter()

    vi_struct_f1_04, vi_struct_f1_03, vi_struct_f1_02, vi_struct_f1_01 = 0, 0, 0, 0
    en_struct_ok, vi_struct_ok = 0, 0
    strict_stop_pass_en, strict_stop_pass_vi = 0, 0

    for r in rows:
        lang = r.get("lang", "en").lower()
        ok, reason, meta = check_trajectory_structure(
            r,
            max_steps=args.max_steps,
            stop_policy=args.stop_policy,
            allow_all_empty_core=args.allow_all_empty_core,
        )
        if not ok:
            reject_reasons[f"{lang}:{reason}"] += 1
            rejected.append({"id": r["id"], "lang": lang, "reason": reason, "f1": r.get("f1", 0.0), "em": r.get("em", 0.0), "num_steps": len(r.get("steps") or [])})
            continue

        if _is_refusal(r.get("pred", ""), lang, r.get("answers") or []):
            reject_reasons[f"{lang}:refusal_answer"] += 1
            rejected.append({"id": r["id"], "lang": lang, "reason": "refusal_answer", "f1": r.get("f1", 0.0), "em": r.get("em", 0.0), "num_steps": len(r.get("steps") or [])})
            continue

        struct_ok.append(r)
        if lang == "en":
            en_struct_ok += 1
            if meta["has_clean_stop"]:
                strict_stop_pass_en += 1
        else:
            vi_struct_ok += 1
            f1_v = float(r.get("f1", 0.0))
            if f1_v >= 0.40:
                vi_struct_f1_04 += 1
            if f1_v >= 0.30:
                vi_struct_f1_03 += 1
            if f1_v >= 0.20:
                vi_struct_f1_02 += 1
            if f1_v >= 0.10:
                vi_struct_f1_01 += 1
            if meta["has_clean_stop"]:
                strict_stop_pass_vi += 1

    print("\n=== THỐNG KÊ SAU LỌC CẤU TRÚC / CHỐNG LẶP / DỪNG ===")
    print(f"stop_policy = {args.stop_policy}")
    print(f"Đạt cấu trúc EN: {en_struct_ok} (trong đó có <no question>: {strict_stop_pass_en})")
    print(f"Đạt cấu trúc VI: {vi_struct_ok} (trong đó có <no question>: {strict_stop_pass_vi})")
    print(f"VI đạt cấu trúc theo ngưỡng F1: >=0.40: {vi_struct_f1_04} | >=0.30: {vi_struct_f1_03} | >=0.20: {vi_struct_f1_02} | >=0.10: {vi_struct_f1_01}")
    print(f"Phân bố lý do loại (cấu trúc/refusal): {dict(reject_reasons.most_common())}")

    if args.analyze_only:
        en_pass_preview = sum(
            1 for r in struct_ok
            if r.get("lang", "en").lower() == "en" and (float(r.get("em", 0.0)) >= args.en_em_min or float(r.get("f1", 0.0)) >= args.en_f1_min)
        )
        print(f"[PREVIEW] EN đạt EM>={args.en_em_min} hoặc F1>={args.en_f1_min}: {en_pass_preview}")
        print(f"[PREVIEW] Dải VI giáp biên để chạy Judge [{args.vi_judge_min}, {args.vi_f1_min}): "
              f"{sum(1 for r in struct_ok if r.get('lang', '').lower() == 'vi' and args.vi_judge_min <= float(r.get('f1', 0.0)) < args.vi_f1_min)} câu")
        return

    # Bước 2: Chạy LLM-as-a-Judge nếu bật --use_judge
    judge_scores: Dict[str, int] = {}
    judge_cache_path = args.judge_cache or str(out_dir / "judge_scores_vi.jsonl")
    if args.use_judge:
        vi_border = [
            r for r in struct_ok
            if r.get("lang", "").lower() == "vi"
            and args.vi_judge_min <= float(r.get("f1", 0.0)) < args.vi_f1_min
        ]
        judge_scores = run_vi_judge(
            vi_border,
            judge_model=args.judge_model,
            cache_path=judge_cache_path,
            device_map=args.judge_device_map,
            max_candidates=args.judge_max,
        )
    elif os.path.exists(judge_cache_path):
        cached = load_judge_cache(judge_cache_path)
        if cached:
            judge_scores = {qid: int(v["score"]) for qid, v in cached.items()}
            print(f"[JUDGE] Tự động nạp {len(judge_scores)} điểm đã cache từ {judge_cache_path}")

    # Bước 3: Chốt giữ / loại theo EM/F1/Judge
    kept: List[Tuple[Dict[str, Any], str]] = []
    source_counts: Counter = Counter()

    for r in struct_ok:
        lang = r.get("lang", "en").lower()
        em = float(r.get("em", 0.0))
        f1 = float(r.get("f1", 0.0))

        if lang == "en":
            if em >= args.en_em_min:
                tag = "en_em"
            elif f1 >= args.en_f1_min:
                tag = "en_f1"
            else:
                reject_reasons["en:low_score"] += 1
                rejected.append({"id": r["id"], "lang": lang, "reason": "low_score", "f1": f1, "em": em, "num_steps": len(r.get("steps") or [])})
                continue
        else:
            if f1 >= 0.40:
                tag = "vi_f1_ge_040"
            elif f1 >= args.vi_f1_min:
                tag = f"vi_f1_ge_{args.vi_f1_min:.2f}"
            elif judge_scores.get(r["id"]) == 1:
                tag = "vi_judge_rescue"
            else:
                rsn = "judge_rejected" if r["id"] in judge_scores else "low_score"
                reject_reasons[f"vi:{rsn}"] += 1
                rejected.append({"id": r["id"], "lang": lang, "reason": rsn, "f1": f1, "em": em, "num_steps": len(r.get("steps") or [])})
                continue

        kept.append((r, tag))
        source_counts[tag] += 1

    # Bước 4: Dựng ChatML, ShareGPT, Alpaca
    chatml_rows: List[Dict[str, Any]] = []
    alpaca_rows: List[Dict[str, Any]] = []
    compact_vi = not args.keep_hist_candidates

    for r, tag in kept:
        chatml_rows.extend(build_chatml_records(
            r, prompt_en, prompt_vn, filter_tag=tag,
            en_mode=args.en_mode, vi_mode=args.vi_mode,
            compact_vi_history=compact_vi,
        ))
        alpaca_rows.extend(
            to_alpaca_rows(r, prompt_en, prompt_vn, filter_tag=tag, compact_vi_history=compact_vi)
        )

    rng = random.Random(args.seed)
    rng.shuffle(chatml_rows)
    sharegpt_rows = [to_sharegpt(cr) for cr in chatml_rows]
    rng.shuffle(alpaca_rows)

    p_chatml = out_dir / "sft_train.jsonl"
    p_sharegpt = out_dir / "sft_sharegpt.jsonl"
    p_alpaca = out_dir / "sft_alpaca.jsonl"
    p_rejected = out_dir / "rejected_trajectories.jsonl"
    p_report = out_dir / "sft_filter_report.json"

    save_jsonl(p_chatml, chatml_rows)
    save_jsonl(p_sharegpt, sharegpt_rows)
    save_jsonl(p_alpaca, alpaca_rows)
    save_jsonl(p_rejected, rejected)

    kept_en = sum(1 for r, _ in kept if r.get("lang", "en").lower() == "en")
    kept_vi = sum(1 for r, _ in kept if r.get("lang", "en").lower() == "vi")
    report = {
        "input_file": args.input,
        "total_raw": len(rows),
        "kept_trajectories": len(kept),
        "kept_en": kept_en,
        "kept_vi": kept_vi,
        "retention_rate": round(len(kept) / max(len(rows), 1), 4),
        "sft_chatml_records": len(chatml_rows),
        "sft_chatml_en": sum(1 for r in chatml_rows if r["lang"] == "en"),
        "sft_chatml_vi": sum(1 for r in chatml_rows if r["lang"] == "vi"),
        "sft_alpaca_records": len(alpaca_rows),
        "source_breakdown": dict(source_counts),
        "reject_reasons": dict(reject_reasons.most_common()),
        "params": {
            "stop_policy": args.stop_policy,
            "max_steps": args.max_steps,
            "en_em_min": args.en_em_min,
            "en_f1_min": args.en_f1_min,
            "vi_f1_min": args.vi_f1_min,
            "use_judge": args.use_judge,
            "vi_judge_min": args.vi_judge_min,
            "en_mode": args.en_mode,
            "vi_mode": args.vi_mode,
            "compact_vi_history": compact_vi,
            "prompt_sources": prompt_sources,
        },
    }
    p_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== KẾT QUẢ CHỐT TASK D5 ===")
    print(f"Quỹ đạo giữ lại       : {len(kept)}/{len(rows)} ({report['retention_rate']*100:.1f}%) | EN={kept_en}, VI={kept_vi}")
    print(f"Phân bố nguồn duyệt   : {dict(source_counts)}")
    print(f"Lý do loại            : {dict(reject_reasons.most_common())}")
    print(f"Số dòng ChatML (D6)   : {len(chatml_rows)} (EN={report['sft_chatml_en']}, VI={report['sft_chatml_vi']}) -> {p_chatml}")
    print(f"Số dòng ShareGPT      : {len(sharegpt_rows)} -> {p_sharegpt}")
    print(f"Số dòng Alpaca        : {len(alpaca_rows)} -> {p_alpaca}")
    print(f"Báo cáo lọc           : {p_report}")

    if args.verify_mask:
        print("")
        verify_mask_on_samples(chatml_rows, model_id=args.tokenizer_id, max_seq_len=args.max_seq_len)


if __name__ == "__main__":
    main()
