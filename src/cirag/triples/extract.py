"""Trích triple offline gộp NER + Triple trong 1 lượt gọi LLM, kèm provenance (B5)."""

import ast
import json
import re
import unicodedata

# Import prompt VN của A6 nếu có trong repo
try:
    from prompts.prompts_vn import PROMPT_NER_TRIPLE_VN
except Exception:
    PROMPT_NER_TRIPLE_VN = """Bạn là hệ thống trích xuất thực thể có tên (NER) và bộ ba quan hệ đồ thị tri thức (RDF triples) từ đoạn văn bản quy chế tiếng Việt.

Phần 1 - Trích xuất thực thể:
Trả về JSON: {"named entities": ["thực thể 1", "thực thể 2", ...]}

Phần 2 - Trích xuất bộ ba quan hệ:
Trả về JSON: {"triples": [["chủ thể", "quan hệ", "tân ngữ"], ...]}
Mỗi bộ ba nên chứa ít nhất một thực thể có tên và phân giải rõ các đại từ.

Đầu vào:
Tiêu đề: {document_title}
Văn bản: {document_text}

Đầu ra:
Danh sách thực thể:
Bộ ba quan hệ:"""

PROMPT_NER_TRIPLE_EN = """You are an information extraction system that performs Named Entity Recognition (NER) and Knowledge Graph RDF Triple Extraction in a single pass.

Part 1 - Named Entities:
Extract important named entities from the passage in JSON format:
{"named entities": ["entity 1", "entity 2", ...]}

Part 2 - RDF Triples:
Construct RDF triples from the passage using the extracted entities in JSON format:
{"triples": [["subject", "relation", "object"], ...]}
Rules:
- Each triple must contain at least one (preferably two) named entities from the passage.
- Resolve pronouns (he, she, it, they, this) to their concrete entity names.
- Keep each element concise and faithful to the passage.

Example:
Title: God's Gift to Women
Passage: God's Gift to Women is a 1931 American pre-Code musical comedy film directed by Michael Curtiz. He was born on December 24, 1886 in Budapest.
Named Entities: {"named entities": ["God's Gift to Women", "1931", "Michael Curtiz", "December 24, 1886", "Budapest"]}
Triples: {"triples": [["God's Gift to Women", "released in", "1931"], ["God's Gift to Women", "directed by", "Michael Curtiz"], ["Michael Curtiz", "born on", "December 24, 1886"], ["Michael Curtiz", "born in", "Budapest"]]}

Input:
Title: {document_title}
Passage: {document_text}

Output:
Named Entities:
Triples:"""


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _tokenize(text: str) -> set:
    cleaned = re.sub(r"[^\w\s]", " ", _nfc(text).lower())
    return {w for w in cleaned.split() if len(w) > 1}


def build_extract_messages(doc: dict, lang: str = "en"):
    title = _nfc(doc.get("title", ""))
    text = _nfc(doc.get("text", ""))
    if not text and doc.get("sentences"):
        text = " ".join(_nfc(s) for s in doc["sentences"])

    # Giới hạn văn bản quá dài để không tràn context T4
    if len(text) > 5500:
        text = text[:5500]

    template = PROMPT_NER_TRIPLE_VN if lang == "vi" else PROMPT_NER_TRIPLE_EN
    # Dùng replace thay vì .format() để không bị lỗi với dấu {} của JSON mẫu trong prompt
    prompt = template.replace("{document_title}", title).replace("{document_text}", text)
    sys_msg = (
        "Bạn là hệ thống trích xuất tri thức chính xác. Luôn trả về JSON hợp lệ."
        if lang == "vi"
        else "You are a precise knowledge extraction system. Always output valid JSON."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]


def _extract_balanced_json_objects(text: str):
    """Tìm mọi khối {...} cân bằng ngoặc trong output của LLM."""
    objs = []
    start = None
    depth = 0
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    objs.append(text[start : i + 1])
                    start = None
    return objs


def parse_triples_from_output(raw_text: str):
    """Parse danh sách triple [[s, r, o], ...] bền vững từ output LLM."""
    raw = _nfc(raw_text)
    candidates = []

    # Cách 1: parse từng khối JSON có key "triples"
    for block in _extract_balanced_json_objects(raw):
        if "triples" not in block.lower():
            continue
        parsed = None
        try:
            parsed = json.loads(block)
        except Exception:
            try:
                parsed = ast.literal_eval(block)
            except Exception:
                continue
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                if k.lower() == "triples" and isinstance(v, list):
                    candidates.extend(v)

    # Cách 2 (fallback nếu JSON bị cắt cụt ở cuối): tìm từng mảng 3 chuỗi ["s", "r", "o"]
    if not candidates:
        for m in re.finditer(r'\[\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\]', raw):
            candidates.append([m.group(1), m.group(2), m.group(3)])

    # Chuẩn hóa và khử trùng lặp
    clean = []
    seen = set()
    for t in candidates:
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            continue
        triple = [_nfc(str(x)) for x in t]
        if any(not x for x in triple):
            continue
        key = tuple(x.lower() for x in triple)
        if key not in seen:
            seen.add(key)
            clean.append(triple)
    return clean


def align_triple_to_sentence(triple, sentences) -> int:
    """Ánh xạ triple [s, r, o] về chỉ số câu sent_id (0-indexed) phù hợp nhất."""
    if not sentences:
        return -1
    if len(sentences) == 1:
        return 0

    s_str, r_str, o_str = (_nfc(x).lower() for x in triple)
    t_tokens = _tokenize(" ".join(triple))

    best_idx = 0
    best_score = -1.0
    for idx, sent in enumerate(sentences):
        sent_low = _nfc(sent).lower()
        sent_tokens = _tokenize(sent_low)
        overlap = len(t_tokens & sent_tokens) / max(len(t_tokens), 1)
        bonus = 0.0
        if s_str and s_str in sent_low:
            bonus += 0.35
        if o_str and o_str in sent_low:
            bonus += 0.35
        if r_str and r_str in sent_low:
            bonus += 0.15
        score = overlap + bonus
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def extract_triples_batch(backend, docs, lang: str = "en", max_new_tokens: int = 512):
    """Trích triple theo lô cho danh sách doc, trả về list[list[dict]]."""
    if not docs:
        return []
    batch_msgs = [build_extract_messages(d, lang=lang) for d in docs]
    if hasattr(backend, "chat_batch") and len(docs) > 1:
        outputs = backend.chat_batch(batch_msgs, max_new_tokens=max_new_tokens)
    else:
        outputs = [backend.chat(m, max_new_tokens=max_new_tokens) for m in batch_msgs]

    all_results = []
    for doc, raw_out in zip(docs, outputs):
        doc_id = doc["doc_id"]
        sentences = doc.get("sentences") or []
        raw_triples = parse_triples_from_output(raw_out)
        doc_items = [
            {
                "triple": t,
                "doc_id": doc_id,
                "sent_id": align_triple_to_sentence(t, sentences),
            }
            for t in raw_triples
        ]
        all_results.append(doc_items)
    return all_results


def extract_triples(backend, doc, lang: str = "en", max_new_tokens: int = 512):
    """Trả về list[{"triple": [s, r, o], "doc_id": ..., "sent_id": ...}]."""
    return extract_triples_batch(backend, [doc], lang=lang, max_new_tokens=max_new_tokens)[0]
