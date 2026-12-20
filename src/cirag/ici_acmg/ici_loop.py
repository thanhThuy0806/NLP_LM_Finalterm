"""Vòng lặp ICI (C). Xem docs/02_cirag_pseudocode.md."""

from cirag.ici_acmg.construction import construct
from cirag.ici_acmg.integration import integrate


def _find_core_indices(candidate_triples, core_triples):
    """
    Tìm lại chỉ số `idx` của từng triple trong `core_triples` đối chiếu với `candidate_triples`.
    Đầu vào:
        candidate_triples: list[list[str]] - top-N triple ứng viên từ construct().
        core_triples: list[list[str]]      - tập triple cốt lõi từ integrate().
    Đầu ra:
        list[tuple[int, list[str]]]        - danh sách [(idx, triple), ...].
    """
    triple_to_indices = {}
    for idx, t in enumerate(candidate_triples):
        triple_to_indices.setdefault(tuple(t), []).append(idx)

    core_items = []
    for t in core_triples:
        for idx in triple_to_indices.get(tuple(t), []):
            core_items.append((idx, t))
    return core_items


def run_ici(question, retriever, backend, triple_cache, cfg, lang=None):
    """
    Thực hiện vòng lặp Iterative Construction-Integration (tối đa L bước).
    Đầu vào:
        question (str): Câu hỏi gốc x.
        retriever (Retriever): Bộ truy hồi & rerank (B4).
        backend (HFBackend): Mô hình K_D (Qwen2.5-7B / Student / Teacher).
        triple_cache (dict): Cache triple theo doc_id (B5/B6).
        cfg (dict): Cấu hình đọc từ configs/default.yaml.
        lang (str | None): "en" hoặc "vi" (nếu None sẽ đọc từ cfg.get("lang", "en")).
    Đầu ra:
        tuple: (C, S, D, history)
            - C (list[list[str]]): Tập triple cốt lõi tích lũy.
            - S (list[str]): Tập câu gốc tích lũy (đã chiếu từ C qua M_S).
            - D (list[dict]): Tập document gốc tích lũy (đã chiếu từ C qua M_D).
            - history (list[dict]): Nhật ký từng vòng (t, query, candidates, thought, core_triples, next_query).
    """
    K = cfg["retrieval"]["K"]   # mặc định 10
    N = cfg["ici"]["N"]         # mặc định 30
    L = cfg["ici"]["L"]         # mặc định 4
    lang = lang or cfg.get("lang", "en")

    # Dùng dict để vừa chống trùng lặp theo key vừa giữ nguyên thứ tự từng vòng
    C = {}  # key: tuple(triple)     -> value: list(triple)
    S = {}  # key: (doc_id, sent_id) -> value: sentence_text
    D = {}  # key: doc_id            -> value: doc_dict
    history = []

    query = question  # a_1 = x
    seen_queries = set()
    first_round_docs = []

    for t in range(1, L + 1):
        # 1. Construction Phase (C2)
        seen_queries.add(query.strip().lower())
        docs, sentences, cand_triples, M_D, M_S = construct(
            query, retriever, triple_cache, K=K, N=N, backend=backend, lang=lang
        )
        if t == 1:
            first_round_docs = list(docs.values())[:5]

        # 2. Integration Phase (C3)
        prompt_path = (cfg.get("prompts") or {}).get("integration")
        thought, core_triples, next_query = integrate(
            backend, question, cand_triples, history, prompt_path=prompt_path, lang=lang
        )

        # 3. Chiếu ngược core_triples về Sentence (S) và Document (D) qua M_S, M_D (Công thức 3-4)
        for idx, triple in _find_core_indices(cand_triples, core_triples):
            C[tuple(triple)] = list(triple)

            s_key = M_S.get(idx)
            if s_key is not None and s_key in sentences:
                S[s_key] = sentences[s_key]

            d_id = M_D.get(idx)
            if d_id is not None and d_id in docs:
                D[d_id] = docs[d_id]

        # 4. Lưu lịch sử vòng t (vừa phục vụ vòng t+1 của C3, vừa làm log cho D4 & schema.md)
        history.append({
            "t": t,
            "query": query,
            "candidates": cand_triples,
            "thought": thought,
            "core_triples": core_triples,
            "next_query": next_query,
        })

        # 5. Điều kiện dừng: model xuất <no question> (next_query=None) hoặc hết L vòng
        if not next_query or next_query.strip().lower() in seen_queries:
            break
        query = next_query
    if len(D) < 3:
        for doc in first_round_docs:
            D.setdefault(doc["doc_id"], doc)
            if len(D) >= 5:
                break
    return list(C.values()), list(S.values()), list(D.values()), history