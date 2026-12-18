"""Construction phase (C): top-K doc, trích/lấy triple từ cache, rerank top-N, ghi provenance."""

from cirag.triples.cache import get_or_extract


def construct(query, retriever, triple_cache, K=10, N=30, backend=None, lang="en"):
    """Trả về (docs, sentences, candidate_triples, M_D, M_S)."""
    top_docs = retriever.topk(query, k=K)

    docs_by_id = {}
    sentences_by_key = {}
    raw_candidates = []

    for doc in top_docs:
        doc_id = doc["doc_id"]
        docs_by_id[doc_id] = doc

        doc_sentences = doc.get("sentences") or []
        for sent_id, sent_text in enumerate(doc_sentences):
            sentences_by_key[(doc_id, sent_id)] = sent_text

        if doc_id in triple_cache:
            doc_triples = triple_cache[doc_id]
        elif backend is not None:
            try:
                try:
                    doc_triples = get_or_extract(triple_cache, backend, doc, lang=lang)
                except TypeError:
                    doc_triples = get_or_extract(triple_cache, backend, doc)
            except NotImplementedError:
                doc_triples = []
        else:
            doc_triples = []

        for item in doc_triples:
            triple = item["triple"]
            sent_id = item.get("sent_id", -1)
            raw_candidates.append(
                {
                    "triple": triple,
                    "doc_id": doc_id,
                    "sent_id": sent_id,
                }
            )

    ranked = retriever.rank_triples(query, raw_candidates, n=N) if raw_candidates else []

    candidate_triples = []
    M_D = {}
    M_S = {}
    for idx, item in enumerate(ranked):
        doc_id = item["doc_id"]
        sent_id = item.get("sent_id", -1)
        candidate_triples.append(item["triple"])
        M_D[idx] = doc_id
        if sent_id is not None and sent_id >= 0 and (doc_id, sent_id) in sentences_by_key:
            M_S[idx] = (doc_id, sent_id)
        else:
            M_S[idx] = None

    return docs_by_id, sentences_by_key, candidate_triples, M_D, M_S

    

