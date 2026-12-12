"""Construction phase (C): top-K doc, trích/lấy triple từ cache, rerank top-N, ghi provenance."""

def construct(query, retriever, triple_cache, K=10, N=30):
    """Trả về (docs, sentences, candidate_triples, M_D, M_S)."""
    raise NotImplementedError

