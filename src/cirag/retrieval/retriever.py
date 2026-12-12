"""Dense retriever + FAISS (B)."""

class Retriever:
    def __init__(self, model_name, corpus): raise NotImplementedError
    def topk(self, query, k=10):
        """Trả về list[{"doc_id","title","text","score"}]."""
        raise NotImplementedError
    def rank_triples(self, query, triples, n=30):
        """Rerank triple ứng viên theo độ tương đồng với query, giữ top-n."""
        raise NotImplementedError

