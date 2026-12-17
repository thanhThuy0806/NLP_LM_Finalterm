"""Dense retriever + FAISS index + API chuẩn cho C và Baselines (B3, B4)."""

import os
import unicodedata
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BGE_EN_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


class Retriever:
    """Dense retriever dùng chung cho mọi baseline và CIRAG.

    - EN (2WikiMQA): BAAI/bge-small-en-v1.5
    - VN (ViHERMES, ViDAR): BAAI/bge-m3
    """

    def __init__(self, model_name, corpus, batch_size=64, device=None, index_path=None):
        self.model_name = model_name
        self.corpus = list(corpus)
        self.doc_by_id = {d["doc_id"]: d for d in self.corpus}
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)

        if index_path and os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
            if self.index.ntotal != len(self.corpus):
                self._build_index()
        else:
            self._build_index()

    def _use_en_query_prefix(self) -> bool:
        name = self.model_name.lower()
        return ("bge-small-en" in name) or ("bge-base-en" in name) or ("bge-large-en" in name)

    def _format_doc(self, doc: dict) -> str:
        title = _nfc(doc.get("title", ""))
        text = _nfc(doc.get("text", ""))
        if title and not text.startswith(title):
            return f"{title}\n{text}"
        return text or title

    def _encode(self, texts, show_progress=False) -> np.ndarray:
        embs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.ascontiguousarray(embs, dtype=np.float32)

    def _build_index(self):
        texts = [self._format_doc(d) for d in self.corpus]
        embs = self._encode(texts, show_progress=len(texts) > 200)
        self.index = faiss.IndexFlatIP(embs.shape[1])
        self.index.add(embs)

    def save_index(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        faiss.write_index(self.index, path)

    def topk(self, query: str, k: int = 10):
        """Trả về list[{"doc_id", "title", "sentences", "text", "score"}]."""
        q = _nfc(query)
        if self._use_en_query_prefix():
            q = BGE_EN_QUERY_PREFIX + q
        q_emb = self._encode([q])
        k_eff = min(k, len(self.corpus))
        scores, idxs = self.index.search(q_emb, k_eff)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            d = self.corpus[int(idx)]
            results.append(
                {
                    "doc_id": d["doc_id"],
                    "title": d.get("title", ""),
                    "sentences": d.get("sentences", []),
                    "text": d.get("text", ""),
                    "score": float(score),
                }
            )
        return results

    def rank_triples(self, query: str, triples, n: int = 30):
        """Rerank triple ứng viên theo độ tương đồng cosine với query, giữ top-n.

        Hỗ trợ cả:
        - list[dict]: {"triple": [s, r, o], "doc_id": ..., "sent_id": ...} (format của C)
        - list[list[str]]: [[s, r, o], ...]
        """
        if not triples:
            return []

        triple_texts = []
        for item in triples:
            t = item["triple"] if isinstance(item, dict) else item
            if isinstance(t, (list, tuple)):
                triple_texts.append(_nfc(" ".join(str(x) for x in t)))
            else:
                triple_texts.append(_nfc(str(t)))

        q_emb = self._encode([_nfc(query)])  # (1, dim)
        t_embs = self._encode(triple_texts)  # (M, dim)
        scores = (t_embs @ q_emb.T).reshape(-1)

        order = np.argsort(-scores)[: min(n, len(triples))]
        ranked = []
        for idx in order:
            item = triples[int(idx)]
            if isinstance(item, dict):
                out = dict(item)
                out["score"] = float(scores[int(idx)])
                ranked.append(out)
            else:
                ranked.append(item)
        return ranked

    def rerank(self, query: str, triples, n: int = 30):
        """Alias cho rank_triples để khớp trực tiếp với construction.py của C."""
        return self.rank_triples(query, triples, n=n)

    def retrieve(self, query: str, k: int = 10, triple_cache=None, n=None):
        """API chuẩn (B4): trả về top-K doc và danh sách triple ứng viên kèm provenance.

        Args:
            query: câu truy vấn.
            k: số document cần truy hồi (mặc định 10).
            triple_cache: dict[doc_id -> list[{"triple": [s,r,o], "sent_id": int}]].
            n: nếu truyền số nguyên (VD: 30), tự động rerank giữ top-n triple.

        Returns:
            {"docs": [...], "triples": [{"triple": [s,r,o], "doc_id": ..., "sent_id": ...}, ...]}
        """
        top_docs = self.topk(query, k=k)
        candidates = []
        if triple_cache:
            for doc in top_docs:
                doc_id = doc["doc_id"]
                for item in triple_cache.get(doc_id, []):
                    candidates.append(
                        {
                            "triple": item["triple"],
                            "doc_id": doc_id,
                            "sent_id": item.get("sent_id", -1),
                        }
                    )
            if n is not None and candidates:
                candidates = self.rank_triples(query, candidates, n=n)
        return {"docs": top_docs, "triples": candidates}
