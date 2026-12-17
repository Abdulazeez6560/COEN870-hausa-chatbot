"""Hybrid retrieval: BM25 + dense, merged with reciprocal rank fusion (RRF),
then optional cross-encoder reranking. Returns a score usable for abstention."""
import numpy as np
from .bm25 import BM25

def rrf(rankings, k=60):
    """rankings: list of lists of document indices, best first."""
    score = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=score.get, reverse=True)

class HybridRetriever:
    def __init__(self, texts, metas, dense_scores_fn, rerank_fn=None,
                 n_candidates=30, rrf_k=60, depth=50):
        """dense_scores_fn(question) -> np.array of similarities, one per text.
        rerank_fn(question, passages, top_n) -> passages with 'rerank_score'."""
        self.texts, self.metas = texts, metas
        self.bm25 = BM25(texts)
        self.dense_scores_fn = dense_scores_fn
        self.rerank_fn = rerank_fn
        self.n_candidates, self.rrf_k, self.depth = n_candidates, rrf_k, depth

    @classmethod
    def from_chroma(cls, db_path=None, collection=None, embed_model=None,
                    use_rerank=True, **kw):
        import chromadb
        from .config import DB_PATH, COLLECTION, EMBED_MODEL
        db_path, collection, embed_model = db_path or DB_PATH, collection or COLLECTION, embed_model or EMBED_MODEL
        from sentence_transformers import SentenceTransformer
        from .rerank import rerank
        col = chromadb.PersistentClient(path=db_path).get_collection(collection)
        data = col.get(include=["documents", "metadatas", "embeddings"])
        embs = np.array(data["embeddings"])
        model = SentenceTransformer(embed_model)
        def dense(q):
            return embs @ model.encode(q, normalize_embeddings=True)
        return cls(data["documents"], data["metadatas"], dense,
                   rerank if use_rerank else None, **kw)

    def _order(self, s):
        return list(np.argsort(-s)[: self.depth])

    def search(self, question, mode="hybrid_rerank", top_n=10):
        """mode: bm25 | dense | hybrid | hybrid_rerank.
        Returns list of dicts: text, meta, score (best first)."""
        b = self.bm25.scores(question)
        if mode == "bm25":
            order = self._order(b)
            return [self._item(i, b[i]) for i in order[:top_n]]
        d = self.dense_scores_fn(question)
        if mode == "dense":
            order = self._order(d)
            return [self._item(i, d[i]) for i in order[:top_n]]
        fused = rrf([self._order(b), self._order(d)], self.rrf_k)
        cands = fused[: self.n_candidates]
        if mode == "hybrid" or self.rerank_fn is None:
            return [self._item(i, 1.0 / (self.rrf_k + r)) for r, i in enumerate(cands[:top_n], 1)]
        passages = [self._item(i, 0.0) for i in cands]
        ranked = self.rerank_fn(question, passages, len(passages))
        for p in ranked:
            p["score"] = p["rerank_score"]
        return ranked[:top_n]

    def _item(self, i, score):
        return {"text": self.texts[i], "metadata": self.metas[i], "score": float(score)}
