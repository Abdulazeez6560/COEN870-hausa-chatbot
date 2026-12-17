from sentence_transformers import CrossEncoder
from .config import RERANK_MODEL
_model = None

def rerank(question, passages, top_n=3):
    global _model
    if _model is None:
        _model = CrossEncoder(RERANK_MODEL)
    scores = _model.predict([[question, p["text"]] for p in passages])
    ranked = []
    for p, s in zip(passages, scores):
        item = dict(p); item["rerank_score"] = float(s); ranked.append(item)
    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_n]
