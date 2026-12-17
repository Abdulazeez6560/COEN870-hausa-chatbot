"""python -m src.evaluate_full   (run after python -m src.ingest)"""
import json, os
import pandas as pd
from .hybrid import HybridRetriever
from .abstain import cv_abstention

DATASET = "ABU_RAG_benchmark_v3.csv"
KS = (1, 3, 5, 10)
SYSTEMS = ["bm25", "dense", "hybrid", "hybrid_rerank"]

def gold_pages(spec):
    p = str(spec).split("-"); return set(range(int(p[0]), int(p[-1]) + 1))

def page_ranking(results):
    pages = []
    for r in results:
        pg = r["metadata"]["pdf_page"]
        if pg not in pages: pages.append(pg)
    return pages

def retrieval_table(ret, df):
    ans = df[df["evidence_status"] == "supported"]
    rows = []
    for mode in SYSTEMS:
        hits = {k: 0 for k in KS}; rr = 0.0
        for _, r in ans.iterrows():
            pages = page_ranking(ret.search(r["question"], mode, top_n=30))
            gold = gold_pages(r["page"])
            for k in KS: hits[k] += int(any(p in gold for p in pages[:k]))
            rank = next((i for i, p in enumerate(pages, 1) if p in gold), None)
            rr += 1 / rank if rank else 0.0
        n = len(ans)
        rows.append({"system": mode, **{f"Recall@{k}": hits[k] / n for k in KS}, "MRR": rr / n, "n": n})
    return pd.DataFrame(rows)

def abstention_table(ret, df):
    y = (df["evidence_status"] == "supported").values
    out = {}
    for mode in ("bm25", "hybrid_rerank"):
        top = [ret.search(q, mode, top_n=1)[0]["score"] for q in df["question"]]
        out[mode] = cv_abstention(top, y)
    return pd.DataFrame(out).T

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(DATASET)
    ret = HybridRetriever.from_chroma()
    rt = retrieval_table(ret, df); print(rt.round(3).to_string(index=False))
    rt.to_csv("results/retrieval.csv", index=False)
    report = "# Results\n\n## Retrieval (page level)\n\n" + rt.round(3).to_markdown(index=False) + "\n"
    try:
        ab = abstention_table(ret, df); print(ab.round(3))
        ab.to_csv("results/abstention.csv")
        json.dump({"threshold": ab.loc["hybrid_rerank", "final_threshold"]}, open("results/threshold.json", "w"))
        report += "\n## Abstention (held-out folds)\n\n" + ab.round(3).to_markdown() + "\n"
    except ValueError as e:
        print("Abstention not evaluated:", e); report += f"\nAbstention not evaluated: {e}\n"
    open("results/neural_report.md", "w").write(report)
