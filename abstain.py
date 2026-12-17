"""Abstention by thresholding the top retrieval/rerank score. The threshold is
fitted on training folds only, so reported accuracy is on held-out folds."""
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score

def fit_threshold(scores, answerable):
    """Return the threshold t that maximises accuracy of: answer if score >= t."""
    s = np.asarray(scores, float); y = np.asarray(answerable, bool)
    cands = np.concatenate(([s.min() - 1e-9], (np.sort(s)[:-1] + np.sort(s)[1:]) / 2, [s.max() + 1e-9]))
    accs = [((s >= t) == y).mean() for t in cands]
    return cands[int(np.argmax(accs))]

def cv_abstention(scores, answerable, n_splits=5, n_repeats=10, seed=0):
    s = np.asarray(scores, float); y = np.asarray(answerable, bool)
    smallest = int(min(y.sum(), (~y).sum()))
    if smallest < 2:
        raise ValueError(f"Need at least 2 unsupported and 2 answerable questions; "
                         f"you have {int((~y).sum())} unsupported and {int(y.sum())} answerable.")
    n_splits = min(n_splits, smallest)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    acc, fa, fab = [], [], []
    for tr, te in cv.split(s.reshape(-1, 1), y):
        t = fit_threshold(s[tr], y[tr])
        pred = s[te] >= t
        acc.append((pred == y[te]).mean())
        unsup, ans = ~y[te], y[te]
        fa.append(pred[unsup].mean() if unsup.any() else np.nan)      # unsupported answered
        fab.append((~pred[ans]).mean() if ans.any() else np.nan)      # answerable refused
    return {"held_out_accuracy": float(np.nanmean(acc)),
            "false_answer_rate": float(np.nanmean(fa)),
            "false_abstain_rate": float(np.nanmean(fab)),
            "auroc": float(roc_auc_score(y, s)),
            "folds": n_splits * n_repeats,
            "final_threshold": float(fit_threshold(s, y))}
