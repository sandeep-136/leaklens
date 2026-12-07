"""Synthetic datasets with one kind of leakage built in."""
import numpy as np

from . import leak

NAMES = ["age", "tenure", "usage", "support_calls", "plan_price", "region_score"]
PRESETS = {
    "clean": {"label": "No leakage", "about": "Random split, features known in advance. Nothing should be flagged."},
    "dupes": {"label": "Duplicate rows", "about": "30% of the test rows are copies of training rows, as happens when data is joined or scraped twice before splitting."},
    "target": {"label": "Target leak", "about": "One column, 'days_to_cancel', is recorded after the outcome, so it nearly gives the label away."},
    "time": {"label": "Time drift", "about": "Rows are ordered in time and the test set is the latest period. Two features drift, so test data differs from train."},
}


def make(preset, n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(NAMES)))
    logit = 0.9 * X[:, 0] - 0.7 * X[:, 2] + 0.5 * X[:, 3] + rng.normal(0, 1.0, n)
    y = (logit > 0).astype(float)
    names = list(NAMES)
    ntr = int(n * 0.7)
    if preset == "target":
        leak_col = (y * 2 - 1) * 1.5 + rng.normal(0, 0.45, n)
        X = np.column_stack([X, leak_col]); names.append("days_to_cancel")
    if preset == "time":
        drift = np.linspace(0, 2.2, n)
        X[:, 1] = X[:, 1] + drift
        X[:, 4] = X[:, 4] * (1 + drift * 0.6)
        # shift also changes behaviour a little over time
        logit2 = logit - 0.5 * drift
        y = (logit2 > 0).astype(float)
        Xtr, Xte, ytr, yte = X[:ntr], X[ntr:], y[:ntr], y[ntr:]
        return names, Xtr, ytr, Xte, yte
    idx = rng.permutation(n)
    tr, te = idx[:ntr], idx[ntr:]
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    if preset == "dupes":
        k = int(0.3 * len(Xte))
        pick = rng.choice(len(Xtr), k, replace=False)
        Xte = Xte.copy(); yte = yte.copy()
        Xte[:k] = Xtr[pick]; yte[:k] = ytr[pick]
    return names, Xtr, ytr, Xte, yte


def run(preset, n, seed):
    names, Xtr, ytr, Xte, yte = make(preset, n, seed)
    rep = leak.check(names, Xtr, ytr, Xte, yte)
    flagged = {f["feature"] for f in rep["findings"] if f["kind"] == "target_leak"}
    rep["accuracy"] = leak.honest_vs_leaky(Xtr, ytr, Xte, yte, names, flagged)
    a, b, ne = leak.knn1_accuracy(Xtr, ytr, Xte, yte)
    rep["memoriser"] = {"all_test_rows": a, "without_copied_rows": b, "copied_rows": ne}
    rep.update({"preset": preset, "n_train": len(Xtr), "n_test": len(Xte), "seed": seed})
    return rep
