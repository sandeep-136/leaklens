"""Leakage checks for a train/test split, NumPy only."""
import numpy as np


def auc(score, y):
    """Rank-based AUC (ties get average rank). 0.5 means no signal."""
    score, y = np.asarray(score, float), np.asarray(y, float)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks(a, b):
    """Two-sample Kolmogorov-Smirnov statistic."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    ca = np.searchsorted(a, allv, side="right") / len(a)
    cb = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def ks_p(d, n, m):
    """Asymptotic two-sided p-value for the KS statistic."""
    en = np.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 0.2:
        return 1.0
    k = np.arange(1, 101)
    return float(min(1.0, max(0.0, 2 * np.sum((-1) ** (k - 1) * np.exp(-2 * (k * lam) ** 2)))))


def duplicate_overlap(Xtr, Xte):
    """Share of test rows that also appear exactly in the training rows (features only)."""
    seen = {tuple(np.round(r, 9)) for r in Xtr}
    hit = sum(tuple(np.round(r, 9)) in seen for r in Xte)
    return hit / len(Xte) if len(Xte) else 0.0


def single_feature_auc(X, y):
    """Per feature, how well it alone separates the classes: max(auc, 1 - auc)."""
    return [max(a, 1 - a) for a in (auc(X[:, j], y) for j in range(X.shape[1]))]


def fit_logreg(X, y, steps=400, lr=0.3, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return mu, sd, w, b


def predict(model, X):
    mu, sd, w, b = model
    return 1 / (1 + np.exp(-np.clip(((X - mu) / sd) @ w + b, -30, 30)))


THRESH = {"dup": 0.02, "auc": 0.95, "ks_d": 0.2, "ks_p": 0.001}


def check(names, Xtr, ytr, Xte, yte):
    """Run all checks. Returns findings with severity and the evidence behind each."""
    findings = []
    dup = duplicate_overlap(Xtr, Xte)
    if dup > THRESH["dup"]:
        findings.append({"kind": "duplicates", "severity": "high",
                         "text": f"{dup*100:.1f}% of test rows also appear in the training rows, feature for feature. "
                                 "A model can score well on them by memorising."})
    aucs = single_feature_auc(np.vstack([Xtr, Xte]), np.concatenate([ytr, yte]))
    for n, a in zip(names, aucs):
        if a >= THRESH["auc"]:
            findings.append({"kind": "target_leak", "severity": "high", "feature": n,
                             "text": f"'{n}' alone separates the classes with AUC {a:.3f}. Check that it is known "
                                     "at prediction time and is not built from the label."})
    drift = []
    for j, n in enumerate(names):
        d = ks(Xtr[:, j], Xte[:, j])
        p = ks_p(d, len(Xtr), len(Xte))
        drift.append({"feature": n, "ks": d, "p": p})
        if d >= THRESH["ks_d"] and p < THRESH["ks_p"]:
            findings.append({"kind": "shift", "severity": "medium", "feature": n,
                             "text": f"'{n}' has a different distribution in train and test (KS {d:.2f}). "
                                     "That can be time drift or a split that is not random."})
    rate = {"train": float(np.mean(ytr)), "test": float(np.mean(yte))}
    return {"duplicate_share": dup, "feature_auc": [{"feature": n, "auc": a} for n, a in zip(names, aucs)],
            "drift": drift, "label_rate": rate, "findings": findings}


def honest_vs_leaky(Xtr, ytr, Xte, yte, names, drop):
    """Accuracy with all features vs with the flagged leak features removed."""
    keep = [i for i, n in enumerate(names) if n not in drop]
    out = {}
    for tag, cols in (("all_features", list(range(len(names)))), ("without_flagged", keep)):
        if not cols:
            out[tag] = None
            continue
        m = fit_logreg(Xtr[:, cols], ytr)
        out[tag] = float(np.mean((predict(m, Xte[:, cols]) >= 0.5) == yte))
    return out


def knn1_accuracy(Xtr, ytr, Xte, yte):
    """1-nearest-neighbour accuracy on the test rows (a model that can memorise), and the same
    accuracy after removing test rows that are exact copies of a training row."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    j = d.argmin(1)
    ok = ytr[j] == yte
    exact = d.min(1) < 1e-12
    return float(ok.mean()), (float(ok[~exact].mean()) if (~exact).any() else None), int(exact.sum())
