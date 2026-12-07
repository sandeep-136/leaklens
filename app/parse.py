"""Parse pasted CSV: numeric features, a 0/1 label column, optional train/test column."""
import numpy as np

MIN_ROWS, MAX_ROWS, MAX_COLS = 60, 20000, 30


def parse_csv(text):
    lines = [l.strip() for l in text.replace("\t", ",").replace(";", ",").splitlines() if l.strip()]
    if len(lines) < 2:
        raise ValueError("Paste a header line and at least a few rows.")
    head = [h.strip() for h in lines[0].split(",")]
    if len(set(head)) != len(head) or "" in head:
        raise ValueError("Header names must be unique and not empty.")
    low = [h.lower() for h in head]
    if "label" not in low:
        raise ValueError("Add a column named 'label' with values 0 or 1.")
    li = low.index("label")
    si = low.index("split") if "split" in low else None
    if len(lines) - 1 > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS:,} rows.")
    feats = [i for i in range(len(head)) if i not in (li, si)]
    if not feats:
        raise ValueError("Need at least one feature column besides label and split.")
    if len(feats) > MAX_COLS:
        raise ValueError(f"At most {MAX_COLS} feature columns.")
    X, y, sp = [], [], []
    for n, line in enumerate(lines[1:], 2):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(head):
            raise ValueError(f"Line {n}: expected {len(head)} values, found {len(parts)}.")
        try:
            X.append([float(parts[i]) for i in feats])
            yy = float(parts[li])
        except ValueError:
            raise ValueError(f"Line {n}: feature and label values must be numbers.")
        if yy not in (0.0, 1.0):
            raise ValueError(f"Line {n}: label must be 0 or 1.")
        y.append(yy)
        if si is not None:
            v = parts[si].lower()
            if v not in ("train", "test"):
                raise ValueError(f"Line {n}: split must be 'train' or 'test'.")
            sp.append(v == "test")
    X, y = np.array(X), np.array(y)
    if not np.isfinite(X).all():
        raise ValueError("Feature values must be finite numbers.")
    if len(y) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} rows, found {len(y)}.")
    if y.min() == y.max():
        raise ValueError("Labels are all the same.")
    names = [head[i] for i in feats]
    return names, X, y, (np.array(sp) if si is not None else None)
