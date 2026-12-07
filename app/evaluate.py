"""Benchmark: how often each preset is flagged, and how inflated accuracy gets, over repeated draws."""
import json
import os

import numpy as np

from . import sim

REPEATS = 100
N = 2000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.json")


def run(repeats=REPEATS, n=N):
    res = {}
    for preset in sim.PRESETS:
        flag = {"duplicates": 0, "target_leak": 0, "shift": 0}
        any_flag = 0
        acc_all, acc_wo, k_all, k_wo = [], [], [], []
        for r in range(repeats):
            out = sim.run(preset, n, 1000 + r)
            kinds = {f["kind"] for f in out["findings"]}
            for k in flag:
                flag[k] += k in kinds
            any_flag += bool(kinds)
            k_all.append(out['memoriser']['all_test_rows'])
            if out['memoriser']['without_copied_rows'] is not None:
                k_wo.append(out['memoriser']['without_copied_rows'])
            acc_all.append(out["accuracy"]["all_features"])
            if out["accuracy"]["without_flagged"] is not None:
                acc_wo.append(out["accuracy"]["without_flagged"])
        res[preset] = {"flag_pct": {k: 100 * v / repeats for k, v in flag.items()},
                       "any_flag_pct": 100 * any_flag / repeats,
                       "acc_all": float(np.mean(acc_all)), "acc_without": float(np.mean(acc_wo)),
                        "knn_all": float(np.mean(k_all)), "knn_without_copies": float(np.mean(k_wo))}
    return {"repeats": repeats, "n": n, "by_preset": res}


if __name__ == "__main__":
    with open(OUT, "w") as fh:
        json.dump(run(), fh)
    print("wrote", OUT)
