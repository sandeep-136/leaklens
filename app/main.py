import json
import os
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import evaluate, leak, parse, sim

BASE = os.path.dirname(os.path.abspath(__file__))
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]
app = FastAPI(title="LeakLens", docs_url=None, redoc_url=None)


class Upload(BaseModel):
    text: str
    seed: int = 1


@lru_cache(maxsize=1)
def _bench():
    path = os.path.join(BASE, "bench.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return evaluate.run()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "commit": COMMIT}


@app.get("/api/config")
def config():
    return {"presets": sim.PRESETS}


@app.get("/api/run")
def run(preset: str = "target", n: int = 2000, seed: int = 1):
    if preset not in sim.PRESETS:
        raise HTTPException(400, "Unknown preset.")
    if not 300 <= n <= 4000:
        raise HTTPException(400, "Rows must be between 300 and 4,000.")
    return sim.run(preset, n, max(1, min(int(seed), 9999)))


@app.post("/api/upload")
def upload(b: Upload):
    try:
        names, X, y, sp = parse.parse_csv(b.text[:2_000_000])
    except ValueError as e:
        raise HTTPException(400, str(e))
    note = "Used your 'split' column."
    if sp is None:
        rng = np.random.default_rng(max(1, min(int(b.seed), 9999)))
        sp = np.zeros(len(y), bool)
        sp[rng.permutation(len(y))[: len(y) * 3 // 10]] = True
        note = "No 'split' column, so rows were split at random 70/30. Time drift cannot show up in a random split."
    if sp.sum() < 30 or (~sp).sum() < 30:
        raise HTTPException(400, "Need at least 30 train rows and 30 test rows.")
    Xtr, ytr, Xte, yte = X[~sp], y[~sp], X[sp], y[sp]
    if len(Xtr) * len(Xte) > 4_000_000:
        raise HTTPException(400, "Too many rows for the memorisation check. Use up to about 2,000 test rows.")
    rep = leak.check(names, Xtr, ytr, Xte, yte)
    flagged = {f["feature"] for f in rep["findings"] if f["kind"] == "target_leak"}
    rep["accuracy"] = leak.honest_vs_leaky(Xtr, ytr, Xte, yte, names, flagged)
    a, bb, ne = leak.knn1_accuracy(Xtr, ytr, Xte, yte)
    rep["memoriser"] = {"all_test_rows": a, "without_copied_rows": bb, "copied_rows": ne}
    rep.update({"n_train": len(Xtr), "n_test": len(Xte), "note": note})
    return rep


@app.get("/api/benchmark")
def benchmark():
    return _bench()


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
