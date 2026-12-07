import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import leak, parse, sim
from app.main import app

client = TestClient(app)


def test_auc_known_values():
    assert leak.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert leak.auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert leak.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


def test_auc_matches_bruteforce_pairs():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 6, 80).astype(float); y = (rng.random(80) < 0.4).astype(float)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert leak.auc(s, y) == pytest.approx(brute)


def test_ks_identical_zero_and_disjoint_one():
    assert leak.ks([1, 2, 3], [1, 2, 3]) == 0.0
    assert leak.ks([1, 2, 3], [10, 11, 12]) == 1.0


def test_ks_p_small_for_big_gap_and_one_for_none():
    assert leak.ks_p(0.0, 500, 500) == 1.0
    assert leak.ks_p(0.3, 500, 500) < 1e-6


def test_duplicate_overlap_counts_exact_rows():
    tr = np.array([[1.0, 2], [3, 4]]); te = np.array([[1.0, 2], [5, 6], [3, 4], [7, 8]])
    assert leak.duplicate_overlap(tr, te) == 0.5


def test_clean_split_is_not_flagged_across_seeds():
    for seed in range(1, 21):
        assert sim.run("clean", 2000, seed)["findings"] == []


@pytest.mark.parametrize("preset,kind", [("dupes", "duplicates"), ("target", "target_leak"), ("time", "shift")])
def test_each_problem_is_found_across_seeds(preset, kind):
    for seed in range(1, 11):
        kinds = {f["kind"] for f in sim.run(preset, 2000, seed)["findings"]}
        assert kind in kinds


def test_leak_column_is_named_and_removing_it_lowers_accuracy():
    out = sim.run("target", 2000, 3)
    assert [f["feature"] for f in out["findings"] if f["kind"] == "target_leak"] == ["days_to_cancel"]
    assert out["accuracy"]["all_features"] > out["accuracy"]["without_flagged"] + 0.1


def test_memoriser_inflated_by_copies_but_logreg_is_not():
    out = sim.run("dupes", 2000, 3)
    assert out["memoriser"]["all_test_rows"] > out["memoriser"]["without_copied_rows"] + 0.05
    assert out["memoriser"]["copied_rows"] > 100


def test_parse_csv_ok_and_errors():
    rows = "a,b,label,split\n" + "\n".join(f"{i},{i%7},{i%2},{'test' if i%4==0 else 'train'}" for i in range(80))
    names, X, y, sp = parse.parse_csv(rows)
    assert names == ["a", "b"] and X.shape == (80, 2) and sp.sum() == 20
    with pytest.raises(ValueError, match="label"):
        parse.parse_csv("a,b\n1,2\n3,4")
    with pytest.raises(ValueError, match="0 or 1"):
        parse.parse_csv("a,label\n" + "1,2\n" * 70)
    with pytest.raises(ValueError, match="expected 2"):
        parse.parse_csv("a,label\n1\n" + "1,0\n" * 70)
    with pytest.raises(ValueError, match="train"):
        parse.parse_csv("a,label,split\n" + "1,0,val\n" * 70)


def test_api_run_validation_and_upload():
    assert client.get("/api/run?preset=nope").status_code == 400
    assert client.get("/api/run?n=10").status_code == 400
    assert client.get("/api/run?preset=dupes&n=600").status_code == 200
    names, Xtr, ytr, Xte, yte = sim.make("target", 600, 2)
    X = np.vstack([Xtr, Xte]); y = np.concatenate([ytr, yte])
    split = ["train"] * len(ytr) + ["test"] * len(yte)
    text = ",".join(names + ["label", "split"]) + "\n" + "\n".join(
        ",".join(f"{v:.5f}" for v in X[i]) + f",{int(y[i])},{split[i]}" for i in range(len(y)))
    r = client.post("/api/upload", json={"text": text})
    assert r.status_code == 200
    assert any(f["kind"] == "target_leak" for f in r.json()["findings"])
    assert client.post("/api/upload", json={"text": "hello"}).status_code == 400


def test_health_and_benchmark():
    assert client.get("/api/health").json()["ok"] is True
    assert client.get("/api/benchmark").status_code == 200
