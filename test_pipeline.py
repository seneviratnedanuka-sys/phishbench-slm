import json

import numpy as np
import pandas as pd
import pytest

from phishbench import attack, classical, evaluate, preprocess
from phishbench.text import clean


def test_clean_anonymises():
    t = clean("<p>Dear Kevin,</p> visit https://evil.example.com/login or mail bob@x.org, call +44 7700 900123")
    assert "<URL>" in t and "<EMAIL>" in t and "<PHONE>" in t and "<NAME>" in t
    assert "Kevin" not in t and "bob@x.org" not in t and "<p>" not in t
    assert clean("login from 192.168.10.4 today") == "login from <IP> today"


def test_build_splits_no_leakage(raw_dirs):
    cur, pf, proc, _ = raw_dirs
    rep = preprocess.build(cur, pf, proc, language_filter=False)
    s = rep["splits"]
    assert set(s) == {"train", "val", "test_id", "test_llm", "test_seed", "aug_pool"}
    total = s["train"]["rows"] + s["val"]["rows"] + s["test_id"]["rows"]
    assert abs(s["train"]["rows"] / total - 0.70) < 0.03
    llm, pool = pd.read_parquet(proc / "test_llm.parquet"), pd.read_parquet(proc / "aug_pool.parquet")
    assert not set(llm["group"]) & set(pool["group"])          # no seed group on both sides
    assert set(llm["label"]) <= {0, 1} and (llm["origin"] == "llm").all()  # spam dropped, LLM only
    seed = pd.read_parquet(proc / "test_seed.parquet")
    assert set(seed["group"]) <= set(llm["group"]) and (seed["origin"] == "human").all()
    tr, te = pd.read_parquet(proc / "train.parquet"), pd.read_parquet(proc / "test_id.parquet")
    assert not set(tr["text"]) & set(te["text"])
    m = json.loads((proc / "manifest.json").read_text())
    assert len(m["splits"]["train"]["sha256"]) == 64


def test_metrics_and_stats():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.6, 0.3])
    m = evaluate.metrics(y, p)
    assert m["recall"] == pytest.approx(2 / 3) and m["fpr"] == pytest.approx(1 / 3)
    r = evaluate.mcnemar(y, p, 1 - p)
    assert 0 <= r["p"] <= 1
    assert evaluate.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_classical_attack_evaluate_end_to_end(raw_dirs):
    cur, pf, proc, res = raw_dirs
    preprocess.build(cur, pf, proc, language_filter=False)
    classical.run(["nb", "lr", "xgb"], [13], False, ["test_id", "test_llm", "test_seed"], proc, res)
    classical.run(["lr"], [13], True, ["test_id", "test_llm", "test_seed"], proc, res)
    preds = list((res / "predictions").glob("*/*.csv"))
    assert len(preds) == 12
    model = classical.joblib.load(res / "models" / "base" / "lr__seed13.joblib")
    out = attack.run_attacks(model.predict_proba, "lr", 13, ["deepwordbug", "textbugger"], proc, res, n=10)
    assert set(out["status"]) <= {"success", "failed", "skipped"}
    adv = out[out.status == "success"]
    for r in adv.itertuples():  # every successful attack really flips the model
        assert model.predict_proba([r.adv_text])[0] < 0.5
    ev = evaluate.evaluate(res, proc)
    assert (res / "tables" / "per_source_test_id.csv").exists()
    assert ev["best"]["classical"] in {"nb", "lr", "xgb"}
    assert (res / "tables" / "summary.md").exists()
    hyp = ev["hypotheses"]
    assert "H4" in set(hyp["hypothesis"])
    assert set(ev["decisions"]["decision"]) <= {"reject H0", "do not reject H0"}


def test_attack_skips_misclassified():
    r = attack.attack_one("hello there friend", lambda t: np.zeros(len(t)), "deepwordbug")
    assert r.status == "skipped"


def test_attack_never_touches_placeholders():
    calls = []

    def predict(texts):
        calls.extend(texts)
        return np.array([0.9 if "password" in t else 0.2 for t in texts])

    r = attack.attack_one("Please verify your password at <URL> today", predict, "deepwordbug", seed=1)
    assert "<URL>" in r.adv_text
    assert r.status == "success"
