import numpy as np
import pandas as pd

from phishbench import attack, classical, explain, preprocess


def test_pwws_with_stub_synonyms(monkeypatch):
    monkeypatch.setattr(attack, "synonyms", lambda w, limit=8: {"password": ["passcode"], "verify": ["check"]}.get(w.lower(), []))
    predict = lambda texts: np.array([0.9 if "password" in t.lower() else 0.3 for t in texts])
    r = attack.attack_one("Please verify your Password at <URL> now", predict, "pwws")
    assert r.status == "success" and "Passcode" in r.adv_text and "<URL>" in r.adv_text


def test_explain_lime_and_shap(raw_dirs):
    cur, pf, proc, res = raw_dirs
    preprocess.build(cur, pf, proc, language_filter=False)
    classical.run(["lr"], [42], False, ["test_id"], proc, res)
    model = classical.joblib.load(res / "models" / "base" / "lr__seed42.joblib")
    out = explain.explain(model.predict_proba, "lr", 42, proc, res, n=8)
    assert set(out["method"]) == {"lime", "shap"}
    assert out.groupby(["id", "method"]).size().max() <= 5
    assert (res / "explanations" / "lr__seed42__cases.csv").exists()
    assert "cue_type" in pd.read_csv(res / "explanations" / "lr__seed42.csv").columns
