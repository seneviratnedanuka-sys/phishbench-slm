"""Export the trained linear SVM and Logistic Regression (base training, seed 42) to demo/model.json
for the browser demo (demo/index.html + demo/phishmodel.js).

    python demo/export_model.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishbench.classical import load_model  # noqa: E402

root = Path(__file__).resolve().parents[1]
svm = load_model(root / "results/models/base/svm__seed42.joblib")
lr = load_model(root / "results/models/base/lr__seed42.joblib")
vec = svm.features.vec
assert vec.vocabulary_ == lr.features.vec.vocabulary_, "the two models must share one vocabulary"

terms = [None] * len(vec.vocabulary_)
for t, i in vec.vocabulary_.items():
    terms[i] = t
cc = svm.clf.calibrated_classifiers_[0]
svc = getattr(cc.estimator, "estimator", cc.estimator)  # unwrap FrozenEstimator
cal = cc.calibrators[0]  # Platt scaling: p = 1 / (1 + exp(a * f + c))

data = {
    "terms": terms,
    "idf": [round(float(x), 4) for x in vec.idf_],
    "svm": {"w": [round(float(x), 5) for x in svc.coef_.ravel()], "b": float(svc.intercept_[0]),
            "a": float(cal.a_), "c": float(cal.b_)},
    "lr": {"w": [round(float(x), 5) for x in lr.clf.coef_.ravel()], "b": float(lr.clf.intercept_[0])},
}
out = root / "demo/model.json"
out.write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
