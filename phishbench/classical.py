"""Classical baselines on TF-IDF features (Part B, B4): Naive Bayes, Logistic
Regression, linear SVM and XGBoost. Hyperparameters are tuned on the validation
set only; test sets are scored once with the selected model.

Example:
    python -m phishbench.classical --models nb lr svm xgb --seeds 13 42 2027
    python -m phishbench.classical --models lr --augment     # experiment E4
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import io as IO
from .features import handcrafted

GRIDS = {
    "nb": [{"alpha": a} for a in (0.01, 0.1, 0.5, 1.0)],
    "lr": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "svm": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "xgb": [{"max_depth": d, "learning_rate": lr} for d in (4, 6) for lr in (0.1, 0.3)],
}


class FeatureSpace:
    """TF-IDF vocabulary (+ scaled hand-made features), fitted ONCE on a training set.

    The vocabulary does not depend on the classifier, its hyperparameters or the seed,
    so it is shared by every model trained on the same data instead of being refitted.
    """

    def __init__(self, max_features: int = 50_000):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, min_df=2,
                                   sublinear_tf=True, lowercase=True, strip_accents="unicode")
        self.scaler = StandardScaler()
        self.fit_seconds = 0.0

    def fit(self, texts) -> "FeatureSpace":
        t0 = time.perf_counter()
        self.vec.fit(texts)
        self.scaler.fit(handcrafted(list(texts)))
        self.fit_seconds = time.perf_counter() - t0
        return self

    def tfidf(self, texts):
        return self.vec.transform(texts)

    def with_handcrafted(self, X, texts):
        H = self.scaler.transform(handcrafted(list(texts)))
        return sp.hstack([X, sp.csr_matrix(H)]).tocsr()

    def transform(self, texts, kind: str):
        texts = list(texts)
        X = self.tfidf(texts)
        return self.with_handcrafted(X, texts) if kind == "xgb" else X


class ClassicalModel:
    """A fitted FeatureSpace and one classifier, with a predict_proba(texts) API."""

    XGB_TOP_K = 5_000  # XGBoost uses the 5,000 TF-IDF terms with the highest chi-squared score (+ 10 hand-made features)

    def __init__(self, kind: str, params: dict, seed: int, features: FeatureSpace):
        self.kind, self.params, self.seed, self.features = kind, params, seed, features
        self.clf = None
        self.cols = None  # column subset used by XGBoost

    def _select(self, X, y):
        """Choose XGBoost's columns on the training data only (keeps memory within a laptop's RAM)."""
        from sklearn.feature_selection import chi2

        n_tfidf = len(self.features.vec.vocabulary_)
        scores, _ = chi2(X[:, :n_tfidf], y)
        top = np.argsort(-np.nan_to_num(scores))[: self.XGB_TOP_K]
        self.cols = np.concatenate([np.sort(top), np.arange(n_tfidf, X.shape[1])])

    def fit(self, X, y, Xv=None, yv=None):
        k, p = self.kind, self.params
        if k == "nb":
            self.clf = MultinomialNB(alpha=p["alpha"]).fit(X, y)
        elif k == "lr":
            self.clf = LogisticRegression(C=p["C"], class_weight="balanced", max_iter=2000,
                                          solver="liblinear", random_state=self.seed).fit(X, y)
        elif k == "svm":
            svc = LinearSVC(C=p["C"], class_weight="balanced", random_state=self.seed).fit(X, y)
            # Platt scaling on the validation set turns SVM scores into probabilities
            self.clf = CalibratedClassifierCV(FrozenEstimator(svc), method="sigmoid").fit(Xv, yv)
        elif k == "xgb":
            from xgboost import XGBClassifier

            self._select(X, y)
            X = X[:, self.cols]
            pos = max(int(np.sum(y)), 1)
            self.clf = XGBClassifier(n_estimators=300, max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                     tree_method="hist", subsample=0.8, colsample_bytree=0.5,
                                     scale_pos_weight=(len(y) - pos) / pos, n_jobs=os.cpu_count(),
                                     random_state=self.seed, eval_metric="logloss").fit(X, y)
        else:
            raise ValueError(k)
        return self

    def predict_matrix(self, X) -> np.ndarray:
        if getattr(self, "cols", None) is not None:
            X = X[:, self.cols]
        return self.clf.predict_proba(X)[:, 1]

    def predict_proba(self, texts) -> np.ndarray:
        return self.predict_matrix(self.features.transform(texts, self.kind))


class Matrices:
    """Training and validation matrices computed once per training set."""

    def __init__(self, fs: FeatureSpace, train: pd.DataFrame, val: pd.DataFrame):
        self.fs = fs
        self.y, self.yv = train["label"].values, val["label"].values
        self.X, self.Xv = fs.tfidf(train["text"]), fs.tfidf(val["text"])
        self._xgb = None
        self._texts = (train["text"], val["text"])

    def get(self, kind: str):
        if kind != "xgb":
            return self.X, self.Xv
        if self._xgb is None:
            self._xgb = (self.fs.with_handcrafted(self.X, self._texts[0]),
                         self.fs.with_handcrafted(self.Xv, self._texts[1]))
        return self._xgb


def tune_and_fit(kind: str, mats: Matrices, seed: int) -> tuple[ClassicalModel, dict, list]:
    X, Xv = mats.get(kind)
    log, best, best_f1 = [], None, -1.0
    for params in GRIDS[kind]:
        m = ClassicalModel(kind, params, seed, mats.fs).fit(X, mats.y, Xv, mats.yv)
        f1 = f1_score(mats.yv, m.predict_matrix(Xv) >= 0.5)
        log.append({"params": params, "val_f1": round(float(f1), 5)})
        if f1 > best_f1:
            best, best_f1 = params, f1
    t0 = time.perf_counter()
    model = ClassicalModel(kind, best, seed, mats.fs).fit(X, mats.y, Xv, mats.yv)
    # training cost = fitting the vocabulary + fitting the classifier
    train_s = time.perf_counter() - t0 + mats.fs.fit_seconds
    return model, {"best_params": best, "val_f1": float(best_f1), "train_seconds": train_s}, log


def latency_ms(model, texts, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(texts)
        best = min(best, time.perf_counter() - t0)
    return 1000 * best / len(texts)


def run(models, seeds, augment: bool, tests, processed: Path, results: Path, save_models: bool = True) -> None:
    regime = "augmented" if augment else "base"
    train, val = IO.load_split("train", processed), IO.load_split("val", processed)
    if augment:
        train = pd.concat([train, IO.load_split("aug_pool", processed)[train.columns]], ignore_index=True)
    test_sets = {t: IO.load_split(t, processed) for t in tests}
    fs = FeatureSpace().fit(train["text"])
    mats = Matrices(fs, train, val)
    print(f"[{regime}] vocabulary fitted on {len(train)} emails in {fs.fit_seconds:.0f}s", flush=True)
    test_X = {n: fs.tfidf(df["text"]) for n, df in test_sets.items()}
    test_X_xgb = {}
    for kind in models:
        for seed in seeds:
            model, info, log = tune_and_fit(kind, mats, seed)
            for name, df in test_sets.items():
                if kind == "xgb":
                    if name not in test_X_xgb:
                        test_X_xgb[name] = fs.with_handcrafted(test_X[name], df["text"])
                    Xt = test_X_xgb[name]
                else:
                    Xt = test_X[name]
                IO.save_predictions(df, model.predict_matrix(Xt), kind, seed, name, regime, results)
            sample = test_sets[tests[0]]["text"].iloc[:1000].tolist()
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "m.joblib"
                joblib.dump(model, f)
                size_mb = f.stat().st_size / 1e6
            if save_models:
                mdir = results / "models" / regime
                mdir.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, mdir / f"{kind}__seed{seed}.joblib")
            IO.save_cost(kind, seed, regime, {
                "model": kind, "family": "classical", "seed": seed, "regime": regime,
                **info, "tuning_log": log,
                "latency_ms_per_email_cpu": latency_ms(model, sample),
                "model_size_mb": size_mb,
                "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                "n_train": len(train),
            }, results)
            print(f"[{regime}] {kind} seed={seed} val_f1={info['val_f1']:.4f} params={info['best_params']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["nb", "lr", "svm", "xgb"], choices=list(GRIDS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(IO.SEEDS))
    ap.add_argument("--tests", nargs="+", default=["test_id", "test_llm", "test_seed"])
    ap.add_argument("--augment", action="store_true", help="E4: add the PhishFuzzer augmentation pool to training")
    ap.add_argument("--processed", type=Path, default=IO.PROCESSED)
    ap.add_argument("--results", type=Path, default=IO.RESULTS)
    a = ap.parse_args()
    run(a.models, a.seeds, a.augment, a.tests, a.processed, a.results)


def load_model(path):
    """Load a saved classical model.

    Older files were pickled while this module ran as __main__ (python -m), so the
    classes are registered on __main__ as well before unpickling.
    """
    import __main__

    for name in ("ClassicalModel", "FeatureSpace", "Matrices"):
        if not hasattr(__main__, name):
            setattr(__main__, name, globals()[name])
    return joblib.load(path)


if __name__ == "__main__":
    # import the package module so pickled models refer to phishbench.classical, not __main__
    from phishbench.classical import main as _main

    _main()
