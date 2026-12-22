"""Explainability (experiment E6, Part B B7).

For the best classical model and the best SLM, explain 100 test emails, sampled
evenly across true positives, true negatives, false positives and false negatives.
SHAP (Lundberg and Lee, 2017) with a text masker and LIME (Ribeiro, Singh and
Guestrin, 2016) are both model-agnostic, so the two families are explained the
same way.

The output CSV has an empty `cue_type` column. Code each top token by hand as
`genuine` (a real phishing signal, e.g. a credential request) or `spurious`
(e.g. a date, signature or corpus artefact). That manual coding is part of the
analysis in Chapter 5.

    python -m phishbench.explain --model lr --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import io as IO


def sample_cases(test: pd.DataFrame, probs: np.ndarray, n: int = 100, seed: int = 7) -> pd.DataFrame:
    df = test.copy()
    df["prob"] = probs
    pred = probs >= 0.5
    y = df["label"].values == 1
    df["outcome"] = np.select([y & pred, ~y & ~pred, ~y & pred, y & ~pred], ["TP", "TN", "FP", "FN"], default="?")
    per = n // 4
    parts, short = [], 0
    for o in ("TP", "TN", "FP", "FN"):
        g = df[df["outcome"] == o]
        take = min(per, len(g))
        short += per - take
        parts.append(g.sample(n=take, random_state=seed))
    picked = pd.concat(parts)
    if short:  # fewer errors than needed: top up with correct predictions
        rest = df[~df["id"].isin(picked["id"]) & df["outcome"].isin(["TP", "TN"])]
        picked = pd.concat([picked, rest.sample(n=min(short, len(rest)), random_state=seed)])
    return picked.reset_index(drop=True)


def _truncate(text: str, max_words: int) -> str:
    w = text.split()
    return " ".join(w[:max_words])


def explain(predict, model: str, seed: int, processed: Path, results: Path, n: int = 100,
            top_k: int = 5, max_words: int = 150, methods=("lime", "shap")) -> pd.DataFrame:
    test = IO.load_split("test_id", processed)
    preds = pd.read_csv(IO.pred_path(model, seed, "test_id", "base", results)).set_index("id").loc[test["id"], "prob"].values
    cases = sample_cases(test, preds, n)
    rows = []
    f2 = lambda texts: np.column_stack([1 - predict(list(texts)), predict(list(texts))])
    lime_exp = shap_exp = None
    if "lime" in methods:
        from lime.lime_text import LimeTextExplainer

        lime_exp = LimeTextExplainer(class_names=["legitimate", "phishing"], random_state=seed)
    if "shap" in methods:
        import shap

        shap_exp = shap.Explainer(lambda t: predict(list(t)), shap.maskers.Text(r"\W+"), silent=True)
    for c in cases.itertuples():
        text = _truncate(c.text, max_words)
        if lime_exp is not None:
            e = lime_exp.explain_instance(text, f2, num_features=top_k, num_samples=500)
            for rank, (tok, w) in enumerate(e.as_list(), 1):
                rows.append({"id": c.id, "model": model, "seed": seed, "method": "lime", "outcome": c.outcome,
                             "prob": c.prob, "rank": rank, "token": tok, "weight": w, "cue_type": ""})
        if shap_exp is not None:
            sv = shap_exp([text], max_evals=300)
            vals, toks = sv.values[0], sv.data[0]
            for rank, i in enumerate(np.argsort(-np.abs(vals))[:top_k], 1):
                rows.append({"id": c.id, "model": model, "seed": seed, "method": "shap", "outcome": c.outcome,
                             "prob": c.prob, "rank": rank, "token": str(toks[i]).strip(), "weight": float(vals[i]),
                             "cue_type": ""})
    out = pd.DataFrame(rows)
    p = results / "explanations" / f"{model}__seed{seed}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    cases[["id", "outcome", "prob", "text"]].to_csv(p.with_name(f"{model}__seed{seed}__cases.csv"), index=False)
    return out


def main() -> None:
    import joblib

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--methods", nargs="+", default=["lime", "shap"])
    ap.add_argument("--processed", type=Path, default=IO.PROCESSED)
    ap.add_argument("--results", type=Path, default=IO.RESULTS)
    a = ap.parse_args()
    folder = a.results / "models" / "base"
    if a.model in ("distilbert", "qwen"):
        from .slm import load_trained
        predict = load_trained(a.model, folder / f"{a.model}__seed{a.seed}").predict_proba
    else:
        from .classical import load_model
        predict = load_model(folder / f"{a.model}__seed{a.seed}.joblib").predict_proba
    out = explain(predict, a.model, a.seed, a.processed, a.results, a.n, methods=a.methods)
    print(out.groupby(["method", "outcome"]).size())


if __name__ == "__main__":
    main()
