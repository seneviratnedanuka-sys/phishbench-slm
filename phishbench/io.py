"""Shared paths and the prediction file format used by both model families.

Every model, classical or SLM, writes one CSV per (model, seed, test set, training regime):
    results/predictions/<regime>/<model>__seed<seed>__<test>.csv
with columns id, y_true, prob (probability of phishing). evaluate.py reads only
these files, so both families are scored by exactly the same code.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed")
RESULTS = Path("results")
SEEDS = (13, 42, 2027)


def load_split(name: str, processed: Path = PROCESSED) -> pd.DataFrame:
    return pd.read_parquet(processed / f"{name}.parquet")


def pred_path(model: str, seed: int, test: str, regime: str = "base", results: Path = RESULTS) -> Path:
    p = results / "predictions" / regime / f"{model}__seed{seed}__{test}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_predictions(df: pd.DataFrame, probs, model: str, seed: int, test: str,
                     regime: str = "base", results: Path = RESULTS) -> Path:
    out = pd.DataFrame({"id": df["id"].values, "y_true": df["label"].values.astype(int), "prob": probs})
    p = pred_path(model, seed, test, regime, results)
    out.to_csv(p, index=False)
    return p


def save_cost(model: str, seed: int, regime: str, record: dict, results: Path = RESULTS) -> None:
    p = results / "cost" / regime / f"{model}__seed{seed}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2))
