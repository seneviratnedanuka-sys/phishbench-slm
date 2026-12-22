"""Score every prediction file and test hypotheses H1-H4 (Part A 3.1, Part B B6).

Reads results/predictions/**, results/cost/** and results/attacks/** and writes
results/tables/*.csv plus results/tables/summary.md.

    python -m phishbench.evaluate
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import io as IO

FAMILY = {"nb": "classical", "lr": "classical", "svm": "classical", "xgb": "classical",
          "distilbert": "slm", "qwen": "slm"}
NAME = {"nb": "Naive Bayes", "lr": "Logistic Regression", "svm": "Linear SVM", "xgb": "XGBoost",
        "distilbert": "DistilBERT", "qwen": "Qwen2.5-0.5B (LoRA)"}
PRED_RE = re.compile(r"(?P<model>.+)__seed(?P<seed>\d+)__(?P<test>.+)\.csv$")


# ---------------------------------------------------------------- metrics
def metrics(y, p, thr: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p >= thr).astype(int)
    neg = (y == 0)
    out = {
        "n": len(y), "n_phishing": int(y.sum()),
        "accuracy": float((yhat == y).mean()),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "fpr": float(yhat[neg].mean()) if neg.any() else np.nan,
    }
    both = len(np.unique(y)) == 2
    out["roc_auc"] = float(roc_auc_score(y, p)) if both else np.nan
    out["pr_auc"] = float(average_precision_score(y, p)) if both else np.nan
    return out


def mcnemar(y, p_a, p_b, thr: float = 0.5) -> dict:
    """McNemar's test on paired predictions (Dietterich, 1998).

    Exact binomial test when the discordant count is below 25, otherwise the
    chi-squared version with continuity correction.
    """
    y = np.asarray(y)
    ca, cb = (np.asarray(p_a) >= thr) == y, (np.asarray(p_b) >= thr) == y
    b = int(np.sum(ca & ~cb))   # A right, B wrong
    c = int(np.sum(~ca & cb))   # A wrong, B right
    if b + c == 0:
        return {"b": b, "c": c, "stat": 0.0, "p": 1.0, "test": "none"}
    if b + c < 25:
        return {"b": b, "c": c, "stat": np.nan, "p": float(binomtest(b, b + c, 0.5).pvalue), "test": "exact"}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "stat": float(stat), "p": float(chi2.sf(stat, 1)), "test": "chi2_cc"}


def bootstrap_diff(y, p_a, p_b, fn, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap of fn(A) - fn(B) on the same emails; returns (diff, lo95, hi95)."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    n = len(y)
    diff = fn(y, p_a) - fn(y, p_b)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        boots.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(diff), float(lo), float(hi)


def bootstrap_drop_diff(yid, pa_id, pb_id, yllm, pa_llm, pb_llm, n_boot: int = 1000, seed: int = 0):
    """H2: (recall drop of A) - (recall drop of B), resampling each test set independently."""
    rec = lambda y, p: recall_score(y, p >= 0.5, zero_division=0)
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(a) for a in (yid, pa_id, pb_id, yllm, pa_llm, pb_llm)]
    yid, pa_id, pb_id, yllm, pa_llm, pb_llm = arrs

    def stat(i, j):
        drop_a = rec(yid[i], pa_id[i]) - rec(yllm[j], pa_llm[j])
        drop_b = rec(yid[i], pb_id[i]) - rec(yllm[j], pb_llm[j])
        return drop_a - drop_b

    full = stat(np.arange(len(yid)), np.arange(len(yllm)))
    boots = [stat(rng.integers(0, len(yid), len(yid)), rng.integers(0, len(yllm), len(yllm))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(full), float(lo), float(hi)


def two_proportion_z(s1: int, n1: int, s2: int, n2: int) -> dict:
    from statsmodels.stats.proportion import proportions_ztest

    if n1 == 0 or n2 == 0:
        return {"z": np.nan, "p": np.nan}
    z, p = proportions_ztest([s1, s2], [n1, n2])
    return {"z": float(z), "p": float(p)}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ---------------------------------------------------------------- loading
def load_predictions(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "predictions").glob("*/*.csv")):
        m = PRED_RE.match(f.name)
        if not m:
            continue
        rows.append({"regime": f.parent.name, "model": m["model"], "seed": int(m["seed"]),
                     "test": m["test"], "path": f})
    return pd.DataFrame(rows)


def load_costs(results: Path) -> pd.DataFrame:
    recs = [json.loads(f.read_text()) for f in sorted((results / "cost").glob("*/*.json"))]
    return pd.DataFrame(recs)


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path).sort_values("id").reset_index(drop=True)


# ---------------------------------------------------------------- main analysis
def per_source(index: pd.DataFrame, processed: Path) -> pd.DataFrame:
    """Recall and FPR on test_id broken down by source corpus.

    Some corpora are phishing-only, so a model could score well by learning which
    corpus an email came from (Bhuiyan and Bhuiyan, 2026). Large differences
    between corpora are a warning sign of such artefact learning.
    """
    f = processed / "test_id.parquet"
    if not f.exists():
        return pd.DataFrame()
    src = pd.read_parquet(f, columns=["id", "source"])
    rows = []
    for r in index[(index.test == "test_id")].itertuples():
        d = _read(r.path).merge(src, on="id")
        for source, g in d.groupby("source"):
            m = metrics(g["y_true"], g["prob"])
            rows.append({"regime": r.regime, "model": r.model, "seed": r.seed, "source": source,
                         "n": m["n"], "n_phishing": m["n_phishing"], "recall": m["recall"], "fpr": m["fpr"]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.groupby(["regime", "model", "source"])[["n", "n_phishing", "recall", "fpr"]].mean().round(4).reset_index()


def evaluate(results: Path, processed: Path = IO.PROCESSED) -> dict:
    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    index = load_predictions(results)
    if index.empty:
        raise SystemExit("No prediction files found in results/predictions/")

    # per-run metrics
    per_run = []
    for r in index.itertuples():
        d = _read(r.path)
        per_run.append({"regime": r.regime, "model": r.model, "family": FAMILY.get(r.model, "?"),
                        "seed": r.seed, "test": r.test, **metrics(d["y_true"], d["prob"])})
    per_run = pd.DataFrame(per_run)
    per_run.to_csv(tables / "metrics_per_run.csv", index=False)

    agg = (per_run.groupby(["regime", "test", "family", "model"])
           [["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "accuracy"]]
           .agg(["mean", "std"]).round(4))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(tables / "metrics_mean_sd.csv", index=False)

    costs = load_costs(results)
    out = {"per_run": per_run, "agg": agg, "costs": costs}
    src_table = per_source(index, processed)
    if not src_table.empty:
        src_table.to_csv(tables / "per_source_test_id.csv", index=False)

    # choose the best model of each family by VALIDATION F1 (never by test score)
    base_costs = costs[costs["regime"] == "base"] if not costs.empty else costs
    best = {}
    if not base_costs.empty:
        val = base_costs.groupby(["family", "model"])["val_f1"].mean().reset_index()
        for fam in ("classical", "slm"):
            v = val[val["family"] == fam]
            if len(v):
                best[fam] = v.sort_values("val_f1", ascending=False).iloc[0]["model"]
    out["best"] = best
    hyp = []

    base = index[index["regime"] == "base"]
    seeds = sorted(base["seed"].unique())

    def pair(model_a, model_b, test, seed, regime_a="base", regime_b="base"):
        fa = index[(index.model == model_a) & (index.test == test) & (index.seed == seed) & (index.regime == regime_a)]
        fb = index[(index.model == model_b) & (index.test == test) & (index.seed == seed) & (index.regime == regime_b)]
        if fa.empty or fb.empty:
            return None
        a, b = _read(fa.iloc[0].path), _read(fb.iloc[0].path)
        assert (a["id"].values == b["id"].values).all(), "prediction files cover different emails"
        return a["y_true"].values, a["prob"].values, b["prob"].values

    f1_fn = lambda y, p: f1_score(y, p >= 0.5, zero_division=0)
    rec_fn = lambda y, p: recall_score(y, p >= 0.5, zero_division=0)

    if "classical" in best and "slm" in best:
        s, c = best["slm"], best["classical"]
        # H1: F1 on in-distribution test
        for seed in seeds:
            pr = pair(s, c, "test_id", seed)
            if pr:
                y, ps, pc = pr
                mc = mcnemar(y, ps, pc)
                d, lo, hi = bootstrap_diff(y, ps, pc, f1_fn, seed=seed)
                hyp.append({"hypothesis": "H1", "seed": seed, "comparison": f"{s} vs {c}", "test": "test_id",
                            "effect": "F1 difference", "estimate": d, "ci_lo": lo, "ci_hi": hi,
                            "p": mc["p"], "detail": f"McNemar b={mc['b']} c={mc['c']} ({mc['test']})"})
        # H2: recall drop from ID to LLM
        for seed in seeds:
            pid, pllm = pair(s, c, "test_id", seed), pair(s, c, "test_llm", seed)
            if pid and pllm:
                d, lo, hi = bootstrap_drop_diff(pid[0], pid[1], pid[2], pllm[0], pllm[1], pllm[2], seed=seed)
                # one-sided: H2 is supported when the SLM's drop is smaller (difference < 0)
                hyp.append({"hypothesis": "H2", "seed": seed, "comparison": f"{s} vs {c}",
                            "test": "test_id -> test_llm", "effect": "recall drop (SLM) - recall drop (classical)",
                            "estimate": d, "ci_lo": lo, "ci_hi": hi, "p": np.nan,
                            "detail": "supported if the CI is entirely below 0"})
            # matched control: the same seed messages before and after LLM rewriting,
            # which separates the LLM-writing effect from moving to a new corpus
            pseed = pair(s, c, "test_seed", seed)
            if pseed and pllm:
                d, lo, hi = bootstrap_drop_diff(pseed[0], pseed[1], pseed[2], pllm[0], pllm[1], pllm[2], seed=seed)
                hyp.append({"hypothesis": "H2", "seed": seed, "comparison": f"{s} vs {c}",
                            "test": "test_seed -> test_llm (matched)",
                            "effect": "recall drop (SLM) - recall drop (classical)",
                            "estimate": d, "ci_lo": lo, "ci_hi": hi, "p": np.nan,
                            "detail": "same seed messages before/after LLM rewriting; supported if CI < 0"})

    # H3: attack success rates
    att_files = sorted((results / "attacks").glob("*/*.csv"))
    if att_files:
        from .attack import summarise

        att = pd.concat([pd.read_csv(f) for f in att_files], ignore_index=True)
        summ = summarise(att)
        summ["family"] = summ["model"].map(FAMILY)
        summ.to_csv(tables / "attacks.csv", index=False)
        out["attacks"] = summ
        if "classical" in best and "slm" in best:
            for (seed, recipe), g in summ.groupby(["seed", "recipe"]):
                a = g[g.model == best["slm"]]
                b = g[g.model == best["classical"]]
                if len(a) and len(b):
                    a, b = a.iloc[0], b.iloc[0]
                    z = two_proportion_z(int(a.successful), int(a.successful + a.failed),
                                         int(b.successful), int(b.successful + b.failed))
                    hyp.append({"hypothesis": "H3", "seed": seed, "comparison": f"{best['slm']} vs {best['classical']}",
                                "test": recipe, "effect": "attack success rate difference",
                                "estimate": float(a.attack_success_rate - b.attack_success_rate),
                                "ci_lo": np.nan, "ci_hi": np.nan, "p": z["p"], "detail": f"z={z['z']:.3f}"})

    # H4: augmentation effect for every model that has both regimes
    aug = index[index["regime"] == "augmented"]
    for model in sorted(aug["model"].unique()):
        for seed in sorted(aug[aug.model == model]["seed"].unique()):
            pr = pair(model, model, "test_llm", seed, "augmented", "base")
            pid = pair(model, model, "test_id", seed, "augmented", "base")
            if not pr:
                continue
            y, pa, pb = pr
            # H4 is about RECALL, so McNemar is run on the phishing emails only;
            # changes on legitimate emails are reported separately as an FPR change
            pos = y == 1
            mc = mcnemar(y[pos], pa[pos], pb[pos])
            d, lo, hi = bootstrap_diff(y, pa, pb, rec_fn, seed=seed)
            neg_llm = y == 0
            fpr_llm_change = float((pa[neg_llm] >= 0.5).mean() - (pb[neg_llm] >= 0.5).mean())
            fpr_change = np.nan
            if pid:
                yi, pai, pbi = pid
                neg = yi == 0
                fpr_change = float((pai[neg] >= 0.5).mean() - (pbi[neg] >= 0.5).mean())
            hyp.append({"hypothesis": "H4", "seed": seed, "comparison": f"{model}: augmented vs base",
                        "test": "test_llm", "effect": "recall change", "estimate": d, "ci_lo": lo, "ci_hi": hi,
                        "p": mc["p"], "detail": f"FPR change on test_id legitimate = {fpr_change:+.4f} "
                                                f"(limit +0.01); FPR change on LLM legitimate = {fpr_llm_change:+.4f}; "
                                                f"McNemar on phishing only b={mc['b']} c={mc['c']}"})

    hyp = pd.DataFrame(hyp)
    if not hyp.empty:
        hyp["p_holm"] = np.nan
        for h, g in hyp.groupby("hypothesis"):
            ok = g["p"].notna()
            if ok.any():
                hyp.loc[g.index[ok], "p_holm"] = holm(g.loc[ok, "p"].tolist())
        hyp.to_csv(tables / "hypotheses.csv", index=False)
        out["decisions"] = decisions(hyp)
        out["decisions"].to_csv(tables / "hypothesis_decisions.csv", index=False)
    out["hypotheses"] = hyp

    if not costs.empty:
        keep = [c for c in ["regime", "model", "family", "seed", "n_train", "val_f1", "train_seconds",
                            "latency_ms_per_email_cpu", "latency_ms_per_email_gpu", "peak_gpu_mem_gb",
                            "model_size_mb", "params_total", "params_trainable"] if c in costs.columns]
        costs[keep].to_csv(tables / "cost.csv", index=False)

    write_summary(out, tables / "summary.md")
    return out


def decisions(hyp: pd.DataFrame) -> pd.DataFrame:
    """Apply the decision rule from Chapter 3.6.

    H1, H3, H4: reject H0 only if the Holm-adjusted p-value is below 0.05 for every seed
    (and, for H4, the FPR rise on legitimate email is at most one percentage point).
    H2: supported only if the 95% CI of the drop difference is entirely below zero for every seed.
    """
    rows = []
    for (h, comp, test), g in hyp.groupby(["hypothesis", "comparison", "test"]):
        if h == "H2":
            ok = bool((g["ci_hi"] < 0).all())
            rule = "CI entirely below 0 in every seed"
        else:
            ok = bool((g["p_holm"] < 0.05).all())
            if h in ("H1", "H3"):
                # the difference must also point in the hypothesised direction
                ok = ok and bool((g["estimate"] > 0).all() if h == "H1" else (g["estimate"] < 0).all())
            if h == "H4":
                fpr = g["detail"].str.extract(r"= ([+-][0-9.]+)")[0].astype(float)
                ok = ok and bool((g["estimate"] > 0).all()) and bool((fpr <= 0.01).all())
            rule = "Holm p < 0.05 in every seed, in the hypothesised direction"
        rows.append({"hypothesis": h, "comparison": comp, "test": test, "seeds": len(g),
                     "mean_estimate": g["estimate"].mean(), "decision": "reject H0" if ok else "do not reject H0",
                     "rule": rule})
    return pd.DataFrame(rows)


def write_summary(out: dict, path: Path) -> None:
    lines = ["# PhishBench-SLM results summary", ""]
    if out.get("best"):
        lines += ["Best model per family (chosen by validation F1): "
                  + ", ".join(f"{k}: {NAME.get(v, v)}" for k, v in out["best"].items()), ""]
    agg = out["agg"]
    for (regime, test), g in agg.groupby(["regime", "test"]):
        lines += [f"## {test} ({regime} training)", "",
                  "| Model | Family | Precision | Recall | F1 | FPR | ROC-AUC |", "|---|---|---|---|---|---|---|"]
        for r in g.sort_values("f1_mean", ascending=False).itertuples():
            fmt = lambda m, s: f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}"
            lines.append(f"| {NAME.get(r.model, r.model)} | {r.family} | {fmt(r.precision_mean, r.precision_std)} | "
                         f"{fmt(r.recall_mean, r.recall_std)} | {fmt(r.f1_mean, r.f1_std)} | "
                         f"{fmt(r.fpr_mean, r.fpr_std)} | {fmt(r.roc_auc_mean, r.roc_auc_std)} |")
        lines.append("")
    hyp = out.get("hypotheses")
    if hyp is not None and not hyp.empty:
        lines += ["## Hypothesis tests", "", "| H | Seed | Comparison | Test | Estimate [95% CI] | p (Holm) | Detail |",
                  "|---|---|---|---|---|---|---|"]
        for r in hyp.itertuples():
            ci = "" if pd.isna(r.ci_lo) else f" [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
            p = "" if pd.isna(r.p_holm) else f"{r.p_holm:.4g}"
            lines.append(f"| {r.hypothesis} | {r.seed} | {r.comparison} | {r.test} | {r.estimate:+.4f}{ci} | {p} | {r.detail} |")
        lines.append("")
        dec = out.get("decisions")
        if dec is not None and not dec.empty:
            lines += ["## Decisions", "", "| H | Comparison | Test | Mean estimate | Decision |", "|---|---|---|---|---|"]
            for r in dec.itertuples():
                lines.append(f"| {r.hypothesis} | {r.comparison} | {r.test} | {r.mean_estimate:+.4f} | {r.decision} |")
            lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=IO.RESULTS)
    ap.add_argument("--processed", type=Path, default=IO.PROCESSED)
    a = ap.parse_args()
    evaluate(a.results, a.processed)
    print((a.results / "tables" / "summary.md").read_text())


if __name__ == "__main__":
    main()
