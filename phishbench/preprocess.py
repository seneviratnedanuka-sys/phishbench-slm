"""Build the fixed, versioned experiment splits (Part B, step B3).

Outputs in data/processed/:
    train.parquet      70% of curated human-written email
    val.parquet        10%  (all tuning happens here)
    test_id.parquet    20%  in-distribution test
    test_llm.parquet   PhishFuzzer LLM-written phishing + legitimate, half of the seed groups
    test_seed.parquet  the human-written originals of those same seed groups (matched control)
    aug_pool.parquet   the other half of the PhishFuzzer groups, used only in E4
    manifest.json      row counts, class balance and SHA-256 hash of every file
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import data as D
from .text import clean, join_subject_body, normalise_for_dedup


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    subj = df["subject"].map(clean)
    body = df["body"].map(clean)
    df["text"] = [join_subject_body(s, b) for s, b in zip(subj, body)]
    df["norm"] = df["text"].map(normalise_for_dedup)
    return df


def drop_short_and_exact_dups(df: pd.DataFrame, min_words: int = 3) -> tuple[pd.DataFrame, dict]:
    stats = {"input": len(df)}
    df = df[df["norm"].str.split().str.len() >= min_words]
    stats["after_min_length"] = len(df)
    # an identical text with conflicting labels is ambiguous: drop all copies
    conflict = df.groupby("norm")["label"].nunique()
    bad = set(conflict[conflict > 1].index)
    df = df[~df["norm"].isin(bad)]
    stats["dropped_label_conflicts"] = int(stats["after_min_length"] - len(df))
    df = df.drop_duplicates("norm")
    stats["after_exact_dedup"] = len(df)
    return df, stats


def _minhash(tokens: list[str], num_perm: int):
    from datasketch import MinHash

    m = MinHash(num_perm=num_perm, seed=13)
    shingles = {" ".join(tokens[i:i + 3]) for i in range(max(1, len(tokens) - 2))}
    m.update_batch([s.encode("utf8") for s in shingles])
    return m


def near_dup_mask(texts: list[str], threshold: float = 0.9, num_perm: int = 64,
                  reference: list[str] | None = None) -> np.ndarray:
    """True for rows that are near-duplicates (Jaccard >= threshold on word 3-grams).

    Without `reference`, the first copy of each near-duplicate cluster is kept.
    With `reference`, a row is flagged when it is near any reference text
    (used to remove curated emails that PhishFuzzer used as seeds).
    """
    from datasketch import MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    flags = np.zeros(len(texts), dtype=bool)
    if reference is not None:
        for j, t in enumerate(reference):
            toks = t.split()
            if len(toks) >= 3:
                lsh.insert(f"r{j}", _minhash(toks, num_perm))
        for i, t in enumerate(texts):
            toks = t.split()
            if len(toks) >= 3 and lsh.query(_minhash(toks, num_perm)):
                flags[i] = True
        return flags
    for i, t in enumerate(texts):
        toks = t.split()
        if len(toks) < 3:
            continue
        m = _minhash(toks, num_perm)
        if lsh.query(m):
            flags[i] = True
        else:
            lsh.insert(f"t{i}", m)
    return flags


def english_mask(texts: list[str], seed: int = 0) -> np.ndarray:
    try:
        from langdetect import DetectorFactory, detect
    except ImportError:  # pragma: no cover
        return np.ones(len(texts), dtype=bool)
    DetectorFactory.seed = seed
    out = np.zeros(len(texts), dtype=bool)
    for i, t in enumerate(texts):
        sample = " ".join(w for w in t.split()[:120] if not w.startswith("<"))
        try:
            out[i] = detect(sample) == "en" if len(sample) > 20 else True
        except Exception:
            out[i] = True
    return out


def build(curated_dir: Path, phishfuzzer_dir: Path, out_dir: Path, seed: int = 42,
          max_curated: int | None = None, language_filter: bool = True,
          near_dup: bool = True, pf_spam_as: str = "drop", exclude: tuple = ()) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"seed": seed}

    # ---------- human-written curated corpora ----------
    cur = D.load_curated_dir(curated_dir, exclude=tuple(exclude))
    report["curated_excluded"] = list(exclude)
    report["curated_raw_by_source"] = cur["source"].value_counts().to_dict()
    if max_curated and len(cur) > max_curated:
        cur = cur.groupby(["source", "label"], group_keys=False).apply(
            lambda g: g.sample(frac=max_curated / len(cur), random_state=seed))
    cur = add_text(cur)
    cur, s = drop_short_and_exact_dups(cur)
    report["curated_cleaning"] = s
    if language_filter:
        keep = english_mask(cur["text"].tolist(), seed)
        report["curated_cleaning"]["dropped_non_english"] = int((~keep).sum())
        cur = cur[keep]
    if near_dup:
        dup = near_dup_mask(cur["norm"].tolist())
        report["curated_cleaning"]["dropped_near_duplicates"] = int(dup.sum())
        cur = cur[~dup]

    # ---------- LLM-generated PhishFuzzer ----------
    pf_file = phishfuzzer_dir / "PhishFuzzer_emails_entity_rephrased_v1.json"
    seed_file = phishfuzzer_dir / "PhishFuzzer_emails_original_seed_v1.json"
    pf = D.load_phishfuzzer(pf_file, spam_as=pf_spam_as)
    pf = pf[pf["origin"] == "llm"]
    pf = add_text(pf)
    pf, s = drop_short_and_exact_dups(pf)
    report["phishfuzzer_cleaning"] = s

    # ---------- leakage control: curated emails that PhishFuzzer used as seeds ----------
    seeds_all = add_text(D.load_phishfuzzer_seeds(seed_file, english_only=False))
    exact = cur["norm"].isin(set(seeds_all["norm"]))
    near = near_dup_mask(cur["norm"].tolist(), threshold=0.8, reference=seeds_all["norm"].tolist())
    leak = exact.values | near
    report["curated_cleaning"]["dropped_phishfuzzer_seed_overlap"] = int(leak.sum())
    cur = cur[~leak]

    # ---------- splits ----------
    strat = cur["source"] + "_" + cur["label"].astype(str)
    train, rest = train_test_split(cur, test_size=0.30, stratify=strat, random_state=seed)
    strat_rest = rest["source"] + "_" + rest["label"].astype(str)
    val, test_id = train_test_split(rest, test_size=2 / 3, stratify=strat_rest, random_state=seed)

    groups = np.array(sorted(pf["group"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    half = set(groups[: len(groups) // 2])
    aug_pool = pf[pf["group"].isin(half)]
    test_llm = pf[~pf["group"].isin(half)]
    # human-written originals of the test_llm seed groups: a matched control set, so that
    # recall on test_seed vs test_llm isolates the effect of LLM rewriting from corpus shift
    seeds = seeds_all.dropna(subset=["label"])
    seeds = seeds[(seeds["language"].astype(str) == "en") & seeds["group"].isin(set(test_llm["group"]))]
    seeds = seeds[seeds["norm"].str.split().str.len() >= 3].drop_duplicates("norm").copy()
    seeds["label"] = seeds["label"].astype(int)
    test_seed = seeds

    cols = ["id", "text", "label", "source", "origin", "group"]
    extra = ["length_type", "entity_type"]
    files = {
        "train": train[cols], "val": val[cols], "test_id": test_id[cols],
        "test_llm": test_llm[cols + extra], "test_seed": test_seed[cols], "aug_pool": aug_pool[cols + extra],
    }
    report["splits"] = {}
    for name, frame in files.items():
        p = out_dir / f"{name}.parquet"
        frame.reset_index(drop=True).to_parquet(p, index=False)
        report["splits"][name] = {
            "rows": int(len(frame)),
            "phishing": int(frame["label"].sum()),
            "legitimate": int((frame["label"] == 0).sum()),
            "sha256": sha256(p),
        }
    assert not set(aug_pool["group"]) & set(test_llm["group"]), "group leakage between aug_pool and test_llm"
    assert not set(train["norm"]) & set(test_id["norm"]), "exact duplicate between train and test"
    assert not set(train["norm"]) & set(test_seed["norm"]), "seed email left in training data"
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2, default=int))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curated", type=Path, default=Path("data/raw/curated"))
    ap.add_argument("--phishfuzzer", type=Path, default=Path("data/raw/phishfuzzer"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-curated", type=int, default=None, help="stratified subsample for quick runs")
    ap.add_argument("--no-language-filter", action="store_true")
    ap.add_argument("--no-near-dup", action="store_true")
    ap.add_argument("--pf-spam-as", choices=["drop", "positive", "negative"], default="drop")
    ap.add_argument("--exclude", nargs="*", default=["Nigerian_Fraud", "Nazario"],
                    help="curated files to leave out (by name without .csv); by default the phishing-only "
                         "Nazario and Nigerian_Fraud files, whose emails are also in the balanced *_5 versions")
    a = ap.parse_args()
    rep = build(a.curated, a.phishfuzzer, a.out, a.seed, a.max_curated,
                not a.no_language_filter, not a.no_near_dup, a.pf_spam_as, a.exclude)
    print(json.dumps(rep["splits"], indent=2))


if __name__ == "__main__":
    main()
