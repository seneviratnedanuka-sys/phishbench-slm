"""Load the raw corpora into one common table.

Every loader returns a DataFrame with the columns
    id, subject, body, label, source, origin, group
where label is 1 for malicious (phishing) and 0 for legitimate, origin is
"human" or "llm", and group links LLM rewrites to the seed email they came from.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

COMMON_COLUMNS = ["id", "subject", "body", "label", "source", "origin", "group"]


def _find(cols: list[str], *names: str) -> str | None:
    lower = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def load_curated_csv(path: str | Path) -> pd.DataFrame:
    """Load one curated CSV from Champa, Rabbi and Zibran (2024).

    The files share a format: subject, body and label (1 = phishing/spam,
    0 = legitimate), with sender, receiver, date and urls in some files.
    Column names are matched without case so small differences do not matter.
    """
    path = Path(path)
    df = pd.read_csv(path, encoding_errors="replace", on_bad_lines="skip", low_memory=False)
    cols = list(df.columns)
    subj = _find(cols, "subject")
    body = _find(cols, "body", "text", "message", "text_combined", "email text", "content")
    lab = _find(cols, "label", "class", "is_phishing", "email type")
    if body is None or lab is None:
        raise ValueError(f"{path.name}: could not find body/label columns in {cols}")
    labels = df[lab]
    if labels.dtype == object:
        mapped = labels.astype(str).str.strip().str.lower().map(
            {"1": 1, "0": 0, "phishing": 1, "phishing email": 1, "spam": 1,
             "legitimate": 0, "safe email": 0, "ham": 0}
        )
    else:
        mapped = labels
    out = pd.DataFrame({
        "subject": df[subj].fillna("").astype(str) if subj else "",
        "body": df[body].fillna("").astype(str),
        "label": pd.to_numeric(mapped, errors="coerce"),
    })
    out = out.dropna(subset=["label"])
    out["label"] = out["label"].astype(int)
    out = out[out["label"].isin([0, 1])]
    source = path.stem
    out["source"] = source
    out["origin"] = "human"
    out["id"] = [f"{source}-{i}" for i in range(len(out))]
    out["group"] = out["id"]
    return out[COMMON_COLUMNS].reset_index(drop=True)


def load_curated_dir(folder: str | Path, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    folder = Path(folder)
    frames = []
    for p in sorted(folder.glob("*.csv")):
        if p.stem in exclude:
            continue
        frames.append(load_curated_csv(p))
    if not frames:
        raise FileNotFoundError(f"No curated CSV files found in {folder}")
    return pd.concat(frames, ignore_index=True)


PF_LABELS = {"phishing": 1, "valid": 0, "spam": None}


def load_phishfuzzer(path: str | Path, spam_as: str = "drop", english_only: bool = True) -> pd.DataFrame:
    """Load PhishFuzzer (Toth, Bisztray and Gruschka, 2025) LLM-generated emails.

    spam_as: "drop" (default) keeps the task as phishing vs legitimate;
             "positive" counts spam as malicious; "negative" counts it as legitimate.
    Each email's group is its Original_ID, so all rewrites of one seed email
    stay on the same side of any split (no leakage between pool and test).
    """
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    df = pd.DataFrame(records)
    t = df["Type"].astype(str).str.strip().str.lower()
    spam_map = {"drop": None, "positive": 1, "negative": 0}[spam_as]
    label = t.map({"phishing": 1, "valid": 0, "spam": spam_map})
    out = pd.DataFrame({
        "subject": df.get("Subject", "").fillna("").astype(str),
        "body": df.get("Body", "").fillna("").astype(str),
        "label": label,
        "source": "PhishFuzzer",
        "origin": df.get("Created by", "LLM").astype(str).str.lower().map(lambda x: "llm" if x == "llm" else "human"),
        "group": "pf-" + df["Original_ID"].astype(str),
        "id": "pf-" + df["No."].astype(str),
        "language": df.get("Language", "en"),
        "length_type": df.get("Length_Type"),
        "entity_type": df.get("Entity_Type"),
    })
    out = out.dropna(subset=["label"])
    if english_only:
        out = out[out["language"].astype(str) == "en"]
    out["label"] = out["label"].astype(int)
    return out.reset_index(drop=True)


def load_phishfuzzer_seeds(path: str | Path, spam_as: str = "drop", english_only: bool = True) -> pd.DataFrame:
    """The human-written seed emails PhishFuzzer's LLM rewrites were made from.

    Used twice: (1) to remove these emails from the curated corpora (leakage
    control) and (2) as test_seed, a human-written control set that is matched
    one-to-one with the seed groups in test_llm.
    """
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    df = pd.DataFrame(records)
    t = df["Type"].astype(str).str.strip().str.lower()
    spam_map = {"drop": None, "positive": 1, "negative": 0}[spam_as]
    out = pd.DataFrame({
        "subject": df.get("Subject", "").fillna("").astype(str),
        "body": df.get("Body", "").fillna("").astype(str),
        "label": t.map({"phishing": 1, "valid": 0, "spam": spam_map}),
        "source": "PhishFuzzer-seed",
        "origin": "human",
        "group": "pf-" + df["Original_ID"].astype(str),
        "id": "pfs-" + df["No."].astype(str),
        "language": df.get("Language", "en"),
    })
    if english_only:
        out = out[out["language"].astype(str) == "en"]
    return out.reset_index(drop=True)
