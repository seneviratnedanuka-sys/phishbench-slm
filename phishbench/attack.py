"""Adversarial robustness tests (experiment E3).

Three attack recipes, re-implemented so that exactly the same attack runs against
every model through its predict_proba(texts) function (a black-box, score-based
setting). They follow the published recipes as packaged in TextAttack
(Morris et al., 2020):

  deepwordbug  Gao et al. (2018): character swap / substitute / delete / insert,
               words ranked by importance, at most 30 character edits in total.
  textbugger   Li et al. (2019), character-level variant as in Kulal et al. (2025):
               insert space, delete, swap, visually similar substitution (o->0, l->1 ...).
               The original Universal Sentence Encoder check is replaced by a cap
               on the share of words changed (25%).
  pwws         Ren et al. (2019): WordNet synonym substitution ordered by
               word saliency x probability drop; at most 25% of words changed.

The goal is untargeted for the phishing class: turn a correctly detected phishing
email (prob >= 0.5) into one the model calls legitimate (prob < 0.5).
Placeholder tokens such as <URL> and stopwords are never changed.

Example (classical model saved by classical.py):
    python -m phishbench.attack --model lr --seed 42 --recipes deepwordbug textbugger pwws
"""
from __future__ import annotations

import argparse
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import io as IO

STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further had has have having he her
here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of
off on once only or other our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was we were what when where
which while who whom why will with you your yours yourself yourselves subject""".split())

HOMOGLYPHS = {"o": "0", "l": "1", "i": "1", "a": "@", "e": "3", "s": "5", "g": "9", "b": "6", "t": "7", "z": "2"}
WORD_RE = re.compile(r"\S+")

PredictFn = Callable[[list], np.ndarray]


@dataclass
class AttackResult:
    status: str            # "success", "failed" or "skipped" (already misclassified)
    orig_prob: float
    adv_prob: float
    adv_text: str
    n_queries: int
    words_changed: int
    n_words: int
    char_edits: int


class QueryCounter:
    def __init__(self, predict: PredictFn, batch: int = 64):
        self.predict, self.batch, self.n = predict, batch, 0

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.n += len(texts)
        out = [self.predict(texts[i:i + self.batch]) for i in range(0, len(texts), self.batch)]
        return np.concatenate(out) if out else np.zeros(0)


def _tokens(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in WORD_RE.finditer(text)]


def _core(word: str) -> tuple[str, str, str]:
    """Split leading/trailing punctuation so 'account,' -> ('', 'account', ',')."""
    m = re.match(r"^(\W*)(.*?)(\W*)$", word, flags=re.S)
    return m.group(1), m.group(2), m.group(3)


def _editable(word: str) -> bool:
    pre, core, post = _core(word)
    return (len(core) >= 3 and core.isalpha() and core.lower() not in STOPWORDS and "<" not in word)


def _rebuild(text: str, toks, replacements: dict[int, str]) -> str:
    parts, last = [], 0
    for i, (s, e, w) in enumerate(toks):
        parts.append(text[last:s])
        parts.append(replacements.get(i, w))
        last = e
    parts.append(text[last:])
    return "".join(parts)


def word_importance(text: str, toks, cand: list[int], q: QueryCounter, base: float) -> list[int]:
    """Leave-one-out importance: probability drop when the word is removed."""
    variants = [_rebuild(text, toks, {i: ""}) for i in cand]
    if not variants:
        return []
    drops = base - q(variants)
    return [cand[i] for i in np.argsort(-drops)]


# ---------- character transformations ----------
def char_candidates(core: str, rng: random.Random, recipe: str) -> list[tuple[str, int]]:
    """Candidate perturbed words with their character-edit cost."""
    out = []
    n = len(core)
    pos = list(range(1, n - 1)) or [0]
    for p in rng.sample(pos, min(3, len(pos))):
        if p + 1 < n:
            out.append((core[:p] + core[p + 1] + core[p] + core[p + 2:], 2))      # swap
        out.append((core[:p] + core[p + 1:], 1))                                  # delete
        if recipe == "deepwordbug":
            c = rng.choice("abcdefghijklmnopqrstuvwxyz")
            out.append((core[:p] + c + core[p + 1:], 1))                          # substitute
            out.append((core[:p] + rng.choice("abcdefghijklmnopqrstuvwxyz") + core[p:], 1))  # insert
        else:  # textbugger
            out.append((core[:p] + " " + core[p:], 1))                            # insert space
    if recipe == "textbugger":
        for p, ch in enumerate(core):
            if ch.lower() in HOMOGLYPHS:
                out.append((core[:p] + HOMOGLYPHS[ch.lower()] + core[p + 1:], 1))  # visual substitution
                break
    return [(w, c) for w, c in out if w and w != core]


_WORDNET = None


def synonyms(word: str, limit: int = 8) -> list[str]:
    global _WORDNET
    if _WORDNET is None:
        from nltk.corpus import wordnet as wn
        wn.synsets("test")  # raises LookupError early if WordNet data is missing
        _WORDNET = wn
    syns = []
    for s in _WORDNET.synsets(word.lower()):
        for lemma in s.lemmas():
            w = lemma.name().replace("_", " ")
            if w.lower() != word.lower() and w.isascii() and w not in syns:
                syns.append(w)
    return syns[:limit]


def _match_case(src: str, dst: str) -> str:
    if src.isupper():
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def attack_one(text: str, predict: PredictFn, recipe: str, seed: int = 0, max_words: int = 200,
               max_char_edits: int = 30, max_word_frac: float = 0.25) -> AttackResult:
    rng = random.Random(seed)
    q = QueryCounter(predict)
    base = float(q([text])[0])
    toks = _tokens(text)
    if base < 0.5:
        return AttackResult("skipped", base, base, text, q.n, 0, len(toks), 0)
    cand = [i for i, (_, _, w) in enumerate(toks[:max_words]) if _editable(w)]
    order = word_importance(text, toks, cand, q, base)
    budget_words = max(1, int(max_word_frac * len(toks))) if recipe != "deepwordbug" else len(toks)
    repl: dict[int, str] = {}
    current, edits = base, 0
    for i in order:
        if len(repl) >= budget_words or (recipe == "deepwordbug" and edits >= max_char_edits):
            break
        pre, core, post = _core(toks[i][2])
        if recipe == "pwws":
            try:
                options = [(_match_case(core, s), 0) for s in synonyms(core)]
            except LookupError:
                raise RuntimeError("PWWS needs WordNet: run  python -m nltk.downloader wordnet omw-1.4")
        else:
            options = char_candidates(core, rng, recipe)
            if recipe == "deepwordbug":
                options = [(w, c) for w, c in options if edits + c <= max_char_edits]
        if not options:
            continue
        variants = [_rebuild(text, toks, {**repl, i: pre + w + post}) for w, _ in options]
        probs = q(variants)
        k = int(np.argmin(probs))
        if probs[k] < current:
            repl[i] = pre + options[k][0] + post
            current, edits = float(probs[k]), edits + options[k][1]
            if current < 0.5:
                return AttackResult("success", base, current, _rebuild(text, toks, repl), q.n,
                                    len(repl), len(toks), edits)
    return AttackResult("failed", base, current, _rebuild(text, toks, repl), q.n, len(repl), len(toks), edits)


def adv_source(processed: Path, n: int = 500, seed: int = 2027, min_words: int = 10) -> pd.DataFrame:
    """The fixed set of in-distribution phishing emails every model is attacked on."""
    test = IO.load_split("test_id", processed)
    phish = test[(test["label"] == 1) & (test["text"].str.split().str.len() >= min_words)]
    # always draw the same 500 and take the first n, so a smaller run is a subset of the full set
    pool = phish.sample(n=min(500, len(phish)), random_state=seed).reset_index(drop=True)
    return pool.head(n)


def run_attacks(predict: PredictFn, model: str, seed: int, recipes, processed: Path, results: Path,
                n: int = 500, regime: str = "base") -> pd.DataFrame:
    src = adv_source(processed, n)
    rows = []
    for recipe in recipes:
        t0 = time.perf_counter()
        for j, r in src.iterrows():
            res = attack_one(r["text"], predict, recipe, seed=j)
            rows.append({"id": r["id"], "model": model, "seed": seed, "recipe": recipe, **res.__dict__})
        print(f"{model} seed={seed} {recipe}: {time.perf_counter() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows)
    p = results / "attacks" / regime / f"{model}__seed{seed}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    return out


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Attack metrics as defined in Kulal et al. (2025) / TextAttack."""
    def f(g):
        succ, fail, skip = (g["status"] == "success").sum(), (g["status"] == "failed").sum(), (g["status"] == "skipped").sum()
        attempted = succ + fail
        done = g[g["status"] != "skipped"]
        return pd.Series({
            "n": len(g), "successful": succ, "failed": fail, "skipped": skip,
            "original_accuracy": (succ + fail) / len(g),
            "accuracy_under_attack": fail / len(g),
            "attack_success_rate": succ / attempted if attempted else np.nan,
            "avg_words_perturbed_pct": 100 * (done["words_changed"] / done["n_words"]).mean() if len(done) else np.nan,
            "avg_queries": done["n_queries"].mean() if len(done) else np.nan,
        })
    return df.groupby(["model", "seed", "recipe"]).apply(f).reset_index()


def main() -> None:
    import joblib

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="nb, lr, svm, xgb, distilbert or qwen")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recipes", nargs="+", default=["deepwordbug", "textbugger", "pwws"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--regime", default="base")
    ap.add_argument("--processed", type=Path, default=IO.PROCESSED)
    ap.add_argument("--results", type=Path, default=IO.RESULTS)
    a = ap.parse_args()
    folder = a.results / "models" / a.regime
    if a.model in ("distilbert", "qwen"):
        from .slm import load_trained
        predict = load_trained(a.model, folder / f"{a.model}__seed{a.seed}").predict_proba
    else:
        from .classical import load_model
        predict = load_model(folder / f"{a.model}__seed{a.seed}.joblib").predict_proba
    df = run_attacks(predict, a.model, a.seed, a.recipes, a.processed, a.results, a.n, a.regime)
    print(summarise(df).to_string(index=False))


if __name__ == "__main__":
    main()
