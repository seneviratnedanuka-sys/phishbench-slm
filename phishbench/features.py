"""Ten hand-made features used alongside TF-IDF by the XGBoost baseline."""
from __future__ import annotations

import re

import numpy as np

URGENCY = re.compile(r"(?i)\b(urgent|immediately|verify|suspend\w*|locked|expire\w*|within 24|act now|final notice|confirm)\b")
MONEY = re.compile(r"(?i)(\$|£|€|\busd\b|\bpayment\b|\binvoice\b|\bbank\b|\bwire\b|\btransfer\b)")
CREDENTIAL = re.compile(r"(?i)\b(password|login|log in|sign in|credentials|account|username|pin)\b")

FEATURE_NAMES = [
    "n_chars_log", "n_urls", "n_emails", "n_exclaim", "upper_ratio",
    "digit_ratio", "n_urgency", "n_money", "n_credential", "has_subject",
]


def handcrafted(texts: list[str]) -> np.ndarray:
    rows = []
    for t in texts:
        n = max(len(t), 1)
        letters = sum(c.isalpha() for c in t) or 1
        rows.append([
            np.log1p(len(t)),
            t.count("<URL>"),
            t.count("<EMAIL>"),
            t.count("!"),
            sum(c.isupper() for c in t) / letters,
            sum(c.isdigit() for c in t) / n,
            len(URGENCY.findall(t)),
            len(MONEY.findall(t)),
            len(CREDENTIAL.findall(t)),
            float(t.startswith("Subject:")),
        ])
    return np.asarray(rows, dtype=np.float32)
