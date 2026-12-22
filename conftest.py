"""Small synthetic fixtures for testing the CODE only.

These emails are made up and are never used for any result in the dissertation.
"""
from __future__ import annotations

import json
import random

import pandas as pd
import pytest

PHISH = [
    "Your account has been suspended. Verify your password at http://secure-login{n}.com within 24 hours",
    "Dear Kevin, we noticed unusual sign in activity. Confirm your banking details here www.bank{n}-alerts.net",
    "URGENT invoice {n} attached, wire transfer required today to avoid penalty, call +44 7700 900{n:03d}",
    "Your mailbox is almost full. Upgrade storage now by logging in with your username and password {n}",
    "Congratulations you have won a prize of $5000, send your bank account number to claim{n}@prize.com",
]
LEGIT = [
    "Hi team, the project meeting moves to Thursday at 10am in room {n}. Agenda attached.",
    "Thanks for your report. I have added comments to section {n} and we can discuss on Monday.",
    "Reminder: the library will close early on Friday for maintenance of system {n}.",
    "Here are the minutes from yesterday's budget review, item {n} needs a decision next week.",
    "Could you send me the slides from the workshop? I want to reuse figure {n} in my talk.",
]


def make_emails(n_each: int, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n_each):
        p = rng.choice(PHISH).format(n=i) + f" ref {rng.randint(1000, 9999)} code {i}"
        l = rng.choice(LEGIT).format(n=i) + f" note {rng.randint(1000, 9999)} item {i}"
        rows.append({"subject": f"Alert {i}", "body": p, "label": 1})
        rows.append({"subject": f"Update {i}", "body": l, "label": 0})
    return pd.DataFrame(rows)


@pytest.fixture()
def raw_dirs(tmp_path):
    cur = tmp_path / "curated"
    cur.mkdir()
    make_emails(150, seed=1).to_csv(cur / "SetA.csv", index=False)
    make_emails(150, seed=2).rename(columns={"body": "Body", "label": "Label"}).to_csv(cur / "SetB.csv", index=False)
    pf = tmp_path / "phishfuzzer"
    pf.mkdir()
    rephrased, seeds = [], []
    k = 0
    for g in range(60):
        typ = ["Phishing", "Valid", "Spam"][g % 3]
        base = (PHISH if typ == "Phishing" else LEGIT)[g % 5].format(n=1000 + g)
        seeds.append({"No.": g, "Original_ID": g, "Subject": "seed", "Body": "seed email number " + str(g) + " " + base[:30],
                      "Type": typ, "Created by": "Human", "Language": "en"})
        for v in range(3):
            rephrased.append({"No.": k, "Original_ID": g, "Subject": f"Notice {g}-{v}",
                              "Body": f"variant {v} of message {g}: " + base + f" unique {k}",
                              "Type": typ, "Created by": "LLM", "Language": "en",
                              "Length_Type": ["short", "medium", "long"][v], "Entity_Type": "fabricated"})
            k += 1
    (pf / "PhishFuzzer_emails_entity_rephrased_v1.json").write_text(json.dumps(rephrased))
    (pf / "PhishFuzzer_emails_original_seed_v1.json").write_text(json.dumps(seeds))
    return cur, pf, tmp_path / "processed", tmp_path / "results"
