# PhishBench-SLM

The artefact for the MSc Computer Science dissertation *Detecting AI-Written Phishing Emails with Small
Language Models: A Comparative Evaluation against Classical Machine Learning* (COM752, Wrexham University).

It is a reproducible pipeline that turns public email corpora into trained models and a table of results.
Two model families are trained on identical data and scored by identical code:

| Family | Models |
| --- | --- |
| Classical ML (TF-IDF, CPU) | Multinomial Naive Bayes, Logistic Regression, linear SVM (Platt-scaled), XGBoost (+10 hand-made features) |
| Small language models (GPU) | DistilBERT-base-uncased (full fine-tune), Qwen2.5-0.5B (LoRA r=16, alpha=32) |

Each model is tested under three conditions:

| Test set | What it contains |
| --- | --- |
| `test_id` | 20% held-out human-written email from the curated corpora |
| `test_llm` | LLM-written phishing and LLM-written legitimate email (PhishFuzzer), from seed emails never seen in training |
| adversarial | 500 `test_id` phishing emails attacked with DeepWordBug, TextBugger and PWWS |

## Data

| Dataset | Where | Licence | Used for |
| --- | --- | --- | --- |
| Curated phishing datasets, Champa, Rabbi and Zibran (2024) | [Zenodo 8339691](https://zenodo.org/records/8339691) / [Figshare](https://figshare.com/articles/dataset/Seven_Phishing_Email_Datasets/25432108) | see record | train / val / `test_id` |
| PhishFuzzer, Toth, Bisztray and Gruschka (2025) | [GitHub](https://github.com/DataPhish/PhishFuzzer) | CC BY-NC 4.0 | `test_llm` and the E4 augmentation pool |

Put the curated CSV files in `data/raw/curated/` and the PhishFuzzer repository in `data/raw/phishfuzzer/`.
Raw data is never committed (see `.gitignore`).

## How the splits avoid leakage

* Exact duplicates, and near-duplicates (MinHash, Jaccard >= 0.9 on word 3-grams), are removed before splitting.
* Curated emails that PhishFuzzer used as **seeds** for its LLM rewrites are removed from the curated data,
  so no rewrite in `test_llm` has its original in training.
* PhishFuzzer is split by seed email (`Original_ID`): all rewrites of one seed go either to the augmentation
  pool or to `test_llm`, never both.
* `test_llm` includes LLM-written *legitimate* email, so a model cannot score well just by flagging AI-sounding text.
* Hyperparameters, early stopping and the choice of "best model per family" use the validation set only.
* Every split is saved with its SHA-256 hash in `data/processed/manifest.json`.

## Reproduce

```bash
pip install -e ".[slm,explain,dev]"
python -m pytest                                   # 10 tests, about 30 s, CPU only
python -m phishbench.preprocess                    # builds data/processed/ (+ manifest.json)
bash scripts/run_classical.sh                      # classical models, their attacks and explanations (CPU)
# GPU part: run notebooks/kaggle_slm_experiments.ipynb on Kaggle, then unzip results_slm.zip here
python -m phishbench.evaluate                      # all tables and hypothesis tests -> results/tables/
```

| Experiment | Command | Answers |
| --- | --- | --- |
| E1 in-distribution | `classical` / `slm` | RQ1, H1 |
| E2 LLM-generated | same runs, `test_llm` | RQ2, H2 |
| E3 adversarial | `python -m phishbench.attack --model <m> --seed 42` | RQ3, H3 |
| E4 augmentation | add `--augment` | RQ4, H4 |
| E5 cost | written automatically to `results/cost/` | RQ5 |
| E6 explanations | `python -m phishbench.explain --model <m> --seed 42` | Objective 6 |

Seeds: 13, 42 and 2027. Attacks and explanations use seed 42.

## Outputs

```
results/
  predictions/<base|augmented>/<model>__seed<s>__<test>.csv   id, y_true, prob   (one format for every model)
  cost/<regime>/<model>__seed<s>.json                          validation F1, train time, latency, memory, size
  attacks/<regime>/<model>__seed<s>.csv                        one row per attacked email and recipe
  explanations/<model>__seed<s>.csv                            top-5 LIME and SHAP tokens; cue_type coded by hand
  tables/  metrics_per_run.csv  metrics_mean_sd.csv  hypotheses.csv  attacks.csv  cost.csv  summary.md
```

## Statistics

* Mean and standard deviation over three seeds.
* McNemar's test on paired predictions (exact binomial below 25 discordant pairs, otherwise chi-squared with
  continuity correction; Dietterich, 1998).
* Paired bootstrap 95% confidence intervals (1,000 resamples).
* Two-proportion z-test for attack success rates.
* Holm–Bonferroni correction within each hypothesis.

## Notes on the attack implementation

TextAttack (Morris et al., 2020) is no longer maintained and its pinned dependencies conflict with current
PyTorch and Transformers, so the three recipes are re-implemented in `src/phishbench/attack.py`. They are
score-based black-box attacks that call each model's `predict_proba`, so classical models and SLMs are attacked
in exactly the same way. Differences from the original recipes are documented in the module docstring.

## Ethics

Approved as low-risk research by the university. No human participants. Email addresses, URLs, IP addresses,
phone numbers and greeting names are replaced with tokens before any model sees the text. LLM-generated phishing
comes only from the published PhishFuzzer dataset; this project writes no new phishing prompts and sends no email.
