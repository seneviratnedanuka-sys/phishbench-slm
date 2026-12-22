#!/usr/bin/env bash
# CPU part of the experiments: classical models (E1, E2, E4, E5), their attacks (E3)
# and explanations (E6), then the full evaluation once the Kaggle results are unzipped.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m phishbench.classical --models nb lr svm xgb --seeds 13 42 2027          # E1, E2, E5
python -m phishbench.classical --models nb lr svm xgb --seeds 13 42 2027 --augment  # E4

# E3 + E6 on the best classical model (chosen by validation F1 in results/cost/base)
BEST=$(python - <<'PY'
import json, glob, collections
s = collections.defaultdict(list)
for f in glob.glob("results/cost/base/*.json"):
    r = json.load(open(f))
    if r["family"] == "classical":
        s[r["model"]].append(r["val_f1"])
print(max(s, key=lambda m: sum(s[m]) / len(s[m])))
PY
)
echo "Best classical model by validation F1: $BEST"
for M in nb lr svm xgb; do python -m phishbench.attack --model "$M" --seed 42; done
python -m phishbench.explain --model "$BEST" --seed 42

python -m phishbench.evaluate
