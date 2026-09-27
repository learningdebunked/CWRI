"""
Split-stability sensitivity analysis for the NHANES feature ablation.

The primary ablation (scripts/run_nhanes_ablation.py) uses one pre-specified
stratified split with seed 42. Its test partition holds only 55 events, so the
DeLong comparison is sensitive to the particular split. This script repeats the
whole procedure across five split seeds and reports the distribution of the
AUC increment and its P value.

Nothing else changes: same features, same architecture, same hyperparameters,
same train/val/test proportions.
"""

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import CLINICAL, DIET, build_dataset, delong_test

SEEDS = [42, 1, 7, 123, 2024]


def main():
    df = build_dataset()
    d = df[DIET + ["cvd_outcome"]].dropna().reset_index(drop=True)
    y = d["cvd_outcome"].astype(int).values

    print(f"complete cases {len(d)} | events {int(y.sum())}")
    print()
    print(f"{'seed':>6}{'AUC_clin':>11}{'AUC_diet':>11}{'delta':>10}{'DeLong P':>11}")
    print("-" * 49)

    rows = []
    for seed in SEEDS:
        idx = np.arange(len(d))
        tr, te = train_test_split(idx, test_size=0.20, random_state=seed, stratify=y)
        tr, va = train_test_split(tr, test_size=0.20, random_state=seed, stratify=y[tr])

        preds = {}
        for name, feats in [("clinical", CLINICAL), ("clinical_diet", DIET)]:
            X = d[feats].values.astype(float)
            sc = StandardScaler().fit(X[tr])
            model = EnsembleDeepLearning(
                architectures=["mlp", "tabnet", "transformer"],
                n_epochs=100, ensemble_method="average", random_state=seed,
            )
            model.fit(sc.transform(X[tr]), y[tr], sc.transform(X[va]), y[va])
            preds[name] = model.predict_proba(sc.transform(X[te]))[:, 1]

        a_c = roc_auc_score(y[te], preds["clinical"])
        a_d = roc_auc_score(y[te], preds["clinical_diet"])
        _, _, _, p = delong_test(y[te], preds["clinical_diet"], preds["clinical"])
        rows.append((seed, a_c, a_d, a_d - a_c, p))
        print(f"{seed:>6}{a_c:>11.4f}{a_d:>11.4f}{a_d-a_c:>+10.4f}{p:>11.4f}")

    arr = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
    print("-" * 49)
    print(f"{'mean':>6}{arr[:,0].mean():>11.4f}{arr[:,1].mean():>11.4f}"
          f"{arr[:,2].mean():>+10.4f}{arr[:,3].mean():>11.4f}")
    print(f"{'sd':>6}{arr[:,0].std():>11.4f}{arr[:,1].std():>11.4f}"
          f"{arr[:,2].std():>10.4f}")
    print()
    n_sig = int((arr[:, 3] < 0.05).sum())
    print(f"splits with P < .05: {n_sig} of {len(SEEDS)}")
    pd.DataFrame(rows, columns=["seed", "auc_clinical", "auc_clinical_diet",
                                "delta", "delong_p"]).to_csv(
        "results/ablation_stability.csv", index=False)
    print("wrote results/ablation_stability.csv")


if __name__ == "__main__":
    main()
