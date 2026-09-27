#!/usr/bin/env python3
"""
Stability of the Framingham clinical-only discrimination estimate.

Two checks, because a single 20% held-out partition contains only ~125 events:

1. Split stability — the held-out comparison repeated across 5 stratified splits,
   all other settings unchanged.
2. Out-of-fold estimate — stratified 5-fold CV over the whole cohort, so every
   participant contributes exactly one out-of-sample prediction. This is the more
   stable estimate and is what should be quoted.

Outputs
-------
results/framingham_stability.csv
results/framingham_oof_predictions.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import boot_ci
from scripts.run_framingham_baseline import build_cohort, CLINICAL, CLINICAL_HR

SEEDS = [42, 7, 123, 2024, 99]
N_FOLDS = 5


def fit_predict(Xtr, ytr, Xva, yva, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    m = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                             n_epochs=100, ensemble_method="average", random_state=seed)
    m.fit(Xtr_s, ytr, Xva_s, yva)
    p_ens = m.predict_proba(Xte_s)[:, 1]
    p_lr = LogisticRegression(max_iter=2000).fit(Xtr_s, ytr).predict_proba(Xte_s)[:, 1]
    return p_ens, p_lr


def main():
    df, n_raw = build_cohort()
    d = df[CLINICAL_HR + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values
    X = d[CLINICAL].values.astype(float)

    print("=" * 78)
    print("Framingham clinical-only — stability of the discrimination estimate")
    print("=" * 78)
    print(f"cohort n={len(d)}  events={int(y.sum())} ({y.mean()*100:.2f}%)")
    print()

    # ---- 1. split stability -------------------------------------------------
    print("1) Held-out AUC across 5 stratified splits")
    print("-" * 78)
    print(f"{'seed':>6}{'n_test':>9}{'events':>8}{'ensemble':>11}{'logistic':>11}{'diff':>9}")
    print("-" * 78)
    rows = []
    idx = np.arange(len(d))
    for s in SEEDS:
        itr, ite = train_test_split(idx, test_size=0.20, random_state=s, stratify=y)
        itr, iva = train_test_split(itr, test_size=0.20, random_state=s, stratify=y[itr])
        p_ens, p_lr = fit_predict(X[itr], y[itr], X[iva], y[iva], X[ite], s)
        a_ens = roc_auc_score(y[ite], p_ens)
        a_lr = roc_auc_score(y[ite], p_lr)
        rows.append({"seed": s, "n_test": len(ite), "events": int(y[ite].sum()),
                     "auc_ensemble": a_ens, "auc_logistic": a_lr, "diff": a_ens - a_lr})
        print(f"{s:>6}{len(ite):>9}{int(y[ite].sum()):>8}{a_ens:>11.4f}{a_lr:>11.4f}{a_ens-a_lr:>+9.4f}")
    print("-" * 78)
    sr = pd.DataFrame(rows)
    print(f"{'mean':>6}{'':>9}{'':>8}{sr.auc_ensemble.mean():>11.4f}{sr.auc_logistic.mean():>11.4f}"
          f"{sr['diff'].mean():>+9.4f}")
    print(f"{'SD':>6}{'':>9}{'':>8}{sr.auc_ensemble.std():>11.4f}{sr.auc_logistic.std():>11.4f}"
          f"{sr['diff'].std():>+9.4f}")
    print(f"ensemble range: {sr.auc_ensemble.min():.4f} to {sr.auc_ensemble.max():.4f}")
    print()

    # ---- 2. out-of-fold -----------------------------------------------------
    print(f"2) Out-of-fold ({N_FOLDS}-fold stratified CV over the whole cohort)")
    print("-" * 78)
    oof_ens = np.zeros(len(d))
    oof_lr = np.zeros(len(d))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    for k, (itr_full, ite) in enumerate(skf.split(X, y), 1):
        itr, iva = train_test_split(itr_full, test_size=0.20, random_state=42, stratify=y[itr_full])
        p_ens, p_lr = fit_predict(X[itr], y[itr], X[iva], y[iva], X[ite], 42)
        oof_ens[ite] = p_ens
        oof_lr[ite] = p_lr
        print(f"  fold {k}/{N_FOLDS}: n={len(ite)} events={int(y[ite].sum())} "
              f"ens={roc_auc_score(y[ite], p_ens):.4f} lr={roc_auc_score(y[ite], p_lr):.4f}")
    print("-" * 78)
    for name, p in [("ensemble", oof_ens), ("logistic", oof_lr)]:
        auc = roc_auc_score(y, p)
        lo, hi = boot_ci(y, p)
        print(f"  OOF {name:<10} AUC {auc:.4f}   95% CI [{lo:.4f}, {hi:.4f}]   n={len(y)} events={int(y.sum())}")
    print("-" * 78)

    auc_ens_oof = roc_auc_score(y, oof_ens)
    lo, hi = boot_ci(y, oof_ens)
    print()
    print(f"Manuscript claims AUC 0.863 (95% CI 0.851-0.875).")
    print(f"Out-of-fold ensemble over the full cohort: {auc_ens_oof:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"  -> gap to claimed value: {0.863 - auc_ens_oof:+.4f} AUC")

    Path("results").mkdir(exist_ok=True)
    sr.to_csv("results/framingham_stability.csv", index=False)
    pd.DataFrame({"y_true": y, "oof_ensemble": oof_ens, "oof_logistic": oof_lr}
                 ).to_csv("results/framingham_oof_predictions.csv", index=False)
    print("\nwrote results/framingham_stability.csv, results/framingham_oof_predictions.csv")


if __name__ == "__main__":
    main()
