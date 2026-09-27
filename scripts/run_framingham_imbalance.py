#!/usr/bin/env python3
"""
Framingham 10-year CHD — class-imbalance handling on top of the tuned ensemble.

The manuscript trained with an unweighted loss on a 15% event rate. This script
compares, on the nested out-of-fold design of scripts/run_framingham_tuned.py
(same cohort, same 5 outer folds, each fold's tuned configuration):

  * unweighted   binary cross-entropy, as before
  * weighted     positive-class loss weight = non-events / events in the fold's
                 training data
  * oversampled  events randomly resampled with replacement in the training data
                 until classes balance; the early-stopping data are untouched

Imbalance handling does not change the ranking objective, so AUC is not expected
to move much; its effect is on sensitivity at a fixed threshold and on
calibration. Both are reported, at the conventional 0.5 threshold and at a
prevalence-matched threshold, with calibration before and after the same
cross-fitted logistic recalibration used in run_framingham_tuned.py.

Requires results/framingham_tuned_configs.csv (run run_framingham_tuned.py first).

Outputs
-------
results/framingham_imbalance.csv
results/framingham_imbalance_oof_predictions.csv
"""

import ast, sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from scripts.run_nhanes_ablation import boot_ci, delong_test
from scripts.run_framingham_baseline import build_cohort, CLINICAL, CLINICAL_HR
from scripts.run_framingham_table2 import op_metrics
from scripts.run_framingham_tuned import (ARCHS, N_OUTER, N_JOBS, fit_arch,
                                          recalibrate, calib_summary)

ARMS = ("unweighted", "weighted", "oversampled")


def train_rows(y, tr, arm, seed):
    if arm != "oversampled":
        return tr
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    extra = np.random.default_rng(seed).choice(pos, len(neg) - len(pos), replace=True)
    return np.concatenate([tr, extra])


def main():
    np.random.seed(42)  # CalibrationMetrics bootstraps slope CIs with the global RNG
    cfg = pd.read_csv("results/framingham_tuned_configs.csv")
    df, _ = build_cohort()
    d = df[CLINICAL_HR + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values
    X = d[CLINICAL].values.astype(float)
    print(f"cohort n={len(d)} events={int(y.sum())}", flush=True)

    oof = {a: np.zeros(len(d)) for a in ARMS}
    fold_of = np.zeros(len(d), int)
    skf = StratifiedKFold(N_OUTER, shuffle=True, random_state=42)
    for k, (tr_all, te) in enumerate(skf.split(X, y), 1):
        tr, va = train_test_split(tr_all, test_size=0.20, random_state=42, stratify=y[tr_all])
        fold_of[te] = k
        sc = StandardScaler().fit(X[tr])
        A = lambda i: sc.transform(X[i])
        best = {r.model: ast.literal_eval(r.config)
                for r in cfg[cfg.design == f"oof_fold{k}"].itertuples()}
        w = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
        jobs = []
        for arm in ARMS:
            rows = train_rows(y, tr, arm, 42)
            for a in ARCHS:
                c = dict(best[a], pos_weight=w if arm == "weighted" else 1.0)
                jobs.append((arm, a, rows, c))
        fits = Parallel(n_jobs=N_JOBS)(delayed(fit_arch)(a, c, A(rows), y[rows], A(va), y[va], 42)
                                       for _, a, rows, c in jobs)
        for arm in ARMS:
            ps = [m.predict_proba(A(te))[:, 1] for (aa, _, _, _), m in zip(jobs, fits) if aa == arm]
            oof[arm][te] = np.mean(ps, axis=0)
        print(f"  fold {k}: pos_weight={w:.2f} | " + " | ".join(
            f"{a} {roc_auc_score(y[te], oof[a][te]):.4f}" for a in ARMS), flush=True)

    tuned = pd.read_csv("results/framingham_tuned_oof_predictions.csv")
    assert (tuned["y_true"].values == y).all()
    lr_tuned = tuned["oof_logistic_tuned"].values
    rows = []
    for arm in ARMS:
        p = oof[arm]
        cal = np.zeros(len(d))
        for k in range(1, N_OUTER + 1):
            f, a = fold_of != k, fold_of == k
            cal[a] = recalibrate(y[f], p[f], p[a])
        for tag, q in (("raw", p), ("recalibrated", cal)):
            auc = roc_auc_score(y, q); lo, hi = boot_ci(y, q)
            s05, sp05, ppv05, _ = op_metrics(y, q, 0.5)
            thr = float(np.quantile(q, 1 - y.mean()))
            sprev, spprev, _, _ = op_metrics(y, q, thr)
            r = dict(arm=arm, probabilities=tag, auc=auc, lo=lo, hi=hi,
                     sens_at_0_5=s05, spec_at_0_5=sp05, ppv_at_0_5=ppv05,
                     sens_prevalence_matched=sprev, spec_prevalence_matched=spprev,
                     **calib_summary(y, q))
            if arm != "unweighted" and tag == "raw":
                _, _, z, pv = delong_test(y, q, oof["unweighted"])
                r.update(delong_p_vs_unweighted=pv)
            if tag == "raw":  # same cohort, row order and folds as run_framingham_tuned.py
                _, _, z, pv = delong_test(y, q, lr_tuned)
                r.update(delong_p_vs_tuned_logistic=pv)
            rows.append(r)

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 240)
    show = ["arm", "probabilities", "auc", "delong_p_vs_unweighted", "delong_p_vs_tuned_logistic", "sens_at_0_5", "spec_at_0_5",
            "sens_prevalence_matched", "spec_prevalence_matched", "ece", "slope", "intercept", "brier"]
    print("\n" + t[show].round(4).to_string(index=False))
    t.to_csv("results/framingham_imbalance.csv", index=False)
    pd.DataFrame({"y_true": y, "fold": fold_of, **{f"oof_{a}": oof[a] for a in ARMS}}
                 ).to_csv("results/framingham_imbalance_oof_predictions.csv", index=False)
    print("wrote results/framingham_imbalance.csv, results/framingham_imbalance_oof_predictions.csv")


if __name__ == "__main__":
    main()
