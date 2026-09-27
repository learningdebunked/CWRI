#!/usr/bin/env python3
"""
Framingham 10-year CHD — nested hyperparameter tuning and logistic recalibration.

Why
---
Every Framingham result in the manuscript used fixed default hyperparameters and
uncalibrated probabilities. This script adds (1) a hyperparameter search that
never sees the evaluation data and (2) intercept-and-slope (Platt) recalibration,
and reports the tuned model against the untuned one and against baselines given
the same tuning budget.

Tuning
------
* Random search, N_CONFIGS configurations per architecture drawn once from SPACE
  (seed 0), plus the manuscript's default configuration, which is always a
  candidate, so tuning cannot select something that scores worse than the default
  in inner CV.
* Each base architecture (MLP-Attention, TabNet, FT-Transformer) is tuned
  separately; the ensemble is the unweighted average of the tuned base models.
* Configurations are scored by mean AUC over INNER_FOLDS stratified folds of the
  development data only. Within each inner fold, 20% of the inner training data
  is held aside for early stopping and the scaler is fit on inner training data.
* Logistic regression receives the same inner-CV search over its inverse
  regularisation strength C, so the comparison is not tuned-vs-untuned.

Designs
-------
1. Held-out: Table 2's cohort and partition (complete cases on the clinical and
   office-model variables, 64/16/20, seed 42). Tuning uses the
   development data (train + validation); the final model is fit on train with
   validation for early stopping and evaluated once on the test partition.
2. Out-of-fold, nested: the stability script's cohort and 5 outer folds (seed 42),
   i.e. the cohort behind the manuscript's out-of-fold AUC. Tuning is
   repeated inside each outer training set, so no outer test fold informs any
   choice.

Recalibration
-------------
Logistic recalibration of the predicted log-odds (intercept and slope), reusing
src.evaluation.calibration.CalibrationRecalibrator.fit_platt_scaling. It is a
monotone transform and leaves AUC unchanged.
* Held-out: fitted on the validation partition's predictions.
* Out-of-fold: cross-fitted - each outer fold is recalibrated with a recalibrator
  fitted on the other four folds' out-of-fold predictions.

Outputs
-------
results/framingham_tuned_configs.csv     selected configuration per design / fold
results/framingham_tuned_heldout.csv     held-out metrics, before/after recalibration
results/framingham_tuned_oof.csv         out-of-fold metrics, before/after recalibration
results/framingham_tuned_oof_predictions.csv
"""

import os, sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split, StratifiedKFold, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from src.models.deep_learning import DeepLearningClassifier
from src.evaluation.calibration import CalibrationMetrics, CalibrationRecalibrator
from scripts.run_nhanes_ablation import boot_ci, delong_test, SPLIT_SEED
from scripts.run_framingham_baseline import build_cohort, CLINICAL, CLINICAL_HR
from scripts.run_framingham_table2 import OFFICE

ARCHS = ["mlp", "tabnet", "transformer"]
N_CONFIGS = 20
INNER_FOLDS = 3
N_OUTER = 5
N_JOBS = min(6, os.cpu_count() or 1)

DEFAULT = dict(learning_rate=1e-3, weight_decay=1e-5, dropout=0.3, batch_size=256,
               hidden_dims=[256, 128, 64])
SPACE = dict(learning_rate=[3e-4, 1e-3, 3e-3],
             weight_decay=[1e-5, 1e-4, 1e-3],
             dropout=[0.1, 0.2, 0.3, 0.5],
             batch_size=[64, 128, 256],
             hidden_dims=[[256, 128, 64], [128, 64], [64, 32]])
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def candidates(arch):
    """Default first, then N_CONFIGS random draws; hidden_dims only applies to the MLP."""
    out = []
    for cfg in [DEFAULT] + list(ParameterSampler(SPACE, N_CONFIGS, random_state=0)):
        cfg = dict(cfg)
        if arch != "mlp":
            cfg.pop("hidden_dims")
        if cfg not in out:
            out.append(cfg)
    return out


def fit_arch(arch, cfg, Xtr, ytr, Xva, yva, seed):
    import torch
    torch.set_num_threads(1)
    logging.disable(logging.WARNING)  # joblib workers do not inherit the parent's setting
    return DeepLearningClassifier(architecture=arch, n_epochs=100, random_state=seed,
                                  verbose=False, **cfg).fit(Xtr, ytr, Xva, yva)


def inner_folds(y, seed):
    """Inner splits as (train, early-stop, score) index triples."""
    out = []
    for tr_all, te in StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed).split(y, y):
        tr, va = train_test_split(tr_all, test_size=0.20, random_state=seed, stratify=y[tr_all])
        out.append((tr, va, te))
    return out


def inner_auc_dl(arch, cfg, X, y, folds, seed):
    aucs = []
    for tr, va, te in folds:
        sc = StandardScaler().fit(X[tr])
        m = fit_arch(arch, cfg, sc.transform(X[tr]), y[tr], sc.transform(X[va]), y[va], seed)
        aucs.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs))


def inner_auc_lr(C, X, y, folds):
    aucs = []
    for tr, va, te in folds:
        tr = np.concatenate([tr, va])  # logistic regression needs no early-stopping split
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs))


def tune(X, y, seed):
    """Select a configuration per architecture and a C for logistic regression on (X, y)."""
    folds = inner_folds(y, seed)
    jobs = [(a, c) for a in ARCHS for c in candidates(a)]
    scores = Parallel(n_jobs=N_JOBS)(delayed(inner_auc_dl)(a, c, X, y, folds, seed) for a, c in jobs)
    best = {}
    for a in ARCHS:
        s = [(sc, c) for (aa, c), sc in zip(jobs, scores) if aa == a]
        best[a] = max(s, key=lambda t: t[0])
        best[a] = dict(cfg=best[a][1], inner_auc=best[a][0],
                       default_inner_auc=s[0][0])  # s[0] is DEFAULT
    lr_scores = [inner_auc_lr(C, X, y, folds) for C in C_GRID]
    k = int(np.argmax(lr_scores))
    best["logistic"] = dict(cfg={"C": C_GRID[k]}, inner_auc=lr_scores[k],
                            default_inner_auc=lr_scores[C_GRID.index(1.0)])
    return best


def fit_predict(X, y, tr, va, te, best, seed):
    """Fit tuned and default models on tr (va for early stopping); predict va and te."""
    sc = StandardScaler().fit(X[tr])
    A = lambda i: sc.transform(X[i])
    fits = Parallel(n_jobs=N_JOBS)(
        delayed(fit_arch)(a, cfg, A(tr), y[tr], A(va), y[va], seed)
        for a in ARCHS for cfg in (best[a]["cfg"], candidates(a)[0]))
    out = {}
    for i, a in enumerate(ARCHS):
        for j, tag in enumerate(("tuned", "default")):
            m = fits[2 * i + j]
            out[f"{a}_{tag}"] = (m.predict_proba(A(va))[:, 1], m.predict_proba(A(te))[:, 1])
    for tag in ("tuned", "default"):
        out[f"ensemble_{tag}"] = tuple(np.mean([out[f"{a}_{tag}"][k] for a in ARCHS], axis=0)
                                       for k in (0, 1))
    for tag, C in (("tuned", best["logistic"]["cfg"]["C"]), ("default", 1.0)):
        # logistic regression is fit on train only, matching Table 2
        m = LogisticRegression(C=C, max_iter=2000).fit(A(tr), y[tr])
        out[f"logistic_{tag}"] = (m.predict_proba(A(va))[:, 1], m.predict_proba(A(te))[:, 1])
    return out


def recalibrate(y_fit, p_fit, p_apply):
    return CalibrationRecalibrator().fit_platt_scaling(y_fit, p_fit).transform(p_apply)


def calib_summary(y, p):
    cm = CalibrationMetrics()
    hl = cm.hosmer_lemeshow_test(y, p)
    si = cm.calibration_slope_intercept(y, p)
    return dict(ece=cm.expected_calibration_error(y, p)["ece"],
                hl_chi2=hl["statistic"], hl_p=hl["p_value"],
                slope=si["calibration_slope"], intercept=si["calibration_intercept"],
                mean_pred=float(np.mean(p)), mean_obs=float(np.mean(y)),
                brier=brier_score_loss(y, p))


def metrics_rows(y, preds, ref_key, design):
    rows = []
    for name, p in preds.items():
        auc = roc_auc_score(y, p); lo, hi = boot_ci(y, p)
        row = dict(design=design, model=name, auc=auc, lo=lo, hi=hi)
        if name != ref_key:
            _, _, z, pv = delong_test(y, p, preds[ref_key])
            row.update(delong_z_vs_ref=z, delong_p_vs_ref=pv)
        row.update(calib_summary(y, p))
        rows.append(row)
    return rows


def config_rows(best, design):
    return [dict(design=design, model=k, **{"inner_auc": v["inner_auc"],
                 "default_inner_auc": v["default_inner_auc"], "config": v["cfg"]})
            for k, v in best.items()]


def main():
    np.random.seed(SPLIT_SEED)  # CalibrationMetrics bootstraps slope CIs with the global RNG
    df, _ = build_cohort()
    cols = sorted(set(CLINICAL_HR + OFFICE))
    d = df[cols + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values
    X = d[CLINICAL].values.astype(float)
    Xo = d[OFFICE].values.astype(float)
    print(f"{N_CONFIGS}+1 configs x {len(ARCHS)} archs x {INNER_FOLDS} inner folds | "
          f"n_jobs={N_JOBS}", flush=True)
    configs = []

    # ---- 1. held-out ------------------------------------------------------------
    idx = np.arange(len(d))
    itr, ite = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[itr])
    dev = np.concatenate([itr, iva])
    print(f"\n[held-out] Table 2 cohort n={len(d)} events={int(y.sum())}; tuning on "
          f"development data n={len(dev)} (test n={len(ite)} untouched)", flush=True)
    best = tune(X[dev], y[dev], SPLIT_SEED)
    configs += config_rows(best, "heldout")
    for k, v in best.items():
        print(f"  {k:<12} inner AUC {v['inner_auc']:.4f} (default {v['default_inner_auc']:.4f})  {v['cfg']}", flush=True)
    out = fit_predict(X, y, itr, iva, ite, best, SPLIT_SEED)
    sco = StandardScaler().fit(Xo[itr])
    p_trad = LogisticRegression(max_iter=2000).fit(sco.transform(Xo[itr]), y[itr]
                                                   ).predict_proba(sco.transform(Xo[ite]))[:, 1]
    y_va, y_te = y[iva], y[ite]
    preds = {k: v[1] for k, v in out.items()}
    preds["ensemble_tuned_recalibrated"] = recalibrate(y_va, *out["ensemble_tuned"])
    preds["ensemble_default_recalibrated"] = recalibrate(y_va, *out["ensemble_default"])
    preds["traditional_risk_factors"] = p_trad
    held = pd.DataFrame(metrics_rows(y_te, preds, "traditional_risk_factors", "heldout"))
    _, _, z, pv = delong_test(y_te, preds["ensemble_tuned"], preds["ensemble_default"])
    print(f"  tuned vs default ensemble (held-out): DeLong z={z:+.2f}, P={pv:.3f}", flush=True)

    # ---- 2. nested out-of-fold ----------------------------------------------------
    # the stability script's cohort, which the manuscript's out-of-fold AUC is quoted on
    d = df[CLINICAL_HR + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values
    X = d[CLINICAL].values.astype(float)
    print(f"\n[out-of-fold] cohort n={len(d)} events={int(y.sum())}; nested: tuning "
          f"repeated inside each of {N_OUTER} outer folds", flush=True)
    keys = None
    oof = {}
    fold_of = np.zeros(len(d), int)
    skf = StratifiedKFold(N_OUTER, shuffle=True, random_state=42)
    for k, (tr_all, te) in enumerate(skf.split(X, y), 1):
        tr, va = train_test_split(tr_all, test_size=0.20, random_state=42, stratify=y[tr_all])
        b = tune(X[tr_all], y[tr_all], 42)
        configs += config_rows(b, f"oof_fold{k}")
        o = fit_predict(X, y, tr, va, te, b, 42)
        if keys is None:
            keys = list(o); oof = {kk: np.zeros(len(d)) for kk in keys}
        for kk in keys:
            oof[kk][te] = o[kk][1]
        fold_of[te] = k
        print(f"  fold {k}: tuned ens {roc_auc_score(y[te], o['ensemble_tuned'][1]):.4f} | "
              f"default ens {roc_auc_score(y[te], o['ensemble_default'][1]):.4f} | "
              f"tuned LR {roc_auc_score(y[te], o['logistic_tuned'][1]):.4f}", flush=True)
    for base in ("ensemble_tuned", "ensemble_default"):
        cal = np.zeros(len(d))
        for k in range(1, N_OUTER + 1):
            f, a = fold_of != k, fold_of == k
            cal[a] = recalibrate(y[f], oof[base][f], oof[base][a])
        oof[f"{base}_recalibrated"] = cal
    oof_df = pd.DataFrame(metrics_rows(y, oof, "logistic_tuned", "oof"))

    # ---- report -------------------------------------------------------------------
    pd.set_option("display.width", 220)
    show = ["model", "auc", "lo", "hi", "delong_p_vs_ref", "ece", "hl_p", "slope", "intercept", "brier"]
    print("\nHELD-OUT (reference for DeLong: traditional risk factors)")
    print(held[show].round(4).to_string(index=False))
    print("\nOUT-OF-FOLD, nested (reference for DeLong: tuned logistic regression)")
    print(oof_df[show].round(4).to_string(index=False))

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(configs).to_csv("results/framingham_tuned_configs.csv", index=False)
    held.to_csv("results/framingham_tuned_heldout.csv", index=False)
    oof_df.to_csv("results/framingham_tuned_oof.csv", index=False)
    pd.DataFrame({"y_true": y, "fold": fold_of, **{f"oof_{k}": v for k, v in oof.items()}}
                 ).to_csv("results/framingham_tuned_oof_predictions.csv", index=False)
    print("\nwrote results/framingham_tuned_{configs,heldout,oof,oof_predictions}.csv")


if __name__ == "__main__":
    main()
