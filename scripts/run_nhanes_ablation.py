"""
Pre-specified feature ablation on real NHANES 2017-2018 data.

Purpose
-------
Quantify how much cardiovascular discrimination is carried by observed clinical
variables versus an *observed* (not assigned) dietary quality score.

This is NOT the Framingham ablation described in the manuscript. The Framingham
cohort, the cross-cohort feature-assignment procedure, and the trained ensemble
that produced AUC 0.863 are not present in this repository. This analysis uses
the one real, fully reproducible data path that is present: NHANES 2017-2018,
in which both the clinical variables and the dietary quality score are observed
individual-level measurements on the same participants.

Design notes
------------
* Architecture is the repository's own EnsembleDeepLearning
  (MLP-Attention + TabNet + FT-Transformer), with the hyperparameters stated in
  the manuscript (Adam, lr 1e-3, batch 256, early-stopping patience 10).
* Partitions are train / validation / test = 64 / 16 / 20, stratified, seed 42.
  The test partition is used ONLY for final evaluation; early stopping uses the
  validation partition. (The repository's own run_complete_analysis.py passes the
  test set as the early-stopping validation set; that is not repeated here.)
* The scaler is fit on the training partition only.
* Both feature sets are fit and evaluated on identical rows so that the DeLong
  test operates on genuinely paired predictions.

Outputs
-------
ablation_predictions.csv  (repo root)  y_true,p_clinical,p_clinical_diet
and a printed summary table.
"""

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.data.nhanes_loader import NHANESLoader
from src.models.deep_learning import EnsembleDeepLearning

SPLIT_SEED = 42
BOOT_SEED = 1337
N_BOOT = 2000


# --------------------------------------------------------------------------
# Fast DeLong (Sun & Xu, IEEE Signal Processing Letters 2014)
# --------------------------------------------------------------------------
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted_transposed, m):
    """preds_sorted_transposed: (k, n_total), positives first. m = n positives."""
    n = preds_sorted_transposed.shape[1] - m
    pos = preds_sorted_transposed[:, :m]
    neg = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _midrank(pos[r, :])
        ty[r, :] = _midrank(neg[r, :])
        tz[r, :] = _midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true, p1, p2):
    """Two-sided DeLong test for two paired ROC curves. Returns (auc1, auc2, z, p)."""
    order = np.argsort(-y_true, kind="mergesort")  # positives first
    label_1_count = int(np.sum(y_true == 1))
    preds = np.vstack((np.asarray(p1)[order], np.asarray(p2)[order]))
    aucs, cov = _fast_delong(preds, label_1_count)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], np.nan, np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return aucs[0], aucs[1], z, p


def boot_ci(y_true, p, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    p = np.asarray(p)
    idx_pos = np.where(y_true == 1)[0]
    idx_neg = np.where(y_true == 0)[0]
    stats_ = []
    for _ in range(n_boot):
        # stratified bootstrap preserves event count
        bi = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                             rng.choice(idx_neg, len(idx_neg), replace=True)])
        stats_.append(roc_auc_score(y_true[bi], p[bi]))
    return float(np.percentile(stats_, 2.5)), float(np.percentile(stats_, 97.5))


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
def build_dataset():
    df = NHANESLoader().load()

    # current smoker: asked only of those with >=100 lifetime cigarettes;
    # never-smokers are genuine zeros, not missing.
    cur = df["current_smoking"].map({"Every day": 1, "Some days": 1, "Not at all": 0})
    cur = cur.where(df["smoked_100_lifetime"] == 1, 0.0)
    df["current_smoker"] = cur

    # diabetes: physician-diagnosed. "Borderline" is not a diagnosis -> 0.
    df["diabetes"] = pd.to_numeric(
        df["DoctorToldYouHaveDiabetes"].replace({"Borderline": 0}), errors="coerce"
    )

    return df


CLINICAL = ["age", "sex", "bmi", "systolic_bp", "diastolic_bp",
            "total_cholesterol", "hdl_cholesterol", "diabetes", "current_smoker"]
DIET = CLINICAL + ["dietary_quality_score"]


def main():
    df = build_dataset()
    cols = DIET + ["cvd_outcome"]
    d = df[cols].dropna().reset_index(drop=True)

    y = d["cvd_outcome"].astype(int).values
    print("=" * 78)
    print("NHANES 2017-2018 feature ablation  (observed clinical vs observed diet)")
    print("=" * 78)
    print(f"complete cases           : {len(d)}")
    print(f"CVD events               : {int(y.sum())}  ({y.mean()*100:.2f}%)")
    print(f"CLINICAL features ({len(CLINICAL)})   : {', '.join(CLINICAL)}")
    print(f"CLINICAL_DIET features ({len(DIET)}) : + dietary_quality_score")
    print(f"split seed {SPLIT_SEED} | bootstrap seed {BOOT_SEED} | {N_BOOT} resamples")
    print()

    idx = np.arange(len(d))
    idx_tr, idx_te = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[idx_tr])
    print(f"train {len(idx_tr)} | val {len(idx_va)} | test {len(idx_te)}  "
          f"(events: {int(y[idx_tr].sum())}/{int(y[idx_va].sum())}/{int(y[idx_te].sum())})")
    print()

    preds = {}
    for name, feats in [("clinical", CLINICAL), ("clinical_diet", DIET)]:
        X = d[feats].values.astype(float)
        sc = StandardScaler().fit(X[idx_tr])
        Xtr, Xva, Xte = sc.transform(X[idx_tr]), sc.transform(X[idx_va]), sc.transform(X[idx_te])

        model = EnsembleDeepLearning(
            architectures=["mlp", "tabnet", "transformer"],
            n_epochs=100,
            ensemble_method="average",
            random_state=SPLIT_SEED,
        )
        model.fit(Xtr, y[idx_tr], Xva, y[idx_va])
        preds[name] = model.predict_proba(Xte)[:, 1]
        print(f"  trained: {name:15s} -> test AUC {roc_auc_score(y[idx_te], preds[name]):.4f}")

    y_te = y[idx_te]
    print()
    print("-" * 78)
    print(f"{'feature set':<18}{'AUC':>8}   {'95% CI':>18}   {'n':>6}")
    print("-" * 78)
    rows = {}
    for name in ("clinical", "clinical_diet"):
        auc = roc_auc_score(y_te, preds[name])
        lo, hi = boot_ci(y_te, preds[name])
        rows[name] = (auc, lo, hi)
        print(f"{name:<18}{auc:>8.4f}   [{lo:.4f}, {hi:.4f}]   {len(y_te):>6}")
    print("-" * 78)

    a1, a2, z, p = delong_test(y_te, preds["clinical_diet"], preds["clinical"])
    diff = rows["clinical_diet"][0] - rows["clinical"][0]
    print()
    print("DeLong, CLINICAL_DIET vs CLINICAL (paired):")
    print(f"  AUC difference : {diff:+.4f}")
    print(f"  z              : {z:+.4f}")
    print(f"  two-sided P    : {p:.4f}")
    print()
    print("NOTE: no wearable arm. NHANES 2017-2018 as bundled by the nhanes package")
    print("      contains no accelerometry, so the manuscript's FULL feature set")
    print("      (resting HR, steps, MVPA, sedentary hours) cannot be constructed.")

    out = pd.DataFrame({
        "y_true": y_te,
        "p_clinical": preds["clinical"],
        "p_clinical_diet": preds["clinical_diet"],
    })
    out.to_csv("ablation_predictions.csv", index=False)
    print(f"\nwrote ablation_predictions.csv  ({len(out)} rows)")


if __name__ == "__main__":
    main()
