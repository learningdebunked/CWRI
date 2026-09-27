#!/usr/bin/env python3
"""
Table 2 — model performance comparison on the Framingham held-out partition.

Comparators
-----------
The manuscript compares against SCORE2 and the Framingham Risk Score. Both
published scores require high-density lipoprotein cholesterol, which the
Framingham teaching dataset does not contain, so neither can be computed on this
cohort. Rather than assert coefficients that cannot be checked against the data,
we report two baselines that are fully reproducible here:

  * Logistic regression on the same clinical feature set given to the networks.
  * Logistic regression on the office-based traditional risk factors only
    (age, sex, BMI, systolic BP, BP treatment, smoking, diabetes) - the variable
    set of the non-laboratory Framingham office model.

Both are fitted on the training partition only and evaluated on the held-out
test partition, so they are honest out-of-sample comparators.

Outputs
-------
results/framingham_table2.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning, DeepLearningClassifier
from scripts.run_nhanes_ablation import boot_ci, delong_test, SPLIT_SEED
from scripts.run_framingham_baseline import build_cohort, CLINICAL

OFFICE = ["age", "male", "BMI", "sysBP", "BPMeds", "currentSmoker", "diabetes"]


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def hosmer_lemeshow(y, p, g=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), g, labels=False)
    chi = 0.0
    for k in range(g):
        m = q == k
        o1, e1 = y[m].sum(), p[m].sum()
        n = m.sum()
        o0, e0 = n - o1, n - e1
        if e1 > 0: chi += (o1 - e1) ** 2 / e1
        if e0 > 0: chi += (o0 - e0) ** 2 / e0
    return chi, stats.chi2.sf(chi, g - 2)


def op_metrics(y, p, thresh):
    pred = (p >= thresh).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    tn = ((pred == 0) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    return (tp / (tp + fn) if tp + fn else np.nan,
            tn / (tn + fp) if tn + fp else np.nan,
            tp / (tp + fp) if tp + fp else np.nan,
            tn / (tn + fn) if tn + fn else np.nan)


def nri_idi(y, p_new, p_ref):
    """Continuous (category-free) NRI and IDI, relative to the reference model."""
    ev, ne = y == 1, y == 0
    up_e = (p_new[ev] > p_ref[ev]).mean(); dn_e = (p_new[ev] < p_ref[ev]).mean()
    up_n = (p_new[ne] > p_ref[ne]).mean(); dn_n = (p_new[ne] < p_ref[ne]).mean()
    nri = (up_e - dn_e) + (dn_n - up_n)
    idi = (p_new[ev].mean() - p_ref[ev].mean()) - (p_new[ne].mean() - p_ref[ne].mean())
    return nri, idi


def main():
    df, _ = build_cohort()
    cols = sorted(set(CLINICAL + OFFICE))
    d = df[cols + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values

    idx = np.arange(len(d))
    itr, ite = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[itr])
    y_te = y[ite]

    print("=" * 78)
    print("Table 2 — Framingham held-out performance")
    print("=" * 78)
    print(f"n={len(d)}  train {len(itr)} / val {len(iva)} / test {len(ite)}  "
          f"test events {int(y_te.sum())}")
    print("SCORE2 and the published Framingham Risk Score require HDL cholesterol,")
    print("which this cohort does not contain; both are therefore not computable here.")
    print()

    X = d[CLINICAL].values.astype(float)
    sc = StandardScaler().fit(X[itr])
    Xtr, Xva, Xte = sc.transform(X[itr]), sc.transform(X[iva]), sc.transform(X[ite])

    preds = {}
    ens = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                               n_epochs=100, ensemble_method="average",
                               random_state=SPLIT_SEED)
    ens.fit(Xtr, y[itr], Xva, y[iva])
    preds["CWRI Ensemble"] = ens.predict_proba(Xte)[:, 1]
    print(f"  ensemble          AUC {roc_auc_score(y_te, preds['CWRI Ensemble']):.4f}")

    for arch, label in [("tabnet", "TabNet"), ("transformer", "FT-Transformer"),
                        ("mlp", "MLP-Attention")]:
        m = DeepLearningClassifier(architecture=arch, n_epochs=100,
                                   random_state=SPLIT_SEED, verbose=False)
        m.fit(Xtr, y[itr], Xva, y[iva])
        preds[label] = m.predict_proba(Xte)[:, 1]
        print(f"  {label:<17} AUC {roc_auc_score(y_te, preds[label]):.4f}")

    preds["Logistic (clinical)"] = LogisticRegression(max_iter=2000).fit(
        Xtr, y[itr]).predict_proba(Xte)[:, 1]
    Xo = d[OFFICE].values.astype(float)
    sco = StandardScaler().fit(Xo[itr])
    preds["Traditional risk factors"] = LogisticRegression(max_iter=2000).fit(
        sco.transform(Xo[itr]), y[itr]).predict_proba(sco.transform(Xo[ite]))[:, 1]
    for k in ("Logistic (clinical)", "Traditional risk factors"):
        print(f"  {k:<17} AUC {roc_auc_score(y_te, preds[k]):.4f}")

    ref = preds["Traditional risk factors"]
    thresh = float(np.quantile(ref, 1 - y_te.mean()))
    print(f"\noperating threshold = {thresh:.3f} (prevalence-matched)\n")

    rows = []
    for name, p in preds.items():
        auc = roc_auc_score(y_te, p); lo, hi = boot_ci(y_te, p)
        sens, spec, ppv, npv = op_metrics(y_te, p, thresh)
        chi, hlp = hosmer_lemeshow(y_te, p)
        nri, idi = nri_idi(y_te, p, ref) if name != "Traditional risk factors" else (np.nan, np.nan)
        _, _, z, pv = delong_test(y_te, p, ref) if name != "Traditional risk factors" else (0, 0, np.nan, np.nan)
        rows.append({"model": name, "auc": auc, "lo": lo, "hi": hi,
                     "sens": sens, "spec": spec, "ppv": ppv, "npv": npv,
                     "brier": brier_score_loss(y_te, p), "ece": ece(y_te, p),
                     "hl_chi2": chi, "hl_p": hlp, "nri": nri, "idi": idi,
                     "delong_p_vs_traditional": pv})

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    t.to_csv("results/framingham_table2.csv", index=False)
    print("\nwrote results/framingham_table2.csv")


if __name__ == "__main__":
    main()
