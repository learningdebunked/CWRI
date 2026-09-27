"""
Subgroup discrimination and Cochran's Q heterogeneity test on real NHANES data.

Implements exactly the derivation the manuscript describes:
  * subgroup-specific AUCs and their standard errors by bootstrap (1,000 iterations)
  * inverse-variance weights (1 / SE^2)
  * pooled weighted mean AUC
  * Q = weighted sum of squared deviations of subgroup AUCs from the pooled mean
  * Q referred to chi-square with (number of subgroups - 1) degrees of freedom

Predictions are out-of-fold from stratified 5-fold cross-validation over the full
complete-case cohort, so every participant contributes one out-of-sample
prediction and subgroups retain enough events to estimate an AUC.
"""

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import DIET, build_dataset

SEED = 42
N_BOOT = 1000
MIN_EVENTS = 10  # below this an AUC is not estimated


def subgroup_auc_se(y, p, n_boot=N_BOOT, seed=SEED):
    """AUC and bootstrap SE within one subgroup."""
    y = np.asarray(y); p = np.asarray(p)
    if y.sum() < MIN_EVENTS or (len(y) - y.sum()) < MIN_EVENTS:
        return np.nan, np.nan, int(y.sum()), len(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(pos, len(pos), replace=True),
                             rng.choice(neg, len(neg), replace=True)])
        boots.append(roc_auc_score(y[bi], p[bi]))
    return roc_auc_score(y, p), float(np.std(boots, ddof=1)), int(y.sum()), len(y)


def cochran_q(aucs, ses):
    """Inverse-variance weighted heterogeneity statistic, as described in Methods."""
    aucs = np.asarray(aucs, float); ses = np.asarray(ses, float)
    ok = np.isfinite(aucs) & np.isfinite(ses) & (ses > 0)
    aucs, ses = aucs[ok], ses[ok]
    if len(aucs) < 2:
        return np.nan, np.nan, np.nan, np.nan
    w = 1.0 / ses ** 2
    pooled = np.sum(w * aucs) / np.sum(w)
    Q = float(np.sum(w * (aucs - pooled) ** 2))
    dfree = len(aucs) - 1
    return Q, dfree, float(stats.chi2.sf(Q, dfree)), float(pooled)


def main():
    df = build_dataset()
    cols = DIET + ["cvd_outcome"]
    d = df[cols].dropna().reset_index(drop=True)
    y = d["cvd_outcome"].astype(int).values
    X = d[DIET].values.astype(float)

    print(f"cohort {len(d)} | events {int(y.sum())} ({y.mean()*100:.2f}%)")
    print("generating out-of-fold predictions (stratified 5-fold)...")

    oof = np.zeros(len(d))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (tr_all, te) in enumerate(skf.split(X, y), 1):
        tr, va = train_test_split(tr_all, test_size=0.20, random_state=SEED, stratify=y[tr_all])
        sc = StandardScaler().fit(X[tr])
        m = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                                 n_epochs=100, ensemble_method="average", random_state=SEED)
        m.fit(sc.transform(X[tr]), y[tr], sc.transform(X[va]), y[va])
        oof[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        print(f"  fold {k}/5 done  (fold AUC {roc_auc_score(y[te], oof[te]):.4f})")

    print(f"\noverall out-of-fold AUC: {roc_auc_score(y, oof):.4f}")
    pd.DataFrame({"y_true": y, "p_oof": oof}).to_csv("results/nhanes_oof_predictions.csv", index=False)

    # ---- subgroup definitions ----
    age = d["age"].values
    groups = {
        "Age": [("<55 years", age < 55), ("55-65 years", (age >= 55) & (age <= 65)), (">65 years", age > 65)],
        "Sex": [("Male", d["sex"].values == 1), ("Female", d["sex"].values == 0)],
        "Diabetes": [("Diabetes", d["diabetes"].values == 1), ("No diabetes", d["diabetes"].values == 0)],
        "Smoking": [("Current smoker", d["current_smoker"].values == 1),
                    ("Not current smoker", d["current_smoker"].values == 0)],
        "Predicted risk": [("<5%", oof < 0.05), ("5-10%", (oof >= 0.05) & (oof < 0.10)),
                           ("10-20%", (oof >= 0.10) & (oof < 0.20)), (">=20%", oof >= 0.20)],
    }

    rows = []
    print("\n" + "=" * 78)
    print(f"{'subgroup':<24}{'n':>7}{'events':>8}{'AUC':>9}{'SE':>9}")
    print("=" * 78)
    for gname, levels in groups.items():
        aucs, ses = [], []
        print(f"{gname}:")
        for label, mask in levels:
            auc, se, ev, n = subgroup_auc_se(y[mask], oof[mask])
            aucs.append(auc); ses.append(se)
            shown = f"{auc:.4f}" if np.isfinite(auc) else "  n/a"
            se_s = f"{se:.4f}" if np.isfinite(se) else "  n/a"
            print(f"  {label:<22}{n:>7}{ev:>8}{shown:>9}{se_s:>9}")
            rows.append(dict(group=gname, level=label, n=n, events=ev, auc=auc, se=se))
        Q, dfree, p, pooled = cochran_q(aucs, ses)
        if np.isfinite(Q):
            print(f"  -> pooled AUC {pooled:.4f} | Cochran Q={Q:.2f}, df={dfree}, P={p:.3f}")
        else:
            print(f"  -> insufficient events for a heterogeneity test")
        rows.append(dict(group=gname, level="__Q__", n=None, events=None, auc=Q, se=dfree,
                         q=Q, df=dfree, p=p, pooled=pooled))
        print()

    pd.DataFrame(rows).to_csv("results/nhanes_subgroup_results.csv", index=False)
    print("wrote results/nhanes_subgroup_results.csv and results/nhanes_oof_predictions.csv")


if __name__ == "__main__":
    main()
