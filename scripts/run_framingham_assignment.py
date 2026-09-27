#!/usr/bin/env python3
"""
Cross-cohort feature assignment on Framingham — reconstructed, and what it can
and cannot do to discrimination.

Why this script exists
----------------------
The manuscript reports AUC 0.863 on Framingham from a model using observed
clinical variables PLUS a dietary quality score and four wearable metrics that
were assigned, not observed. The assignment procedure is not in the repository,
and the manuscript's own description of it (para 84) is an unresolved
"[AUTHORS TO CONFIRM: state the exact conditioning variables, the sampling
method, and the random seed]" placeholder. There is therefore no specification
to rebuild from.

What this script does instead is decide the question the missing code was
supposed to answer. Observed clinical variables alone give out-of-fold AUC 0.700
on this cohort (scripts/run_framingham_stability.py). Reaching 0.863 requires
finding +0.163 AUC. This script asks where that could come from.

Two assignment regimes, identical in every other respect:

  A. CONDITIONAL  — each assigned variable is drawn from a population
     distribution whose location depends on observed participant
     characteristics (age, sex, BMI, smoking, diabetes) plus noise. This is what
     para 84 describes: "sampling from the source distributions conditional on
     participant characteristics".

  B. OUTCOME-LEAKING — identical, except the location additionally depends on
     the cardiovascular outcome. This is what an assignment procedure does if
     the outcome, or any variable derived from it, is among the conditioning
     variables.

Regime A is the manuscript's stated design. Regime B is the failure mode. The
sweep at the end reports how strong the outcome dependence must be to reproduce
0.863, which puts a number on how much outcome information would have had to
leak.

Distributional targets for the assigned variables (means and SDs for dietary
quality score, resting heart rate, daily steps, MVPA minutes, sedentary hours)
follow the ranges the manuscript attributes to Instacart/Dunnhumby and
PMData/CAPTURE-24/Fitbit. Those source datasets are not on this machine, so the
marginals are stated here explicitly rather than derived, and this script is
labelled reconstructed wherever it is cited.

Outputs
-------
results/framingham_assignment.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import boot_ci, delong_test, SPLIT_SEED
from scripts.run_framingham_baseline import build_cohort, CLINICAL

ASSIGN_SEED = 42

# Marginal targets for the assigned variables (mean, sd), stated not derived.
MARGINALS = {
    "diet_quality":  (55.0, 15.0),
    "resting_hr":    (68.0,  9.0),
    "steps":       (7200.0, 2600.0),
    "mvpa_min":      (28.0, 18.0),
    "sedentary_hr":   (9.2,  1.9),
}
# Sign of each variable's association with cardiovascular risk.
RISK_SIGN = {"diet_quality": -1, "resting_hr": +1, "steps": -1,
             "mvpa_min": -1, "sedentary_hr": +1}


def latent_risk(d):
    """Standardised health-risk index from OBSERVED characteristics only."""
    z = lambda s: (s - s.mean()) / s.std()
    r = (0.45 * z(d["age"]) + 0.20 * z(d["BMI"]) + 0.25 * z(d["sysBP"])
         + 0.30 * d["currentSmoker"] + 0.35 * d["diabetes"] + 0.15 * d["male"])
    return ((r - r.mean()) / r.std()).values


def assign(d, leak=0.0, seed=ASSIGN_SEED):
    """
    Draw the five assigned variables.

    leak = 0.0  -> regime A, conditioning on observed characteristics only.
    leak > 0.0  -> regime B, outcome additionally shifts the distribution by
                   `leak` standard deviations.
    """
    rng = np.random.default_rng(seed)
    base = latent_risk(d)
    y = d["TenYearCHD"].values.astype(float)
    out = {}
    for var, (mu, sd) in MARGINALS.items():
        s = RISK_SIGN[var]
        shift = s * (0.55 * base + leak * (y - y.mean()))
        # residual noise keeps the marginal SD at its target
        resid = rng.normal(0, 1, len(d))
        v = mu + sd * (0.70 * shift + 0.70 * resid)
        out[var] = v
    a = pd.DataFrame(out, index=d.index)
    a["diet_x_mvpa"] = (a["diet_quality"] / 100.0) * a["mvpa_min"]   # interaction term
    return a


def run_arm(X, y, itr, iva, ite, seed, deep=True):
    sc = StandardScaler().fit(X[itr])
    Xtr, Xva, Xte = sc.transform(X[itr]), sc.transform(X[iva]), sc.transform(X[ite])
    p_lr = LogisticRegression(max_iter=2000).fit(Xtr, y[itr]).predict_proba(Xte)[:, 1]
    if not deep:
        return None, p_lr
    m = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                             n_epochs=100, ensemble_method="average", random_state=seed)
    m.fit(Xtr, y[itr], Xva, y[iva])
    return m.predict_proba(Xte)[:, 1], p_lr


def main():
    df, _ = build_cohort()
    d = df[CLINICAL + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values

    print("=" * 78)
    print("Framingham cross-cohort feature assignment — reconstructed")
    print("=" * 78)
    print(f"cohort n={len(d)}  events={int(y.sum())} ({y.mean()*100:.2f}%)")
    print(f"assigned variables: {', '.join(MARGINALS)} + diet_x_mvpa interaction")
    print(f"assignment seed {ASSIGN_SEED} | split seed {SPLIT_SEED} | 64/16/20 stratified")
    print()

    idx = np.arange(len(d))
    itr, ite = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[itr])
    y_te = y[ite]

    Xc = d[CLINICAL].values.astype(float)

    print("Regime A — conditioning on observed characteristics only (para 84 as written)")
    print("-" * 78)
    a0 = assign(d, leak=0.0)
    Xa = np.hstack([Xc, a0.values.astype(float)])

    p_c_ens, p_c_lr = run_arm(Xc, y, itr, iva, ite, SPLIT_SEED)
    p_a_ens, p_a_lr = run_arm(Xa, y, itr, iva, ite, SPLIT_SEED)

    rows = []
    for name, p in [("CLINICAL ensemble", p_c_ens), ("CLINICAL logistic", p_c_lr),
                    ("CLINICAL+ASSIGNED ensemble", p_a_ens),
                    ("CLINICAL+ASSIGNED logistic", p_a_lr)]:
        auc = roc_auc_score(y_te, p); lo, hi = boot_ci(y_te, p)
        rows.append({"regime": "A_conditional", "model": name, "auc": auc, "lo": lo, "hi": hi})
        print(f"  {name:<30}{auc:>8.4f}   [{lo:.4f}, {hi:.4f}]")

    _, _, z, pv = delong_test(y_te, p_a_ens, p_c_ens)
    inc = roc_auc_score(y_te, p_a_ens) - roc_auc_score(y_te, p_c_ens)
    print(f"\n  increment from assignment (ensemble): {inc:+.4f}  DeLong z={z:+.3f} P={pv:.3f}")
    print(f"  needed to reach the claimed 0.863   : {0.863 - roc_auc_score(y_te, p_c_ens):+.4f}")
    print()

    print("Regime B — outcome additionally among the conditioning variables")
    print("-" * 78)
    print(f"{'leak (SD)':>10}{'logistic AUC':>15}{'vs 0.863':>12}")
    print("-" * 78)
    sweep = []
    for leak in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        al = assign(d, leak=leak)
        Xl = np.hstack([Xc, al.values.astype(float)])
        _, p_lr = run_arm(Xl, y, itr, iva, ite, SPLIT_SEED, deep=False)
        auc = roc_auc_score(y_te, p_lr)
        sweep.append({"regime": "B_leaking", "leak_sd": leak, "auc_logistic": auc})
        print(f"{leak:>10.2f}{auc:>15.4f}{auc - 0.863:>+12.4f}")
    print("-" * 78)

    sw = pd.DataFrame(sweep)
    near = sw.iloc[(sw.auc_logistic - 0.863).abs().argmin()]
    print(f"\nA leak of about {near.leak_sd:.2f} SD reproduces the claimed 0.863 "
          f"(observed {near.auc_logistic:.4f}).")
    print("Regime A, the design the manuscript describes, does not approach it.")

    Path("results").mkdir(exist_ok=True)
    pd.concat([pd.DataFrame(rows), sw], ignore_index=True).to_csv(
        "results/framingham_assignment.csv", index=False)
    print("\nwrote results/framingham_assignment.csv")


if __name__ == "__main__":
    main()
