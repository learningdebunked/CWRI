#!/usr/bin/env python3
"""
Global SHAP feature importance on the Framingham model (Figure 5, para 182).

The importance ranking reported in the original submission had no producing code
and included LDL cholesterol, which is absent from every cohort in the study.
This script computes the ranking from the model that is actually fitted, over
the observed clinical variables plus the assigned dietary and wearable variables.

The ranking must be read with the caveat already stated in the manuscript: the
assigned variables carry only the information of the characteristics they were
conditioned on, so their apparent importance is a property of the assignment
procedure rather than a measured relationship with cardiovascular risk.

Outputs
-------
results/framingham_shap.csv
results/figure5_shap.png / .svg
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.models.deep_learning import EnsembleDeepLearning
from scripts.run_nhanes_ablation import SPLIT_SEED
from scripts.run_framingham_baseline import build_cohort, CLINICAL
from scripts.run_framingham_assignment import assign

N_BACKGROUND = 25
N_EXPLAIN = 200

PRETTY = {"age": "Age", "male": "Sex", "BMI": "Body mass index",
          "sysBP": "Systolic BP", "diaBP": "Diastolic BP",
          "totChol": "Total cholesterol", "diabetes": "Diabetes",
          "currentSmoker": "Current smoking",
          "diet_quality": "Dietary quality score", "resting_hr": "Resting heart rate",
          "steps": "Daily steps", "mvpa_min": "MVPA minutes",
          "sedentary_hr": "Sedentary hours", "diet_x_mvpa": "Diet x activity"}
ASSIGNED = {"diet_quality", "resting_hr", "steps", "mvpa_min", "sedentary_hr", "diet_x_mvpa"}


def main():
    df, _ = build_cohort()
    d = df[CLINICAL + ["TenYearCHD"]].dropna().reset_index(drop=True)
    y = d["TenYearCHD"].astype(int).values
    a = assign(d, leak=0.0)
    feats = CLINICAL + list(a.columns)
    X = np.hstack([d[CLINICAL].values.astype(float), a.values.astype(float)])

    idx = np.arange(len(d))
    itr, ite = train_test_split(idx, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.20, random_state=SPLIT_SEED, stratify=y[itr])

    sc = StandardScaler().fit(X[itr])
    Xtr, Xva, Xte = sc.transform(X[itr]), sc.transform(X[iva]), sc.transform(X[ite])

    print("=" * 78)
    print("Global SHAP importance — Framingham model")
    print("=" * 78)
    print(f"features ({len(feats)}): {', '.join(feats)}")
    print(f"train {len(itr)} | explaining {N_EXPLAIN} held-out rows against "
          f"{N_BACKGROUND} background clusters")
    print()

    model = EnsembleDeepLearning(architectures=["mlp", "tabnet", "transformer"],
                                 n_epochs=100, ensemble_method="average",
                                 random_state=SPLIT_SEED)
    model.fit(Xtr, y[itr], Xva, y[iva])

    bg = shap.kmeans(Xtr, N_BACKGROUND)
    rng = np.random.default_rng(SPLIT_SEED)
    sample = Xte[rng.choice(len(Xte), min(N_EXPLAIN, len(Xte)), replace=False)]

    expl = shap.KernelExplainer(lambda z: model.predict_proba(z)[:, 1], bg)
    sv = expl.shap_values(sample, nsamples=200, silent=True)
    mean_abs = np.abs(sv).mean(axis=0)

    t = pd.DataFrame({"feature": feats,
                      "label": [PRETTY.get(f, f) for f in feats],
                      "mean_abs_shap": mean_abs,
                      "assigned": [f in ASSIGNED for f in feats]})
    t["share"] = t.mean_abs_shap / t.mean_abs_shap.sum()
    t = t.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    print(f"{'rank':>5}  {'feature':<24}{'mean |SHAP|':>13}{'share':>9}  origin")
    print("-" * 78)
    for i, r in t.iterrows():
        print(f"{i+1:>5}  {r.label:<24}{r.mean_abs_shap:>13.4f}{r.share*100:>8.1f}%  "
              f"{'ASSIGNED' if r.assigned else 'observed'}")
    print("-" * 78)
    obs = t.loc[~t.assigned, "share"].sum() * 100
    asg = t.loc[t.assigned, "share"].sum() * 100
    print(f"observed clinical variables: {obs:.0f}%   assigned variables: {asg:.0f}%")
    top5_assigned = int(t.head(5).assigned.sum())
    print(f"assigned variables among the five highest-ranked: {top5_assigned}")

    Path("results").mkdir(exist_ok=True)
    t.to_csv("results/framingham_shap.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    tt = t.iloc[::-1]
    ax.barh(tt.label, tt.mean_abs_shap,
            color=["#c07d28" if b else "#3b6ea5" for b in tt.assigned],
            edgecolor="#1a1a1a", linewidth=0.6)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global feature importance, Framingham model", fontweight="bold", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, fc="#3b6ea5", ec="#1a1a1a"),
               plt.Rectangle((0, 0), 1, 1, fc="#c07d28", ec="#1a1a1a")]
    ax.legend(handles, ["Observed", "Assigned from population distributions"],
              fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.25, ls=":")
    fig.text(0.5, -0.02, "Assigned variables carry only the information of the characteristics "
             "they were conditioned on;\ntheir importance is a property of the assignment "
             "procedure, not a measured relationship with risk.",
             ha="center", fontsize=8, color="#555555")
    fig.savefig("results/figure5_shap.svg", bbox_inches="tight", pad_inches=0.2)
    fig.savefig("results/figure5_shap.png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    print("\nwrote results/framingham_shap.csv, results/figure5_shap.png/.svg")


if __name__ == "__main__":
    main()
