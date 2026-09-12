"""
Figure 3 — discrimination on the real cohorts.

Built from saved out-of-fold predictions rather than a single held-out split, so
every participant contributes exactly one out-of-sample prediction and the curves
are the most stable estimates available.

Inputs : results/framingham_oof_predictions.csv, results/nhanes_oof_predictions.csv
Outputs: results/figure3_roc.png / .svg
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

from scripts.run_nhanes_ablation import boot_ci

INK, MUTED = "#1a1a1a", "#555555"


def panel(ax, series, title, note):
    for label, y, p, color, style in series:
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        lo, hi = boot_ci(y, p)
        ax.plot(fpr, tpr, color=color, lw=2.0, ls=style,
                label=f"{label}  AUC {auc:.3f} ({lo:.3f}–{hi:.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", lw=1.0, ls=(0, (4, 3)))
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", color=INK)
    ax.legend(loc="lower right", fontsize=8.6, frameon=True)
    ax.grid(alpha=0.22, ls=":")
    ax.text(0.02, 0.97, note, transform=ax.transAxes, va="top", fontsize=8, color=MUTED)


def main():
    f = pd.read_csv("results/framingham_oof_predictions.csv")
    n = pd.read_csv("results/nhanes_oof_predictions.csv")
    ncol = "oof_pred" if "oof_pred" in n.columns else n.columns[1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    panel(axes[0],
          [("Deep ensemble", f.y_true.values, f.oof_ensemble.values, "#3b6ea5", "-"),
           ("Logistic regression", f.y_true.values, f.oof_logistic.values, "#c07d28", "-")],
          "A.  Framingham — 10-year incident CHD",
          f"n={len(f):,}, {int(f.y_true.sum())} events\nstratified 5-fold out-of-fold")
    panel(axes[1],
          [("Deep ensemble", n.y_true.values, n[ncol].values, "#4a8a4a", "-")],
          "B.  NHANES 2017-2018 — lifetime self-reported MI or stroke",
          f"n={len(n):,}, {int(n.y_true.sum())} events\nstratified 5-fold out-of-fold")

    fig.suptitle("Discrimination on the real cohorts", fontsize=14, fontweight="bold",
                 color=INK, y=1.00)
    fig.text(0.5, -0.03,
             "Curves are out-of-fold, so every participant contributes one out-of-sample "
             "prediction. The two cohorts model different outcome constructs and their AUCs "
             "are not directly comparable.",
             ha="center", fontsize=8.4, color=MUTED)
    fig.tight_layout()
    fig.savefig("results/figure3_roc.svg", bbox_inches="tight", pad_inches=0.18)
    fig.savefig("results/figure3_roc.png", dpi=200, bbox_inches="tight", pad_inches=0.18)
    print("wrote results/figure3_roc.png/.svg")
    for lbl, y, p in [("Framingham ensemble", f.y_true, f.oof_ensemble),
                      ("Framingham logistic", f.y_true, f.oof_logistic),
                      ("NHANES ensemble", n.y_true, n[ncol])]:
        print(f"  {lbl:<22} AUC {roc_auc_score(y, p):.4f}")


if __name__ == "__main__":
    main()
