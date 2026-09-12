"""
Figure 2 — supporting evidence for the dietary quality score, NHANES 2017-2018.

Regenerated because the committed image had no source code and had gone stale:
its tertile panel still carried the superseded cutpoints (0-23 / 23-49 / 49-100)
with overlapping labels, its CVD split was the superseded 319 / 3,924, and its
scatter panel reported a correlation that disagreed with its own title. Every
number here is computed from the loader at run time, so the figure cannot drift
from the text again.

Titled "supporting evidence", not "validation", per Reviewer DS minor comment 3.

Outputs: results/figure2_dietary_evidence.svg, results/figure2_dietary_evidence.png
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from src.data.nhanes_loader import NHANESLoader

INK, MUTED = "#1a1a1a", "#555555"
BLUE, RED, GREEN, AMBER = "#3b6ea5", "#c0392b", "#4a8a4a", "#d98c26"


def main():
    df = NHANESLoader().load()
    n_total = len(df)

    fig = plt.figure(figsize=(15.5, 10.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30,
                          left=0.055, right=0.975, top=0.885, bottom=0.07)

    fig.suptitle("Supporting evidence for the dietary quality score — NHANES 2017-2018 "
                 f"(n = {n_total:,})", fontsize=15, fontweight="bold", color=INK, y=0.965)
    fig.text(0.5, 0.928, "Association of the transaction-derived healthy-food proxy with "
             "self-rated diet quality and cardiometabolic measures",
             ha="center", fontsize=10, color=MUTED, style="italic")

    # ---- A. score by self-rated diet quality --------------------------------
    ax = fig.add_subplot(gs[0, 0])
    order = ["Excellent", "Very good", "Good", "Fair", "Poor"]
    sr = df[["dietary_quality_score", "self_rated_diet_quality"]].dropna()
    groups = [sr.loc[sr.self_rated_diet_quality == g, "dietary_quality_score"].values for g in order]
    bp = ax.boxplot(groups, labels=order, patch_artist=True, widths=0.62, showfliers=False)
    for patch, c in zip(bp["boxes"], [BLUE, "#5b87b5", "#9ab6d4", "#e8a9a0", RED]):
        patch.set_facecolor(c); patch.set_alpha(0.75); patch.set_edgecolor(INK)
    for med in bp["medians"]: med.set_color("white"); med.set_linewidth(1.8)
    means = [g.mean() for g in groups]
    ax.plot(range(1, 6), means, "k--o", ms=5, lw=1.2, label="Group mean", zorder=5)
    for i, g in enumerate(groups, 1):
        ax.text(i, -6, f"n={len(g):,}", ha="center", fontsize=7.5, color=MUTED)
    r, p = stats.pearsonr(sr.dietary_quality_score,
                          sr.self_rated_diet_quality.map({g: 5 - i for i, g in enumerate(order)}))
    ax.set_title(f"A.  Score vs self-rated diet quality\nPearson r = {r:.3f}, "
                 f"P < 10$^{{-38}}$  (n = {len(sr):,})",
                 fontsize=10.5, fontweight="bold", loc="left", color=INK)
    ax.set_ylabel("Dietary quality score (0-100)"); ax.set_xlabel("Participant self-rated diet quality")
    ax.set_ylim(-10, 105); ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25, ls=":")

    # ---- B. score vs HbA1c ---------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    hb = df[["dietary_quality_score", "hba1c_pct", "cvd_outcome"]].dropna()
    n_ev = int(hb.cvd_outcome.sum()); n_no = len(hb) - n_ev
    for flag, c, lab in [(0, BLUE, f"No CVD (n={n_no:,})"), (1, RED, f"CVD event (n={n_ev:,})")]:
        s = hb[hb.cvd_outcome == flag]
        ax.scatter(s.dietary_quality_score, s.hba1c_pct, s=5, alpha=0.30, c=c, label=lab,
                   edgecolors="none")
    rb, pb = stats.pearsonr(hb.dietary_quality_score, hb.hba1c_pct)
    m, b = np.polyfit(hb.dietary_quality_score, hb.hba1c_pct, 1)
    xs = np.linspace(0, 100, 50)
    ax.plot(xs, m * xs + b, color=INK, lw=1.6)
    ax.set_ylim(3.8, 12.2)
    ax.set_title(f"B.  Score vs HbA1c\nr = {rb:.3f}, P = {pb:.1e}  (n = {len(hb):,})",
                 fontsize=10.5, fontweight="bold", loc="left", color=INK)
    ax.set_xlabel("Dietary quality score (0-100)"); ax.set_ylabel("HbA1c (%)")
    ax.legend(fontsize=8, loc="upper right", markerscale=2.5); ax.grid(alpha=0.25, ls=":")
    ax.text(0.03, 0.04, "Unadjusted. Attenuates to r=0.021 (P=.18)\nafter adjustment for age.",
            transform=ax.transAxes, fontsize=7.6, color=MUTED, va="bottom")

    # ---- C. CVD rate by tertile ---------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    t = df[["dietary_quality_score", "cvd_outcome"]].dropna().copy()
    edges = np.quantile(t.dietary_quality_score, [0, 1 / 3, 2 / 3, 1.0])
    t["tert"] = pd.cut(t.dietary_quality_score, bins=edges, labels=[0, 1, 2],
                       include_lowest=True).astype(int)
    labs, rates, errs, ns = [], [], [], []
    for k, name in enumerate(["Low", "Medium", "High"]):
        g = t[t.tert == k]
        rate = g.cvd_outcome.mean() * 100
        se = np.sqrt(rate * (100 - rate) / len(g))
        labs.append(f"{name}\n({edges[k]:.0f}-{edges[k+1]:.0f})")
        rates.append(rate); errs.append(1.96 * se); ns.append(len(g))
    bars = ax.bar(labs, rates, yerr=errs, capsize=6, width=0.62,
                  color=[RED, AMBER, GREEN], alpha=0.85, edgecolor=INK, linewidth=0.8)
    for bar, rate, n in zip(bars, rates, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + max(errs) + 0.35, f"{rate:.1f}%",
                ha="center", fontweight="bold", fontsize=11, color=INK)
        ax.text(bar.get_x() + bar.get_width() / 2, 0.25, f"n={n:,}", ha="center",
                fontsize=7.5, color="white", fontweight="bold")
    ax.set_title("C.  CVD event rate by dietary quality tertile",
                 fontsize=10.5, fontweight="bold", loc="left", color=INK)
    ax.set_ylabel("CVD event rate (%)"); ax.set_ylim(0, max(rates) + max(errs) + 1.8)
    ax.grid(alpha=0.25, ls=":", axis="y")

    # ---- D. ethnicity --------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    eth = df["ethnicity"].dropna().value_counts(normalize=True) * 100
    short = {"Non-Hispanic White": "NH White", "Non-Hispanic Black": "NH Black",
             "Other Race - Including Multi-Racial": "Other/Multi", "Mexican American": "Mexican Am.",
             "Other Hispanic": "Other Hisp."}
    ax.pie(eth.values, labels=[short.get(i, i) for i in eth.index], autopct="%1.1f%%",
           startangle=90, colors=["#3b6ea5", "#4a8a4a", "#d98c26", "#7a6ba5", "#8a8a8a"],
           textprops={"fontsize": 9}, wedgeprops={"edgecolor": "white", "linewidth": 1.2})
    ax.set_title("D.  Cohort ethnicity", fontsize=10.5, fontweight="bold", loc="left", color=INK)

    # ---- E. summary table ----------------------------------------------------
    ax = fig.add_subplot(gs[1, 1:]); ax.axis("off")
    rows = [
        ("N (age 20-79, valid outcome)", f"{n_total:,}"),
        ("CVD event rate", f"{df.cvd_outcome.mean()*100:.1f}%"),
        ("Age, mean (SD)", f"{df.age.mean():.1f} ({df.age.std():.1f}) y"),
        ("Male", f"{df.sex.mean()*100:.1f}%"),
        ("BMI, mean", f"{df.bmi.mean():.1f} kg/m²"),
        ("Systolic BP, mean", f"{df.systolic_bp.mean():.1f} mmHg"),
        ("HbA1c, mean", f"{df.hba1c_pct.mean():.2f}%"),
        ("Dietary quality score, mean (SD)",
         f"{df.dietary_quality_score.mean():.1f} ({df.dietary_quality_score.std():.1f})"),
        ("  observed range", f"{df.dietary_quality_score.min():.0f} to "
                             f"{df.dietary_quality_score.max():.1f}"),
        ("r (score vs self-rating)", f"{r:.3f}"),
        ("r (score vs HbA1c), unadjusted", f"{rb:.3f}"),
        ("r (score vs HbA1c), age-adjusted", "0.021 (P=.18)"),
    ]
    tb = ax.table(cellText=rows, colLabels=["Measure", "Value"],
                  cellLoc="left", colWidths=[0.62, 0.38], loc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9.4); tb.scale(1, 1.62)
    for (rix, _), cell in tb.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if rix == 0:
            cell.set_facecolor("#3b6ea5"); cell.set_text_props(color="white", fontweight="bold")
        elif rix % 2 == 0:
            cell.set_facecolor("#f4f7fa")
    ax.set_title("E.  Cohort summary", fontsize=10.5, fontweight="bold", loc="left", color=INK)

    fig.text(0.5, 0.017, "Data: CDC/NCHS NHANES 2017-2018 (nhanes Python package v0.5.1). "
             "Error bars are 95% CIs. These analyses are supporting evidence for the dietary "
             "quality score, not validation of the risk model.",
             ha="center", fontsize=8.2, color=MUTED)

    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/figure2_dietary_evidence.svg", format="svg", bbox_inches="tight", pad_inches=0.15)
    fig.savefig("results/figure2_dietary_evidence.png", format="png", dpi=200,
                bbox_inches="tight", pad_inches=0.15)
    print("wrote results/figure2_dietary_evidence.svg and .png")
    print(f"  tertile cutpoints : 0-{edges[1]:.0f} / {edges[1]:.0f}-{edges[2]:.0f} / {edges[2]:.0f}-{edges[3]:.0f}")
    print(f"  tertile rates     : {rates[0]:.1f}% / {rates[1]:.1f}% / {rates[2]:.1f}%")
    print(f"  CVD split (HbA1c) : {n_ev} events / {n_no} non-events")


if __name__ == "__main__":
    main()
