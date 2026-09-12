"""
Figure 1 — multi-cohort study pipeline and data partitions.

Regenerated to match the analyses actually reported in the manuscript. Emits
both SVG and PNG from the same source so the Word vector image and its raster
fallback cannot diverge.

Outputs: results/figure1_pipeline.svg, results/figure1_pipeline.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_H = 11.8                      # inches; used to convert points -> axes fraction
PT = 1.0 / (72.0 * FIG_H)

INK, MUTED = "#1a1a1a", "#555555"
BLUE, BLUE_E = "#dbe8f5", "#5b87b5"
GREEN, GREEN_E = "#dcecdc", "#5a8a5a"
AMBER, AMBER_E = "#fae3c8", "#c07d28"
GREY, GREY_E = "#ececec", "#9a9a9a"
LILAC, LILAC_E = "#e5e0f0", "#7a6ba5"

PAD = 14 * PT                     # inner top padding


def box(ax, x, y, w, h, title, body="", fc=BLUE, ec=BLUE_E, dashed=False, ts=9.2, bs=7.4):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.007",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
        linestyle=(0, (4, 2)) if dashed else "solid", zorder=2))
    ax.text(x + w / 2, y + h - PAD, title, ha="center", va="top",
            fontsize=ts, fontweight="bold", color=INK, zorder=3, linespacing=1.3)
    if body:
        drop = PAD + (title.count("\n") + 1) * ts * 1.35 * PT + 6 * PT
        ax.text(x + w / 2, y + h - drop, body, ha="center", va="top",
                fontsize=bs, color=MUTED, linespacing=1.5, zorder=3)


def band(ax, y, text):
    ax.text(0.012, y, text, fontsize=10, fontweight="bold", color=INK, va="center")


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, color=color, linewidth=1.0,
                                 shrinkA=0, shrinkB=0, zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(14.5, FIG_H))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.04); ax.axis("off")

    # ---- vertical budget (top -> bottom) ----
    A_Y, A_H = 0.905, 0.090
    B_Y, B_H = 0.788, 0.078
    C_Y, C_H = 0.645, 0.125          # assignment step
    D_Y, D_H = 0.375, 0.220          # cohort partitions
    E_Y, E_H = 0.185, 0.140          # analyses
    F_Y, F_H = 0.020, 0.140          # footer

    # ---------------- A: source datasets ----------------
    band(ax, A_Y + A_H + 0.024, "A.  Source datasets")
    box(ax, 0.02, A_Y, 0.21, A_H, "Retail transactions",
        "Instacart Market Basket\nDunnhumby Complete Journey\n23 food groups", GREEN, GREEN_E)
    box(ax, 0.255, A_Y, 0.205, A_H, "Wearable devices",
        "PMData · CAPTURE-24\nFitbit tracker dataset", GREEN, GREEN_E)
    box(ax, 0.495, A_Y, 0.265, A_H, "Clinical cohorts (real)",
        "UCI Heart Disease, n=918\nFramingham, n=4,189\nNHANES 2017-2018, n=4,881", BLUE, BLUE_E)
    box(ax, 0.79, A_Y, 0.19, A_H, "Synthetic cohort",
        "n=50,000\nNo performance claims", GREY, GREY_E, dashed=True)

    # ---------------- B: derived variables ----------------
    band(ax, B_Y + B_H + 0.020, "B.  Derived variables")
    box(ax, 0.02, B_Y, 0.21, B_H, "Dietary quality score",
        "Health-food expenditure\nratio, rescaled 0-100", GREEN, GREEN_E)
    box(ax, 0.255, B_Y, 0.205, B_H, "Wearable metrics",
        "Resting HR, daily steps,\nMVPA min, sedentary hours", GREEN, GREEN_E)
    arrow(ax, 0.125, A_Y, 0.125, B_Y + B_H, GREEN_E)
    arrow(ax, 0.3575, A_Y, 0.3575, B_Y + B_H, GREEN_E)

    # ---------------- C: assignment step ----------------
    box(ax, 0.02, C_Y, 0.44, C_H,
        "FEATURE ASSIGNMENT STEP\nconstruct-validity limit",
        "NOT observed in UCI or Framingham participants;\n"
        "assigned from population-level distributions.\n"
        "In NHANES the dietary score IS observed.",
        AMBER, AMBER_E, ts=9.2, bs=7.6)
    arrow(ax, 0.125, B_Y, 0.125, C_Y + C_H, AMBER_E)
    arrow(ax, 0.3575, B_Y, 0.3575, C_Y + C_H, AMBER_E)

    # ---------------- D: cohort partitions ----------------
    band(ax, D_Y + D_H + 0.024, "C.  Cohort-specific partitions and outcomes")
    box(ax, 0.02, D_Y, 0.225, D_H, "Framingham",
        "Outcome: incident hard CHD\nover 10 years\n\n"
        "n=4,189; 4,171 complete cases\n"
        "train 2,668 / val 668 / test 835\n"
        "(stratified, seed 42)\n"
        "events 399 / 100 / 125\n\n"
        "PRIMARY risk estimate\n"
        "Diet and wearable inputs ASSIGNED", BLUE, BLUE_E, bs=7.1)
    box(ax, 0.27, D_Y, 0.205, D_H, "UCI Heart Disease",
        "Outcome: angiographic\nstenosis >= 50%\n\nSeparate cross-sectional\ntask, own partitions\n\n"
        "Not used for the 10-year model\n\nDiet and wearable inputs\nASSIGNED", BLUE, BLUE_E, bs=7.2)
    box(ax, 0.50, D_Y, 0.27, D_H, "NHANES 2017-2018",
        "Outcome: self-reported MI\nor stroke (lifetime)\n\n"
        "Ablation: train 2,416 / val 605 /\ntest 756 (stratified, seed 42)\n\n"
        "Subgroups and calibration:\nout-of-fold 5-fold CV, n=3,777\n\n"
        "Dietary score OBSERVED", LILAC, LILAC_E, bs=7.2)
    box(ax, 0.795, D_Y, 0.185, D_H, "Synthetic cohort",
        "Federated learning and\ndifferential privacy\nexperiments only\n\n"
        "No AUC, NRI or IDI\nclaims derived", GREY, GREY_E, dashed=True)

    arrow(ax, 0.155, C_Y, 0.155, D_Y + D_H, AMBER_E)
    arrow(ax, 0.33, C_Y, 0.36, D_Y + D_H, AMBER_E)
    arrow(ax, 0.628, A_Y, 0.628, D_Y + D_H, BLUE_E)
    arrow(ax, 0.888, A_Y, 0.888, D_Y + D_H, GREY_E)

    # ---------------- E: analyses ----------------
    band(ax, E_Y + E_H + 0.024, "D.  Analyses each cohort supports")
    box(ax, 0.02, E_Y, 0.225, E_H, "Discrimination",
        "AUC with DeLong tests,\nreclassification,\ndecision-curve analysis", BLUE, BLUE_E)
    box(ax, 0.27, E_Y, 0.205, E_H, "Causal analysis",
        "Single adjustment set;\nmediators excluded;\ntotal effects;\ncounterfactuals illustrative only",
        BLUE, BLUE_E, bs=7.2)
    box(ax, 0.50, E_Y, 0.27, E_H, "Feature ablation, subgroups\nand calibration",
        "Observed diet vs clinical only;\nCochran's Q heterogeneity;\n"
        "Hosmer-Lemeshow, ECE, slope", LILAC, LILAC_E, ts=8.8, bs=7.4)
    box(ax, 0.795, E_Y, 0.185, E_H, "Federated learning",
        "Multi-client simulation\nwith differential privacy\n\nTechnical feasibility only",
        GREY, GREY_E, dashed=True)

    for x in (0.1325, 0.3725, 0.635, 0.8875):
        arrow(ax, x, D_Y, x, E_Y + E_H)

    # ---------------- footer ----------------
    ax.add_patch(FancyBboxPatch((0.02, F_Y), 0.96, F_H,
                                boxstyle="round,pad=0.003,rounding_size=0.007",
                                facecolor="#f7f7f7", edgecolor="#c9c9c9", linewidth=1.0))
    ax.text(0.5, F_Y + F_H - PAD, "Model inputs: observed versus assigned",
            ha="center", va="top", fontsize=9.2, fontweight="bold", color=INK)
    ax.text(0.5, F_Y + F_H - PAD - 9.2 * 1.35 * PT - 8 * PT,
            "OBSERVED individual-level measurements in every cohort:  age, sex, body mass index, blood pressure,\n"
            "total cholesterol, diabetes status, smoking status, and the cardiovascular outcome.  HDL cholesterol is\n"
            "observed in NHANES only; no cohort contains LDL cholesterol, so no LDL term enters any model.\n"
            "ASSIGNED from population-level distributions in UCI and Framingham only:  dietary quality score, resting heart\n"
            "rate, daily steps, MVPA minutes, sedentary hours, and the diet-by-activity interaction term.\n"
            "NHANES 2017-2018 contains no accelerometry, so no wearable arm or diet-by-activity term exists there.",
            ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.55)

    fig.savefig("results/figure1_pipeline.svg", format="svg", bbox_inches="tight", pad_inches=0.12)
    fig.savefig("results/figure1_pipeline.png", format="png", dpi=200,
                bbox_inches="tight", pad_inches=0.12)
    print("wrote results/figure1_pipeline.svg and results/figure1_pipeline.png")


if __name__ == "__main__":
    main()
