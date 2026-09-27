#!/usr/bin/env python3
"""
Table 3 causal estimates — can they be produced from the real cohorts?

The manuscript (para 158) reports that backdoor-adjusted structural causal
modelling "applied to the real observational development cohort data (C1-C2)"
gives a hazard ratio of 0.76 (95% CI 0.68-0.85) for improving dietary quality
from the 25th to the 75th percentile, with an E-value of 2.14.

Para 164 states the adjustment set: age, sex, race and ethnicity, educational
attainment, household income, and smoking status, with BMI, lipids, blood
pressure and diabetes treated as mediators and all estimates reported as total
effects.

Reviewer DS, major comment 4, asks for the adjustment set to be justified and
for total versus direct effects to be clarified. This script checks whether the
stated procedure is executable on the stated cohorts.

Outputs
-------
results/framingham_causal.csv
"""

import sys, warnings, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from scripts.run_framingham_baseline import build_cohort
from scripts.run_framingham_assignment import assign

STATED_ADJUSTMENT = ["age", "sex", "race and ethnicity",
                     "educational attainment", "household income", "smoking status"]
# What each maps to in the Framingham teaching file, or None if absent.
FRAMINGHAM_MAP = {"age": "age", "sex": "male", "race and ethnicity": None,
                  "educational attainment": "education", "household income": None,
                  "smoking status": "currentSmoker"}


def e_value(rr):
    """VanderWeele & Ding E-value for a risk/hazard ratio."""
    r = rr if rr >= 1 else 1.0 / rr
    return r + np.sqrt(r * (r - 1))


def main():
    df, _ = build_cohort()

    print("=" * 78)
    print("Table 3 causal estimates — executability on the real cohorts")
    print("=" * 78)
    print()

    print("1) Is the stated adjustment set constructible?")
    print("-" * 78)
    print(f"{'stated adjustment variable':<28}{'Framingham':>14}{'UCI':>10}")
    print("-" * 78)
    uci_has = {"age": True, "sex": True, "race and ethnicity": False,
               "educational attainment": False, "household income": False,
               "smoking status": False}
    feasible = []
    for v in STATED_ADJUSTMENT:
        col = FRAMINGHAM_MAP[v]
        fh = col is not None and col in df.columns
        if fh:
            feasible.append(col)
        print(f"{v:<28}{'YES' if fh else 'ABSENT':>14}{'YES' if uci_has[v] else 'ABSENT':>10}")
    print("-" * 78)
    print(f"  constructible in BOTH cohorts: age, sex only (2 of 6)")
    print(f"  constructible in Framingham  : {', '.join(feasible)} ({len(feasible)} of 6)")
    print()

    print("2) Is a hazard ratio estimable?")
    print("-" * 78)
    # A follow-up time column would have to be continuous and not the outcome itself.
    time_cols = [c for c in df.columns
                 if any(k in c.lower() for k in ("time", "futime", "follow", "duration", "tte"))]
    print(f"  time-to-event / follow-up columns in the cohort: {time_cols if time_cols else 'NONE'}")
    print(f"  (all columns: {', '.join(df.columns)})")
    print("  TenYearCHD is a binary 10-year indicator with no event times.")
    print("  -> A hazard ratio cannot be estimated from this cohort. Only a risk")
    print("     ratio or odds ratio is defined.")
    print()

    print("3) What the stated contrast actually yields here")
    print("-" * 78)
    d = df.dropna(subset=feasible + ["BMI", "sysBP", "diabetes", "TenYearCHD"]).reset_index(drop=True)
    a = assign(d, leak=0.0)
    d = d.assign(diet_quality=a["diet_quality"].values)

    q25, q75 = np.percentile(d["diet_quality"], [25, 75])
    print(f"  assigned dietary quality score: 25th pct {q25:.1f}, 75th pct {q75:.1f}")
    print(f"  (manuscript states 32 and 58)")
    print(f"  n={len(d)}  events={int(d.TenYearCHD.sum())}")
    print()

    rows = []
    specs = [
        ("feasible subset of stated set", feasible),
        ("age + sex only (both cohorts)", ["age", "male"]),
        ("+ mediators (BMI, sysBP, diabetes)", feasible + ["BMI", "sysBP", "diabetes"]),
    ]
    for label, covars in specs:
        X = d[["diet_quality"] + covars].astype(float)
        X = sm.add_constant(X)
        m = sm.GLM(d["TenYearCHD"].astype(float), X,
                   family=sm.families.Poisson()).fit(cov_type="HC0")
        beta = m.params["diet_quality"]
        se = m.bse["diet_quality"]
        rr = np.exp(beta * (q75 - q25))
        lo = np.exp((beta - 1.96 * se) * (q75 - q25))
        hi = np.exp((beta + 1.96 * se) * (q75 - q25))
        ev = e_value(rr)
        rows.append({"adjustment": label, "rr": rr, "lo": lo, "hi": hi, "e_value": ev})
        print(f"  {label:<36} RR {rr:.3f} ({lo:.3f}-{hi:.3f})  E-value {ev:.2f}")

    print("-" * 78)
    print(f"  manuscript claims               HR 0.760 (0.680-0.850)  E-value 2.14")
    print()
    print("The assigned dietary score was drawn conditional on age, BMI, systolic BP,")
    print("smoking and diabetes. Under the stated adjustment set, BMI, blood pressure")
    print("and diabetes are treated as mediators and left unadjusted, so the assigned")
    print("score retains their association with the outcome. Any apparent protective")
    print("effect is that association re-expressed, not a dietary effect.")

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/framingham_causal.csv", index=False)
    print("\nwrote results/framingham_causal.csv")


if __name__ == "__main__":
    main()
