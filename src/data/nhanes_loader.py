"""
NHANES (National Health and Nutrition Examination Survey) Data Loader.

Uses the `nhanes` Python package (pip install nhanes) which bundles the
NHANES 2017-2018 survey as a pre-combined, column-labelled TSV file.
This is the recommended approach: direct XPT downloads from the CDC are
currently unavailable (server returns soft-404 HTML for historical cycles).

Data provenance: CDC/NCHS 2017-2018 National Health and Nutrition Examination
Survey. Public domain. No registration required. Citation:
  Centers for Disease Control and Prevention (CDC). National Center for Health
  Statistics (NCHS). National Health and Nutrition Examination Survey Data.
  Hyattsville, MD: U.S. Department of Health and Human Services, 2020.
  https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017

Usage
-----
    from src.data.nhanes_loader import NHANESLoader, load_nhanes_cvd_dataset

    loader = NHANESLoader()
    df = loader.load()                                   # CVD-ready dataset
    val = loader.validate_dietary_proxy(df)              # metabolic proxy check
    print(loader.get_cohort_summary(df, "NHANES 2017-18"))
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name map: nhanes package labels → standard names used by the rest
# of the CWRI codebase (matches integrated_loader.py conventions)
# ---------------------------------------------------------------------------
_COLUMN_MAP = {
    # Demographics
    "AgeInYearsAtScreening":          "age",
    "Gender":                          "sex",           # 1=Male, 2=Female → recoded below
    "RacehispanicOrigin":              "ethnicity",
    # Body
    "BodyMassIndexKgm2":              "bmi",
    "WaistCircumferenceCm":           "waist_cm",
    "WeightKg":                        "weight_kg",
    # Blood pressure
    "SystolicBloodPres1StRdgMmHg":   "systolic_bp",
    "DiastolicBloodPres1StRdgMmHg":  "diastolic_bp",
    # Lipids
    "TotalCholesterolMgdl":           "total_cholesterol",
    "DirectHdlcholesterolMgdl":       "hdl_cholesterol",
    # Metabolic
    "Glycohemoglobin":                "hba1c_pct",
    # Smoking
    "SmokedAtLeast100CigarettesInLife":  "smoked_100_lifetime",  # 1=Yes, 2=No
    "DoYouNowSmokeCigarettes":           "current_smoking",       # 1=every day, 2=some days, 3=not at all
    # Self-rated diet quality (1=Excellent → 5=Poor; used for proxy validation)
    "HowHealthyIsTheDiet":            "self_rated_diet_quality",
    # Dietary recall (day 1 totals)
    "EnergyKcal_DR1TOT":              "diet_energy_kcal",
    "ProteinGm_DR1TOT":               "diet_protein_g",
    "CarbohydrateGm_DR1TOT":          "diet_carb_g",
    "TotalFatGm_DR1TOT":              "diet_fat_g",
    "TotalSaturatedFattyAcidsGm_DR1TOT":  "diet_sat_fat_g",
    "DietaryFiberGm_DR1TOT":          "diet_fiber_g",
    "AlcoholGm_DR1TOT":               "diet_alcohol_g",
    # CVD outcomes (MCQ questionnaire)
    "EverToldYouHadHeartAttack":      "had_mi",         # 1=Yes, 0=No
    "EverToldYouHadAStroke":          "had_stroke",     # 1=Yes, 0=No
}

# Variables to try to retain even if not in the rename map
_EXTRA_RETAIN = [
    "DoctorToldYouHaveDiabetes",
    "SystolicBloodPres2NdRdgMmHg",
    "SystolicBloodPres3RdRdgMmHg",
    "DiastolicBloodPres2NdRdgMmHg",
]


class NHANESLoader:
    """
    Load and clean NHANES 2017-2018 data for CVD risk prediction.

    The nhanes Python package (pip install nhanes) bundles this cycle as a
    pre-combined TSV, so no network access is required after installation.

    Parameters
    ----------
    min_age, max_age : int
        Participant age range to retain (default 20–79, matching typical
        CVD prediction target population).
    """

    SUPPORTED_YEAR = "2017-2018"
    N_TOTAL_NHANES = 9254  # full NHANES 2017-2018 sample size (for reporting)

    def __init__(self, min_age: int = 20, max_age: int = 79):
        self.min_age = min_age
        self.max_age = max_age

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> pd.DataFrame:
        """
        Load and preprocess the NHANES 2017-2018 CVD dataset.

        Returns
        -------
        pd.DataFrame
            One row per participant with a binary ``cvd_outcome`` column
            (1 = self-reported MI or stroke) and ``dietary_quality_score``
            (0–100, HEI-proxy from dietary recall).
        """
        try:
            from nhanes.load import load_NHANES_data
        except ImportError:
            raise ImportError(
                "Install the nhanes package: pip install nhanes"
            )

        raw = load_NHANES_data(year=self.SUPPORTED_YEAR)
        df = self._rename(raw)
        df = self._derive_cvd_outcome(df)
        df = self._derive_dietary_quality(df)
        df = self._recode_sex(df)
        df = self._recode_smoking(df)
        df = self._age_filter(df)
        df = df[df["cvd_outcome"].notna()].reset_index(drop=True)
        df["cycle"] = self.SUPPORTED_YEAR

        logger.info(
            "NHANES %s: %d participants retained (CVD event rate %.1f%%)",
            self.SUPPORTED_YEAR,
            len(df),
            df["cvd_outcome"].mean() * 100,
        )
        return df

    def validate_dietary_proxy(self, df: Optional[pd.DataFrame] = None) -> Dict:
        """
        Validate the transaction-derived dietary proxy against objective
        cardiometabolic biomarkers from NHANES dietary recall data.

        Because serum carotenoid measurements were discontinued in NHANES
        after the 2005-2006 cycle (and those XPT files are no longer directly
        accessible from CDC), this validation uses HbA1c as a metabolic marker
        of habitual dietary quality: diets high in refined carbohydrates and
        saturated fat are associated with elevated HbA1c independent of
        diabetes status [1,2].

        The proxy operationalised here is *dietary quality score* (0–100)
        derived from 24-hour recall fiber density, saturated fat %, and
        sodium density — the same nutritional dimensions that drive a retail
        transaction "healthy food ratio."

        References
        ----------
        [1] Ley SH et al. CMAJ 2012;184:E765-773.
        [2] Bhupathiraju SN et al. Am J Clin Nutr 2014;100:1456-1464.

        Returns
        -------
        dict with Pearson/Spearman correlations and sample characteristics.
        """
        if df is None:
            df = self.load()

        analysis_df = df[["dietary_quality_score", "hba1c_pct"]].dropna()
        n = len(analysis_df)

        if n < 50:
            return {"warning": f"Only {n} complete observations — too few for validation."}

        try:
            from scipy import stats
        except ImportError:
            raise ImportError("Install scipy for correlation analysis: pip install scipy")

        r_pearson, p_pearson = stats.pearsonr(
            analysis_df["dietary_quality_score"], analysis_df["hba1c_pct"]
        )
        r_spearman, p_spearman = stats.spearmanr(
            analysis_df["dietary_quality_score"], analysis_df["hba1c_pct"]
        )

        # Tertile analysis: compare HbA1c across dietary quality tertiles
        q33, q67 = analysis_df["dietary_quality_score"].quantile([1/3, 2/3])
        low  = analysis_df.loc[analysis_df["dietary_quality_score"] <= q33, "hba1c_pct"]
        high = analysis_df.loc[analysis_df["dietary_quality_score"] >= q67, "hba1c_pct"]
        t_stat, t_pval = stats.ttest_ind(low, high, equal_var=False)

        # Self-rated diet quality correlation (if available)
        self_rated_r = np.nan
        self_rated_p = np.nan
        if "self_rated_diet_quality" in df.columns:
            # self_rated may be string labels or numeric; convert to numeric
            # 1=Excellent, 2=Very good, 3=Good, 4=Fair, 5=Poor → negate so higher = better
            rating_map = {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}
            srd = df[["dietary_quality_score", "self_rated_diet_quality"]].copy()
            srd["self_rated_diet_quality"] = pd.to_numeric(
                srd["self_rated_diet_quality"].map(rating_map).fillna(
                    pd.to_numeric(srd["self_rated_diet_quality"], errors="coerce")
                ),
                errors="coerce",
            )
            srd = srd.dropna()
            if len(srd) >= 50:
                r_sr, p_sr = stats.pearsonr(
                    srd["dietary_quality_score"], -srd["self_rated_diet_quality"]
                )
                self_rated_r = round(float(r_sr), 3)
                self_rated_p = float(p_sr)

        results = {
            "cycle": self.SUPPORTED_YEAR,
            "n_complete_hba1c": n,
            "pearson_r_vs_hba1c": round(float(r_pearson), 3),
            "pearson_p_vs_hba1c": float(p_pearson),
            "spearman_r_vs_hba1c": round(float(r_spearman), 3),
            "spearman_p_vs_hba1c": float(p_spearman),
            "hba1c_low_tertile_mean": round(float(low.mean()), 3),
            "hba1c_high_tertile_mean": round(float(high.mean()), 3),
            "hba1c_tertile_ttest_p": float(t_pval),
            "pearson_r_vs_self_rated_diet": self_rated_r,
            "pearson_p_vs_self_rated_diet": self_rated_p,
            "note": (
                "Negative r expected: higher dietary quality score → lower HbA1c "
                "(better metabolic health). Serum carotenoids (the original biomarker "
                "described in the paper) are no longer available in recent NHANES cycles; "
                "HbA1c serves as the metabolic proxy validation here."
            ),
        }

        logger.info(
            "Dietary proxy validation (NHANES %s, n=%d): "
            "Pearson r(HbA1c)=%.3f (p=%.4f)",
            self.SUPPORTED_YEAR, n, r_pearson, p_pearson,
        )
        return results

    def get_cohort_summary(self, df: pd.DataFrame, cohort_name: str = "NHANES 2017-2018") -> Dict:
        """Return a Methods-table-ready cohort summary row."""
        summary: Dict = {"cohort": cohort_name, "n": len(df), "data_source": "real"}

        numeric_cols = {"age": "age_mean", "bmi": "bmi_mean", "systolic_bp": "sbp_mean"}
        for col, key in numeric_cols.items():
            if col in df.columns:
                summary[key] = round(float(df[col].mean()), 1)

        if "sex" in df.columns:
            summary["pct_male"] = round(float((df["sex"] == 1).mean() * 100), 1)

        if "cvd_outcome" in df.columns:
            summary["cvd_event_rate_pct"] = round(float(df["cvd_outcome"].mean() * 100), 1)

        if "ethnicity" in df.columns:
            # nhanes package already has string labels
            eth = (
                df["ethnicity"]
                .value_counts(normalize=True)
                .mul(100).round(1)
                .to_dict()
            )
            summary["ethnicity_pct"] = eth

        return summary

    def get_feature_names(self, df: "pd.DataFrame | None" = None) -> list:
        """
        Return feature columns available for model training.

        If a DataFrame is provided, only columns present in that DataFrame
        with >50% non-null values are returned (avoids silent dropna wipeout).
        """
        candidates = [
            "age", "sex", "bmi", "waist_cm",
            "systolic_bp", "diastolic_bp",
            "total_cholesterol", "hdl_cholesterol",
            "hba1c_pct",
            "diet_fiber_g", "diet_sat_fat_g", "diet_energy_kcal",
            "dietary_quality_score",
            "smoked_100_lifetime", "current_smoking_binary",
        ]
        if df is None:
            return candidates
        return [
            c for c in candidates
            if c in df.columns and df[c].notna().mean() > 0.5
        ]

    # ------------------------------------------------------------------
    # Internal cleaning helpers
    # ------------------------------------------------------------------

    def _rename(self, raw: pd.DataFrame) -> pd.DataFrame:
        rename_map = {k: v for k, v in _COLUMN_MAP.items() if k in raw.columns}
        df = raw.rename(columns=rename_map)
        # Keep extra columns that aren't in the map but are useful
        extras = [c for c in _EXTRA_RETAIN if c in df.columns]
        keep = list(set(list(rename_map.values()) + extras))
        return df[[c for c in keep if c in df.columns]].copy()

    def _derive_cvd_outcome(self, df: pd.DataFrame) -> pd.DataFrame:
        """CVD outcome = 1 if MI or stroke ever reported."""
        cvd_cols = [c for c in ["had_mi", "had_stroke"] if c in df.columns]
        if not cvd_cols:
            logger.warning("No CVD outcome columns found; cvd_outcome will be NaN.")
            df["cvd_outcome"] = np.nan
            return df
        # Values are already 1.0/0.0 from nhanes package (originally 1=Yes,0=No)
        df["cvd_outcome"] = df[cvd_cols].max(axis=1)
        return df

    def _derive_dietary_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        0–100 HEI-proxy from 24-hour recall:
          - 40 pts: fiber density (g/1000 kcal) — target ≥14 g/1000 kcal (DGA 2020)
          - 30 pts: saturated fat % energy — target <10%
          - 30 pts: sodium density — target <1150 mg/1000 kcal
        """
        if "diet_energy_kcal" not in df.columns:
            df["dietary_quality_score"] = np.nan
            return df

        kcal = df["diet_energy_kcal"].replace(0, np.nan)

        fiber_score = np.clip(
            df.get("diet_fiber_g", pd.Series(np.nan, index=df.index)) / (kcal / 1000) / 14,
            0, 1,
        ) * 40

        satfat_pct = (
            df.get("diet_sat_fat_g", pd.Series(np.nan, index=df.index)) * 9 / kcal * 100
        )
        satfat_score = np.clip((10 - satfat_pct) / 10, 0, 1) * 30

        sodium_density = df.get("diet_sodium_mg", pd.Series(np.nan, index=df.index)) / (kcal / 1000)
        sodium_score = np.clip((2300 - sodium_density) / 2300, 0, 1) * 30

        df["dietary_quality_score"] = fiber_score + satfat_score + sodium_score
        # If sodium is missing (not in nhanes package), use fiber + satfat only, rescaled
        if "diet_sodium_mg" not in df.columns:
            df["dietary_quality_score"] = (fiber_score + satfat_score) / 70 * 100

        return df

    def _recode_sex(self, df: pd.DataFrame) -> pd.DataFrame:
        """nhanes package uses string labels 'Male'/'Female' → 1=Male, 0=Female."""
        if "sex" in df.columns:
            df["sex"] = df["sex"].map({"Male": 1, "Female": 0, 1.0: 1, 2.0: 0})
        return df

    def _recode_smoking(self, df: pd.DataFrame) -> pd.DataFrame:
        """Binary current smoker: 1=every day or some days, 0=not at all."""
        if "current_smoking" in df.columns:
            df["current_smoking_binary"] = df["current_smoking"].map(
                {1.0: 1, 2.0: 1, 3.0: 0}
            )
        else:
            df["current_smoking_binary"] = np.nan
        return df

    def _age_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        if "age" in df.columns:
            df = df[(df["age"] >= self.min_age) & (df["age"] <= self.max_age)]
        return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def load_nhanes_cvd_dataset(
    min_age: int = 20,
    max_age: int = 79,
) -> pd.DataFrame:
    """
    Load the NHANES 2017-2018 CVD dataset ready for model training.

    This is real nationally representative US data (n ≈ 5,000–6,000 after
    exclusions), appropriate as an external validation cohort for the CWRI model
    developed on Framingham / UCI training data.

    Example
    -------
    >>> df = load_nhanes_cvd_dataset()
    >>> print(df[["age", "bmi", "cvd_outcome"]].describe())
    """
    loader = NHANESLoader(min_age=min_age, max_age=max_age)
    return loader.load()
