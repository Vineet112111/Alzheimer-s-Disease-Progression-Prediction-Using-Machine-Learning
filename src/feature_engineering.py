"""
Feature engineering and longitudinal trajectory derivation for OASIS-2.

Computes strictly causal (non-future-leaking) longitudinal features per
participant, baseline-to-follow-up transition summaries, and saves the
final processed dataset to data/processed/final_dataset.csv.
"""

from typing import Dict, List
import numpy as np
import pandas as pd

from src.data_loader import PROCESSED_DATA_DIR
from src.preprocessing import run_preprocessing


CAUSAL_LONGITUDINAL_FEATURES: List[str] = [
    "Visit",
    "MR Delay",
    "Sex_Encoded",
    "Age",
    "EDUC",
    "SES",
    "MMSE",
    "eTIV",
    "nWBV",
    "ASF",
    "Baseline_nWBV",
    "nWBV_Change_From_Baseline",
    "nWBV_Annual_Change_Rate",
    "Baseline_MMSE",
    "MMSE_Change_From_Baseline",
    "Age_From_Baseline",
]


def add_causal_longitudinal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer longitudinal features for each visit using ONLY current and past visits.

    Never reads future visits so there is zero temporal target leakage.
    """
    out = df.sort_values(["Subject ID", "Visit", "MR Delay"]).copy().reset_index(drop=True)

    # Baseline (first visit) values per participant
    baseline = (
        out.groupby("Subject ID", as_index=False)
        .first()[["Subject ID", "Age", "MMSE", "CDR", "nWBV", "eTIV"]]
        .rename(
            columns={
                "Age": "Baseline_Age",
                "MMSE": "Baseline_MMSE",
                "CDR": "Baseline_CDR",
                "nWBV": "Baseline_nWBV",
                "eTIV": "Baseline_eTIV",
            }
        )
    )
    out = out.merge(baseline, on="Subject ID", how="left")

    # Years elapsed since baseline MRI scan
    out["Years_Since_Baseline"] = out["MR Delay"] / 365.25
    out["Age_From_Baseline"] = out["Age"] - out["Baseline_Age"]

    # Causal change from baseline up to current visit (0 at Visit 1)
    out["nWBV_Change_From_Baseline"] = out["nWBV"] - out["Baseline_nWBV"]
    out["MMSE_Change_From_Baseline"] = out["MMSE"] - out["Baseline_MMSE"]
    out["CDR_Change_From_Baseline"] = out["CDR"] - out["Baseline_CDR"]

    # Annualized brain atrophy rate (change per year where Years_Since_Baseline > 0)
    out["nWBV_Annual_Change_Rate"] = np.where(
        out["Years_Since_Baseline"] > 0.1,
        out["nWBV_Change_From_Baseline"] / out["Years_Since_Baseline"],
        0.0,
    )

    # Prior visit deltas (strictly causal lag-1 differences)
    out["Prev_Visit_MMSE"] = out.groupby("Subject ID")["MMSE"].shift(1)
    out["Prev_Visit_nWBV"] = out.groupby("Subject ID")["nWBV"].shift(1)
    out["Prev_Visit_CDR"] = out.groupby("Subject ID")["CDR"].shift(1)
    out["Prev_MR_Delay"] = out.groupby("Subject ID")["MR Delay"].shift(1)

    out["Delta_MMSE_Prev"] = (out["MMSE"] - out["Prev_Visit_MMSE"]).fillna(0.0)
    out["Delta_nWBV_Prev"] = (out["nWBV"] - out["Prev_Visit_nWBV"]).fillna(0.0)
    out["Days_Since_Prev_Visit"] = (out["MR Delay"] - out["Prev_MR_Delay"]).fillna(0.0)

    # Derived structural MRI ratio: brain parenchyma fraction relative to intracranial scaling
    out["Brain_Volume_Index"] = out["nWBV"] * out["eTIV"]

    return out


def build_subject_progression_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate participant-level longitudinal progression trajectories across all visits.

    Identifies baseline status, final status, follow-up duration, total nWBV/MMSE/CDR
    changes, and whether the participant transitioned from CDR=0 to CDR>=0.5.
    """
    ordered = df.sort_values(["Subject ID", "Visit", "MR Delay"]).copy()

    records: List[Dict[str, object]] = []
    for sid, grp in ordered.groupby("Subject ID"):
        first = grp.iloc[0]
        last = grp.iloc[-1]
        follow_up_days = float(last["MR Delay"] - first["MR Delay"])
        follow_up_years = follow_up_days / 365.25 if follow_up_days > 0 else 0.0

        nwbv_change = float(last["nWBV"] - first["nWBV"])
        nwbv_rate = nwbv_change / follow_up_years if follow_up_years > 0.1 else 0.0

        mmse_change = (
            float(last["MMSE"] - first["MMSE"])
            if pd.notna(last["MMSE"]) and pd.notna(first["MMSE"])
            else np.nan
        )
        cdr_change = float(last["CDR"] - first["CDR"])

        converted_to_impaired = int((first["CDR"] == 0) and (grp["CDR"].max() >= 0.5))

        records.append(
            {
                "Subject ID": sid,
                "Group": first["Group"],
                "M/F": first["M/F"],
                "EDUC": first["EDUC"],
                "SES": first["SES"],
                "Total_Visits": int(len(grp)),
                "Follow_Up_Days": int(follow_up_days),
                "Follow_Up_Years": round(follow_up_years, 2),
                "Baseline_Age": int(first["Age"]),
                "Final_Age": int(last["Age"]),
                "Baseline_MMSE": first["MMSE"],
                "Final_MMSE": last["MMSE"],
                "MMSE_Total_Change": mmse_change,
                "Baseline_CDR": float(first["CDR"]),
                "Final_CDR": float(last["CDR"]),
                "CDR_Total_Change": cdr_change,
                "Baseline_nWBV": float(first["nWBV"]),
                "Final_nWBV": float(last["nWBV"]),
                "nWBV_Total_Change": round(nwbv_change, 4),
                "nWBV_Annual_Rate": round(nwbv_rate, 5),
                "Baseline_eTIV": float(first["eTIV"]),
                "Baseline_ASF": float(first["ASF"]),
                "Converted_From_Normal": converted_to_impaired,
            }
        )

    return pd.DataFrame(records)


def run_feature_engineering(save_outputs: bool = True) -> Dict[str, pd.DataFrame]:
    """Run preprocessing and generate final engineered & subject progression datasets."""
    cleaned_path = PROCESSED_DATA_DIR / "cleaned_dataset.csv"
    if cleaned_path.exists():
        cleaned_df = pd.read_csv(cleaned_path)
    else:
        prep = run_preprocessing(save_outputs=save_outputs)
        cleaned_df = prep["cleaned_df"]

    final_df = add_causal_longitudinal_features(cleaned_df)
    progression_df = build_subject_progression_table(final_df)

    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(PROCESSED_DATA_DIR / "final_dataset.csv", index=False)
        progression_df.to_csv(PROCESSED_DATA_DIR / "subject_progression.csv", index=False)

    return {
        "final_df": final_df,
        "progression_df": progression_df,
    }


if __name__ == "__main__":
    res = run_feature_engineering(save_outputs=True)
    final_df = res["final_df"]
    prog_df = res["progression_df"]
    print(f"Final dataset shape: {final_df.shape}")
    print(f"Subject progression table shape: {prog_df.shape}")
    print("Group breakdown across subjects:")
    print(prog_df["Group"].value_counts())
    print("Subjects converting from Baseline CDR=0 to CDR>=0.5:", int(prog_df["Converted_From_Normal"].sum()))
