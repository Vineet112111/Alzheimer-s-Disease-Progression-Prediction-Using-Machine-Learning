"""
Data preprocessing pipeline for the OASIS-2 longitudinal Alzheimer's dataset.

Implements:
- Duplicate and constant-column checks
- Categorical encoding (M/F -> Sex_Encoded)
- Target preparation (Impaired: CDR > 0 vs CDR == 0, plus CDR_Severity)
- Participant-level train/test splitting (zero Subject ID overlap)
- Leak-free scikit-learn imputation and scaling fitted strictly on training data
"""

from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    load_longitudinal_data,
)


# Features excluding target-defining CDR, retrospective Group, and zero-variance Hand
CLINICAL_MRI_FEATURES: List[str] = [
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
]

# Features excluding all cognitive test scores (MMSE and CDR)
MRI_DEMOGRAPHICS_FEATURES: List[str] = [
    "Visit",
    "MR Delay",
    "Sex_Encoded",
    "Age",
    "EDUC",
    "SES",
    "eTIV",
    "nWBV",
    "ASF",
]

TARGET_COL = "Impaired"
GROUP_COL = "Subject ID"


def clean_longitudinal_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Clean raw OASIS-2 longitudinal records without introducing data leakage.

    Returns the cleaned DataFrame and an audit dictionary of findings.
    """
    cleaned = df.copy()
    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    n_before = len(cleaned)
    n_exact_dups = int(cleaned.duplicated().sum())
    if n_exact_dups > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    n_mri_dups = int(cleaned.duplicated(subset=["MRI ID"]).sum())

    # Sort chronologically per participant
    cleaned = cleaned.sort_values(["Subject ID", "Visit", "MR Delay"]).reset_index(drop=True)

    # Encode sex (M -> 1, F -> 0)
    cleaned["Sex_Encoded"] = cleaned["M/F"].map({"M": 1, "F": 0}).astype(int)

    # Document constant columns (Hand is 100% 'R' in OASIS-2)
    constant_cols = [c for c in cleaned.columns if cleaned[c].nunique(dropna=False) <= 1]

    # Visit-level binary target: Cognitive Impairment (CDR >= 0.5) vs Nondemented (CDR == 0)
    cleaned[TARGET_COL] = (cleaned["CDR"] > 0).astype(int)
    cleaned["Diagnosis_Label"] = np.where(
        cleaned[TARGET_COL] == 1, "Impaired (CDR >= 0.5)", "Nondemented (CDR = 0)"
    )

    severity_map = {0.0: "Nondemented", 0.5: "Very Mild", 1.0: "Mild", 2.0: "Moderate"}
    cleaned["CDR_Severity"] = cleaned["CDR"].map(severity_map).fillna("Unknown")

    audit = {
        "rows_raw": n_before,
        "rows_after_dedup": len(cleaned),
        "exact_duplicates_removed": n_exact_dups,
        "mri_id_duplicates": n_mri_dups,
        "constant_columns": constant_cols,
        "missing_before_imputation": {
            col: int(cnt) for col, cnt in cleaned.isna().sum().items() if cnt > 0
        },
        "target_distribution": {
            str(k): int(v) for k, v in cleaned[TARGET_COL].value_counts().items()
        },
    }
    return cleaned, audit


def split_by_participant(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    group_col: str = GROUP_COL,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train (80%) and test (20%) grouped by Subject ID.

    Uses StratifiedGroupKFold so every participant's visits appear in only one
    split while preserving class distribution.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df[target_col], groups=df[group_col]))

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)

    overlap = set(train_df[group_col]).intersection(set(test_df[group_col]))
    assert len(overlap) == 0, f"Participant leakage detected: {overlap}"

    return train_df, test_df


def build_preprocessing_pipeline(feature_names: List[str]) -> Pipeline:
    """
    Build a leak-free scikit-learn preprocessing pipeline:
    median imputation followed by standard scaling.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, feature_names)],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor)])


def run_preprocessing(save_outputs: bool = True) -> Dict[str, object]:
    """Execute data cleaning, participant-level splitting, and pipeline fitting."""
    raw_df = load_longitudinal_data()
    cleaned_df, audit = clean_longitudinal_dataframe(raw_df)

    train_df, test_df = split_by_participant(cleaned_df)
    cleaned_df["Split"] = np.where(
        cleaned_df["Subject ID"].isin(set(train_df["Subject ID"])), "train", "test"
    )

    # Fit preprocessing pipelines strictly on training data
    clinical_pipeline = build_preprocessing_pipeline(CLINICAL_MRI_FEATURES)
    clinical_pipeline.fit(train_df[CLINICAL_MRI_FEATURES])

    mri_only_pipeline = build_preprocessing_pipeline(MRI_DEMOGRAPHICS_FEATURES)
    mri_only_pipeline.fit(train_df[MRI_DEMOGRAPHICS_FEATURES])

    # Extract fitted StandardScaler for direct artifact requirement
    fitted_scaler = clinical_pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]

    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        cleaned_path = PROCESSED_DATA_DIR / "cleaned_dataset.csv"
        cleaned_df.to_csv(cleaned_path, index=False)

        joblib.dump(clinical_pipeline, MODELS_DIR / "preprocessing_pipeline.pkl")
        joblib.dump(mri_only_pipeline, MODELS_DIR / "mri_only_preprocessing_pipeline.pkl")
        joblib.dump(fitted_scaler, MODELS_DIR / "scaler.pkl")

    audit["train_rows"] = int(len(train_df))
    audit["test_rows"] = int(len(test_df))
    audit["train_participants"] = int(train_df["Subject ID"].nunique())
    audit["test_participants"] = int(test_df["Subject ID"].nunique())
    return {
        "cleaned_df": cleaned_df,
        "train_df": train_df,
        "test_df": test_df,
        "clinical_pipeline": clinical_pipeline,
        "mri_only_pipeline": mri_only_pipeline,
        "audit": audit,
    }


if __name__ == "__main__":
    results = run_preprocessing(save_outputs=True)
    print("Preprocessing completed successfully.")
    for k, v in results["audit"].items():
        print(f"  {k}: {v}")
