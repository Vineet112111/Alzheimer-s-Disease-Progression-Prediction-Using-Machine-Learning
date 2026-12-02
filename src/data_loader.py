"""
Data loading utilities for the OASIS Alzheimer's Disease datasets.

Loads the extracted Kaggle OASIS CSV files from data/raw/ without modifying
the original raw files, and provides dataset metadata summaries.
"""

from pathlib import Path
from typing import Dict, Tuple
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

LONGITUDINAL_FILENAME = "oasis_longitudinal.csv"
CROSS_SECTIONAL_FILENAME = "oasis_cross-sectional.csv"


def load_longitudinal_data(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the OASIS-2 longitudinal MRI and clinical dataset."""
    file_path = Path(data_dir) / LONGITUDINAL_FILENAME
    if not file_path.exists():
        raise FileNotFoundError(
            f"Longitudinal dataset not found at {file_path}. "
            "Please ensure the Kaggle OASIS ZIP is extracted into data/raw/."
        )
    df = pd.read_csv(file_path)
    return df


def load_cross_sectional_data(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the OASIS-1 cross-sectional MRI and clinical dataset."""
    file_path = Path(data_dir) / CROSS_SECTIONAL_FILENAME
    if not file_path.exists():
        raise FileNotFoundError(
            f"Cross-sectional dataset not found at {file_path}. "
            "Please ensure the Kaggle OASIS ZIP is extracted into data/raw/."
        )
    df = pd.read_csv(file_path)
    return df


def get_dataset_summary(df: pd.DataFrame, is_longitudinal: bool = True) -> Dict[str, object]:
    """Compute core summary statistics directly from a loaded DataFrame."""
    summary: Dict[str, object] = {
        "total_records": int(len(df)),
        "total_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_values": {
            col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
    }

    if is_longitudinal and "Subject ID" in df.columns:
        summary["unique_participants"] = int(df["Subject ID"].nunique())
        summary["visit_counts"] = {
            int(k): int(v) for k, v in df["Visit"].value_counts().sort_index().items()
        }
        summary["group_counts"] = {
            str(k): int(v) for k, v in df["Group"].value_counts().items()
        }
        summary["subject_group_counts"] = {
            str(k): int(v)
            for k, v in df.groupby("Subject ID")["Group"].first().value_counts().items()
        }
    elif "ID" in df.columns:
        summary["unique_participants"] = int(df["ID"].nunique())
        if "CDR" in df.columns:
            summary["cdr_counts"] = {
                str(k): int(v) for k, v in df["CDR"].value_counts(dropna=False).items()
            }

    return summary


def load_all_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both longitudinal and cross-sectional OASIS datasets."""
    return load_longitudinal_data(), load_cross_sectional_data()


if __name__ == "__main__":
    long_df, cross_df = load_all_datasets()
    print("Longitudinal Summary:", get_dataset_summary(long_df, is_longitudinal=True))
    print("Cross-Sectional Summary:", get_dataset_summary(cross_df, is_longitudinal=False))
