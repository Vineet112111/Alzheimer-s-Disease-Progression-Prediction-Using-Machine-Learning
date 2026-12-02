"""
Visualization and evaluation report generator for OASIS-2 Alzheimer's Analysis.

Generates all required static high-resolution charts inside results/ using
the actual dataset, engineered longitudinal trajectories, and trained model
evaluation outputs.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import PROCESSED_DATA_DIR, RESULTS_DIR, load_cross_sectional_data
from src.train import train_all


sns.set_theme(style="whitegrid", context="notebook")
PALETTE_DIAG = {"Nondemented (CDR = 0)": "#1f77b4", "Impaired (CDR >= 0.5)": "#d62728"}
PALETTE_GROUP = {"Nondemented": "#2b8cbe", "Demented": "#e34a33", "Converted": "#fdae6b"}


def generate_eda_plots(final_df: pd.DataFrame, prog_df: pd.DataFrame) -> None:
    """Generate exploratory and longitudinal figures saved to results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Diagnosis distribution (Group & CDR Severity)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    grp_counts = final_df["Group"].value_counts()
    sns.barplot(x=grp_counts.index, y=grp_counts.values, hue=grp_counts.index,
                palette=PALETTE_GROUP, legend=False, ax=axes[0])
    axes[0].set_title("Visit Distribution by OASIS-2 Group", fontweight="bold")
    axes[0].set_xlabel("Participant Group")
    axes[0].set_ylabel("Number of MRI Visits")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=10, fontweight="bold")

    cdr_counts = final_df["CDR"].value_counts().sort_index()
    sns.barplot(x=[str(c) for c in cdr_counts.index], y=cdr_counts.values,
                hue=[str(c) for c in cdr_counts.index], palette="Blues_d", legend=False, ax=axes[1])
    axes[1].set_title("Clinical Dementia Rating (CDR) Distribution", fontweight="bold")
    axes[1].set_xlabel("CDR Score (0 = Normal, >=0.5 = Impaired)")
    axes[1].set_ylabel("Number of MRI Visits")
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "diagnosis_distribution.png", dpi=200)
    plt.close()

    # 2. Age, MMSE, and Brain Volume (nWBV, eTIV) Distributions
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.histplot(data=final_df, x="Age", hue="Diagnosis_Label", kde=True, palette=PALETTE_DIAG, ax=axes[0, 0])
    axes[0, 0].set_title("Age Distribution by Cognitive Status", fontweight="bold")

    sns.histplot(data=final_df.dropna(subset=["MMSE"]), x="MMSE", hue="Diagnosis_Label",
                 bins=15, kde=True, palette=PALETTE_DIAG, ax=axes[0, 1])
    axes[0, 1].set_title("MMSE Score Distribution by Cognitive Status", fontweight="bold")

    sns.boxplot(data=final_df, x="Diagnosis_Label", y="nWBV", hue="Diagnosis_Label",
                palette=PALETTE_DIAG, legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Normalized Whole Brain Volume (nWBV) by Status", fontweight="bold")
    axes[1, 0].set_xlabel("")

    sns.boxplot(data=final_df, x="Diagnosis_Label", y="eTIV", hue="Diagnosis_Label",
                palette=PALETTE_DIAG, legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Estimated Total Intracranial Volume (eTIV) by Status", fontweight="bold")
    axes[1, 1].set_xlabel("")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_distributions.png", dpi=200)
    plt.close()

    # 3. Correlation Heatmap
    num_cols = ["Visit", "MR Delay", "Sex_Encoded", "Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF", "Impaired"]
    corr = final_df[num_cols].corr()
    plt.figure(figsize=(11, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5)
    plt.title("Feature Correlation Matrix (OASIS-2 Longitudinal Dataset)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()

    # 4. Longitudinal Analysis (MMSE, nWBV, CDR over Visits and Atrophy Rates)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.lineplot(data=final_df, x="Visit", y="MMSE", hue="Group", style="Group",
                 markers=True, dashes=False, palette=PALETTE_GROUP, errorbar="se", ax=axes[0, 0])
    axes[0, 0].set_title("Mean MMSE Trajectory Across Visits by Group", fontweight="bold")
    axes[0, 0].set_xticks(sorted(final_df["Visit"].unique()))

    sns.lineplot(data=final_df, x="Visit", y="nWBV", hue="Group", style="Group",
                 markers=True, dashes=False, palette=PALETTE_GROUP, errorbar="se", ax=axes[0, 1])
    axes[0, 1].set_title("Normalized Whole Brain Volume (nWBV) Trajectory", fontweight="bold")
    axes[0, 1].set_xticks(sorted(final_df["Visit"].unique()))

    sns.lineplot(data=final_df, x="Visit", y="CDR", hue="Group", style="Group",
                 markers=True, dashes=False, palette=PALETTE_GROUP, errorbar="se", ax=axes[1, 0])
    axes[1, 0].set_title("Clinical Dementia Rating (CDR) Progression Across Visits", fontweight="bold")
    axes[1, 0].set_xticks(sorted(final_df["Visit"].unique()))

    sns.boxplot(data=prog_df[prog_df["Follow_Up_Years"] > 0.1], x="Group", y="nWBV_Annual_Rate",
                hue="Group", palette=PALETTE_GROUP, legend=False, ax=axes[1, 1])
    axes[1, 1].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[1, 1].set_title("Annualized Brain Volume (nWBV) Change Rate by Group", fontweight="bold")
    axes[1, 1].set_ylabel("Annual nWBV Change (/year)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "longitudinal_analysis.png", dpi=200)
    plt.close()

    # 5. Cross-sectional supplementary overview (OASIS-1)
    try:
        cross_df = load_cross_sectional_data()
        cross_labeled = cross_df.dropna(subset=["CDR"]).copy()
        cross_labeled["Status"] = np.where(cross_labeled["CDR"] > 0, "Impaired (CDR>=0.5)", "Normal (CDR=0)")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.scatterplot(data=cross_labeled, x="Age", y="nWBV", hue="Status", alpha=0.75, ax=axes[0])
        axes[0].set_title("OASIS-1 Cross-Sectional: Age vs nWBV (n=235 labeled)", fontweight="bold")
        sns.boxplot(data=cross_labeled, x="Status", y="MMSE", hue="Status", legend=False, ax=axes[1])
        axes[1].set_title("OASIS-1 Cross-Sectional: MMSE by CDR Status", fontweight="bold")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "cross_sectional_overview.png", dpi=200)
        plt.close()
    except Exception:
        pass


def generate_model_plots(summary: dict) -> None:
    """Generate model comparison, confusion matrix, ROC, and feature importance charts."""
    comp_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    mri_df = pd.read_csv(RESULTS_DIR / "mri_only_comparison.csv")
    imp_df = pd.read_csv(RESULTS_DIR / "feature_importance.csv")

    # 1. Model Comparison (Clinical+MRI vs MRI-Only)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    melted1 = comp_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                           var_name="Metric", value_name="Score")
    sns.barplot(data=melted1, x="Model", y="Score", hue="Metric", palette="viridis", ax=axes[0])
    axes[0].set_title("Experiment 1: Clinical + MRI Features (No CDR)", fontweight="bold")
    axes[0].set_ylim(0, 1.08)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(loc="lower right", fontsize=8)

    melted2 = mri_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                          var_name="Metric", value_name="Score")
    sns.barplot(data=melted2, x="Model", y="Score", hue="Metric", palette="magma", ax=axes[1])
    axes[1].set_title("Experiment 2: MRI + Demographics Only (No MMSE/CDR)", fontweight="bold")
    axes[1].set_ylim(0, 1.08)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=200)
    plt.close()

    # 2. Best Model Confusion Matrix + ROC Curves
    best_name = summary["best_model_name"]
    cm = np.array(summary["confusion_matrices"][best_name])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Nondemented (0)", "Impaired (1)"],
        yticklabels=["Nondemented (0)", "Impaired (1)"],
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix — {best_name}\n(Participant-Grouped Test Set)", fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    for m_name, roc in summary["roc_curves"].items():
        axes[1].plot(roc["fpr"], roc["tpr"], lw=2, label=f"{m_name} (AUC = {roc['auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("ROC Curves — Clinical + MRI Models (Test Split)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    # 3. Feature Importance
    plt.figure(figsize=(10, 5.5))
    sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", palette="crest", legend=False)
    plt.title(f"Feature Importance ({imp_df['Source'].iloc[0]})", fontweight="bold")
    plt.xlabel("Relative Importance Score")
    plt.ylabel("Clinical / MRI Feature")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_importance.png", dpi=200)
    plt.close()


def run_full_evaluation() -> None:
    """Train models if needed and generate all evaluation plots."""
    summary_path = RESULTS_DIR / "evaluation_summary.json"
    if not summary_path.exists():
        summary = train_all()
    else:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    final_df = pd.read_csv(PROCESSED_DATA_DIR / "final_dataset.csv")
    prog_df = pd.read_csv(PROCESSED_DATA_DIR / "subject_progression.csv")

    generate_eda_plots(final_df, prog_df)
    generate_model_plots(summary)
    print("All evaluation visualizations saved to results/.")


if __name__ == "__main__":
    summary = train_all()
    final_df = pd.read_csv(PROCESSED_DATA_DIR / "final_dataset.csv")
    prog_df = pd.read_csv(PROCESSED_DATA_DIR / "subject_progression.csv")
    generate_eda_plots(final_df, prog_df)
    generate_model_plots(summary)
    print("Training and evaluation visualizations completed successfully.")
