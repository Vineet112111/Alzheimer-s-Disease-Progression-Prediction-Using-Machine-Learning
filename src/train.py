"""
Model training and validation pipeline for Alzheimer's cognitive status
and longitudinal progression prediction.

Trains 5 classifiers (Logistic Regression, Decision Tree, Random Forest,
SVM, and XGBoost) using participant-level StratifiedGroupKFold splits to
prevent participant data leakage across two feature experiments:
  1. Clinical + MRI Features (excluding CDR to prevent target leakage)
  2. Structural MRI + Demographics Only (excluding both MMSE and CDR)
Plus an exploratory longitudinal baseline-to-conversion experiment.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from src.data_loader import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR
from src.feature_engineering import run_feature_engineering
from src.preprocessing import (
    CLINICAL_MRI_FEATURES,
    GROUP_COL,
    MRI_DEMOGRAPHICS_FEATURES,
    TARGET_COL,
    build_preprocessing_pipeline,
    run_preprocessing,
)


def get_candidate_models(random_state: int = 42) -> Dict[str, object]:
    """Return dictionary of candidate classifiers with balanced settings."""
    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_state),
            ensemble=False,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
        )
    return models


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute standard classification metrics from actual predictions."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
    }


def evaluate_experiment(
    df: pd.DataFrame,
    feature_names: List[str],
    experiment_name: str,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Train and evaluate all models on participant-level holdout split and 5-fold
    StratifiedGroupKFold cross-validation.
    """
    train_df = df[df["Split"] == "train"].copy().reset_index(drop=True)
    test_df = df[df["Split"] == "test"].copy().reset_index(drop=True)

    X_train_raw = train_df[feature_names]
    y_train = train_df[TARGET_COL].values
    X_test_raw = test_df[feature_names]
    y_test = test_df[TARGET_COL].values

    # Fit preprocessing strictly on training split
    prep_pipeline = build_preprocessing_pipeline(feature_names)
    X_train = prep_pipeline.fit_transform(X_train_raw)
    X_test = prep_pipeline.transform(X_test_raw)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidate_models = get_candidate_models(random_state=random_state)

    results_rows: List[Dict[str, object]] = []
    trained_models: Dict[str, object] = {}
    roc_curves: Dict[str, Dict[str, List[float]]] = {}
    conf_matrices: Dict[str, List[List[int]]] = {}

    for model_name, clf in candidate_models.items():
        # 5-fold participant-grouped CV on full dataset
        cv_accs, cv_f1s, cv_aucs = [], [], []
        for tr_idx, val_idx in cv.split(df[feature_names], df[TARGET_COL], groups=df[GROUP_COL]):
            fold_prep = build_preprocessing_pipeline(feature_names)
            X_tr_f = fold_prep.fit_transform(df.iloc[tr_idx][feature_names])
            X_val_f = fold_prep.transform(df.iloc[val_idx][feature_names])
            y_tr_f = df.iloc[tr_idx][TARGET_COL].values
            y_val_f = df.iloc[val_idx][TARGET_COL].values

            fold_clf = get_candidate_models(random_state=random_state)[model_name]
            fold_clf.fit(X_tr_f, y_tr_f)
            val_pred = fold_clf.predict(X_val_f)
            val_prob = fold_clf.predict_proba(X_val_f)[:, 1]
            cv_accs.append(accuracy_score(y_val_f, val_pred))
            cv_f1s.append(f1_score(y_val_f, val_pred, zero_division=0))
            cv_aucs.append(roc_auc_score(y_val_f, val_prob))

        # Fit on train split and evaluate on held-out test split
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        results_rows.append(
            {
                "Experiment": experiment_name,
                "Model": model_name,
                "Accuracy": round(metrics["Accuracy"], 4),
                "Precision": round(metrics["Precision"], 4),
                "Recall": round(metrics["Recall"], 4),
                "F1-Score": round(metrics["F1-Score"], 4),
                "ROC-AUC": round(metrics["ROC-AUC"], 4),
                "CV_Accuracy_Mean": round(float(np.mean(cv_accs)), 4),
                "CV_Accuracy_Std": round(float(np.std(cv_accs)), 4),
                "CV_F1_Mean": round(float(np.mean(cv_f1s)), 4),
                "CV_ROC_AUC_Mean": round(float(np.mean(cv_aucs)), 4),
            }
        )
        trained_models[model_name] = clf
        roc_curves[model_name] = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "auc": round(metrics["ROC-AUC"], 4),
        }
        conf_matrices[model_name] = cm.tolist()

    comparison_df = pd.DataFrame(results_rows).sort_values(
        by=["F1-Score", "ROC-AUC", "CV_F1_Mean"], ascending=False
    ).reset_index(drop=True)

    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_model = trained_models[best_model_name]

    # Extract feature importances from tree-based or linear best model (plus Random Forest reference)
    importance_df = extract_feature_importance(
        best_model, trained_models.get("Random Forest"), feature_names
    )

    return {
        "experiment_name": experiment_name,
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "prep_pipeline": prep_pipeline,
        "trained_models": trained_models,
        "roc_curves": roc_curves,
        "conf_matrices": conf_matrices,
        "importance_df": importance_df,
        "test_size": int(len(test_df)),
        "test_participants": int(test_df[GROUP_COL].nunique()),
    }


def extract_feature_importance(
    best_model: object,
    rf_model: object,
    feature_names: List[str],
) -> pd.DataFrame:
    """Extract normalized feature importance from the best model (or RF/coefficients)."""
    if hasattr(best_model, "feature_importances_"):
        importances = np.asarray(best_model.feature_importances_, dtype=float)
        source = type(best_model).__name__
    elif hasattr(best_model, "coef_"):
        importances = np.abs(np.asarray(best_model.coef_[0], dtype=float))
        source = f"{type(best_model).__name__} (|coef|)"
    elif rf_model is not None and hasattr(rf_model, "feature_importances_"):
        importances = np.asarray(rf_model.feature_importances_, dtype=float)
        source = "RandomForestClassifier (surrogate)"
    else:
        importances = np.ones(len(feature_names), dtype=float) / len(feature_names)
        source = "Uniform"

    total = importances.sum()
    if total > 0:
        importances = importances / total

    imp_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": np.round(importances, 4),
            "Source": source,
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    return imp_df


def run_longitudinal_conversion_experiment(
    final_df: pd.DataFrame, random_state: int = 42
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Exploratory experiment predicting future progression (Baseline CDR=0 -> Follow-up CDR>=0.5)
    using ONLY Baseline Visit 1 features among participants with >= 2 visits.
    """
    ordered = final_df.sort_values(["Subject ID", "Visit", "MR Delay"]).copy()
    visit_counts = ordered.groupby("Subject ID")["Visit"].count()
    multi_visit_ids = set(visit_counts[visit_counts >= 2].index)

    baseline_df = (
        ordered[ordered["Subject ID"].isin(multi_visit_ids)]
        .groupby("Subject ID", as_index=False)
        .first()
    )
    # Keep participants who were cognitively normal (CDR == 0) at baseline
    normal_baseline = baseline_df[baseline_df["CDR"] == 0].copy().reset_index(drop=True)

    # Target: did the subject convert to CDR >= 0.5 in any subsequent visit?
    max_cdr_per_subj = ordered.groupby("Subject ID")["CDR"].max()
    normal_baseline["Future_Conversion"] = (
        normal_baseline["Subject ID"].map(max_cdr_per_subj) >= 0.5
    ).astype(int)

    baseline_features = ["Sex_Encoded", "Age", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF"]
    X = normal_baseline[baseline_features]
    y = normal_baseline["Future_Conversion"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rows: List[Dict[str, object]] = []
    for name in ["Logistic Regression", "Random Forest", "Support Vector Machine", "XGBoost"]:
        if name == "XGBoost" and not XGBOOST_AVAILABLE:
            continue
        accs, precs, recs, f1s, aucs = [], [], [], [], []
        for tr_idx, val_idx in skf.split(X, y):
            pipe = build_preprocessing_pipeline(baseline_features)
            X_tr = pipe.fit_transform(X.iloc[tr_idx])
            X_val = pipe.transform(X.iloc[val_idx])
            clf = get_candidate_models(random_state=random_state)[name]
            clf.fit(X_tr, y[tr_idx])
            pred = clf.predict(X_val)
            prob = clf.predict_proba(X_val)[:, 1]
            accs.append(accuracy_score(y[val_idx], pred))
            precs.append(precision_score(y[val_idx], pred, zero_division=0))
            recs.append(recall_score(y[val_idx], pred, zero_division=0))
            f1s.append(f1_score(y[val_idx], pred, zero_division=0))
            aucs.append(roc_auc_score(y[val_idx], prob))
        rows.append(
            {
                "Model": name,
                "CV_Accuracy": round(float(np.mean(accs)), 4),
                "CV_Precision": round(float(np.mean(precs)), 4),
                "CV_Recall": round(float(np.mean(recs)), 4),
                "CV_F1": round(float(np.mean(f1s)), 4),
                "CV_ROC_AUC": round(float(np.mean(aucs)), 4),
            }
        )

    conv_df = pd.DataFrame(rows).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
    meta = {
        "eligible_baseline_normal_subjects": int(len(normal_baseline)),
        "converters_count": int(y.sum()),
        "stable_nondemented_count": int(len(y) - y.sum()),
        "features_used": baseline_features,
    }
    return conv_df, meta


def train_all() -> Dict[str, object]:
    """Run full preprocessing, feature engineering, training, and artifact saving."""
    prep_out = run_preprocessing(save_outputs=True)
    fe_out = run_feature_engineering(save_outputs=True)
    final_df = fe_out["final_df"]

    exp1 = evaluate_experiment(
        final_df, CLINICAL_MRI_FEATURES, experiment_name="Clinical + MRI (No CDR)"
    )
    exp2 = evaluate_experiment(
        final_df, MRI_DEMOGRAPHICS_FEATURES, experiment_name="MRI + Demographics Only (No MMSE/CDR)"
    )
    conv_df, conv_meta = run_longitudinal_conversion_experiment(final_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save primary best model, MRI-only best model, and pipelines
    joblib.dump(exp1["best_model"], MODELS_DIR / "best_model.pkl")
    joblib.dump(exp1["prep_pipeline"], MODELS_DIR / "preprocessing_pipeline.pkl")
    joblib.dump(exp2["best_model"], MODELS_DIR / "mri_only_model.pkl")
    joblib.dump(exp2["prep_pipeline"], MODELS_DIR / "mri_only_preprocessing_pipeline.pkl")

    # Save evaluation CSVs & JSON artifacts
    exp1["comparison_df"].to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    exp2["comparison_df"].to_csv(RESULTS_DIR / "mri_only_comparison.csv", index=False)
    conv_df.to_csv(RESULTS_DIR / "conversion_experiment.csv", index=False)
    exp1["importance_df"].to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    exp2["importance_df"].to_csv(RESULTS_DIR / "mri_only_feature_importance.csv", index=False)

    summary = {
        "primary_experiment": exp1["experiment_name"],
        "best_model_name": exp1["best_model_name"],
        "best_model_metrics": exp1["comparison_df"].iloc[0].to_dict(),
        "mri_only_best_model_name": exp2["best_model_name"],
        "mri_only_best_metrics": exp2["comparison_df"].iloc[0].to_dict(),
        "clinical_features": CLINICAL_MRI_FEATURES,
        "mri_only_features": MRI_DEMOGRAPHICS_FEATURES,
        "train_test_audit": prep_out["audit"],
        "conversion_experiment_meta": conv_meta,
        "roc_curves": exp1["roc_curves"],
        "mri_only_roc_curves": exp2["roc_curves"],
        "confusion_matrices": exp1["conf_matrices"],
        "mri_only_confusion_matrices": exp2["conf_matrices"],
    }
    with open(RESULTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Best Clinical+MRI Model: {exp1['best_model_name']}")
    print(exp1["comparison_df"].to_string(index=False))
    print(f"\nBest MRI-Only Model: {exp2['best_model_name']}")
    print(exp2["comparison_df"].to_string(index=False))
    print(f"\nLongitudinal Conversion Experiment ({conv_meta['converters_count']}/{conv_meta['eligible_baseline_normal_subjects']} converted):")
    print(conv_df.to_string(index=False))

    return summary


if __name__ == "__main__":
    train_all()
