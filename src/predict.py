"""
Inference helper for NeuroPredict AI.

Loads the saved preprocessing pipeline and trained models from models/
and returns structured predictions with class probabilities and top
contributing features.
"""

from typing import Dict, Optional
import joblib
import numpy as np
import pandas as pd

from src.data_loader import MODELS_DIR
from src.preprocessing import CLINICAL_MRI_FEATURES, MRI_DEMOGRAPHICS_FEATURES


def load_inference_artifacts(use_mri_only: bool = False) -> Dict[str, object]:
    """Load the saved model and corresponding preprocessing pipeline."""
    if use_mri_only:
        model = joblib.load(MODELS_DIR / "mri_only_model.pkl")
        pipeline = joblib.load(MODELS_DIR / "mri_only_preprocessing_pipeline.pkl")
        features = MRI_DEMOGRAPHICS_FEATURES
    else:
        model = joblib.load(MODELS_DIR / "best_model.pkl")
        pipeline = joblib.load(MODELS_DIR / "preprocessing_pipeline.pkl")
        features = CLINICAL_MRI_FEATURES
    return {"model": model, "pipeline": pipeline, "features": features}


def predict_cognitive_status(
    input_data: Dict[str, float],
    use_mri_only: bool = False,
) -> Dict[str, object]:
    """
    Predict cognitive impairment risk (CDR >= 0.5 vs CDR == 0) for a single visit.

    Note: This is a research screening model trained on OASIS-2 tabular MRI and
    clinical measurements, NOT a medical diagnosis or validated progression forecast.
    """
    artifacts = load_inference_artifacts(use_mri_only=use_mri_only)
    features = artifacts["features"]
    pipeline = artifacts["pipeline"]
    model = artifacts["model"]

    row = {feat: input_data.get(feat, np.nan) for feat in features}
    input_df = pd.DataFrame([row], columns=features)

    X_transformed = pipeline.transform(input_df)
    pred_class = int(model.predict(X_transformed)[0])
    probs = model.predict_proba(X_transformed)[0]

    prob_normal = float(probs[0])
    prob_impaired = float(probs[1])

    label = (
        "Cognitive Impairment Risk (CDR >= 0.5 Pattern)"
        if pred_class == 1
        else "Nondemented Pattern (CDR = 0)"
    )

    return {
        "predicted_class": pred_class,
        "predicted_label": label,
        "probability_normal": prob_normal,
        "probability_impaired": prob_impaired,
        "features_used": features,
        "model_type": type(model).__name__,
    }
