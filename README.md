# NeuroPredict AI — Predicting Alzheimer's Disease Progression Using Longitudinal MRI Brain Measurements and Clinical Data

**NeuroPredict AI** is an end-to-end Machine Learning and interactive Streamlit research dashboard built on the Kaggle **OASIS (Open Access Series of Imaging Studies)** MRI datasets (`oasis_longitudinal.csv` and `oasis_cross-sectional.csv`). It distinguishes between **cross-visit cognitive status classification** (`CDR >= 0.5` vs `CDR = 0`) and **longitudinal disease progression / brain atrophy tracking** across participant visits.

> **Important Dataset Distinction:** The provided Kaggle OASIS archive contains **derived structural MRI morphometric measurements** (`eTIV`, `nWBV`, `ASF`) and **clinical/demographic assessments** (`MMSE`, `CDR`, `Age`, `EDUC`, `SES`), **not** raw 3D MRI NIfTI scans or PET imaging data.

---

## Project Objectives

1. Analyze OASIS-2 longitudinal MRI brain volume measurements and clinical cognitive scores.
2. Identify structural brain atrophy and cognitive decline patterns associated with dementia.
3. Classify visit-level cognitive impairment (`CDR >= 0.5` vs `CDR = 0`) using participant-grouped validation with zero data leakage.
4. Compare **Clinical + MRI models** (with MMSE, excluding CDR) against **MRI + Demographics Only models** (excluding both MMSE and CDR).
5. Explore longitudinal trajectories across visits (`MMSE`, `CDR`, annualized `nWBV` atrophy rate) and evaluate baseline-to-follow-up conversion predictability.
6. Deliver an interactive, presentation-ready Streamlit web dashboard (`NeuroPredict AI`).

---

## Actual Dataset Summary (Extracted from User ZIP)

| Dataset File | Cohort | Records | Unique Participants | Key Details |
| :--- | :--- | :---: | :---: | :--- |
| `data/raw/oasis_longitudinal.csv` | OASIS-2 Longitudinal (Primary) | **373** | **150** | 2–5 visits per subject; Age 60–98 (mean 77.01); `Nondemented` (190 visits / 72 subjects), `Demented` (146 visits / 64 subjects), `Converted` (37 visits / 14 subjects). Missing: `SES` (19), `MMSE` (2). Constant column: `Hand` (`'R'` for all 373 rows). |
| `data/raw/oasis_cross-sectional.csv` | OASIS-1 Cross-Sectional (Supplementary) | **436** | **436** | Single-visit MRI records; 235 older adults with `CDR`/`MMSE`/`Educ` labels and 201 younger adults without cognitive scores. |

**Target Distribution (`oasis_longitudinal.csv`):**
- **Nondemented (`CDR = 0`):** 206 visits
- **Impaired (`CDR >= 0.5`):** 167 visits (`CDR 0.5`: 123, `CDR 1.0`: 41, `CDR 2.0`: 3)

---

## Project Folder Structure

```text
alzheimers-prediction/
│
├── data/
│   ├── raw/
│   │   ├── oasis_longitudinal.csv
│   │   └── oasis_cross-sectional.csv
│   └── processed/
│       ├── cleaned_dataset.csv
│       ├── final_dataset.csv
│       └── subject_progression.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── best_model.pkl
│   ├── mri_only_model.pkl
│   ├── preprocessing_pipeline.pkl
│   ├── mri_only_preprocessing_pipeline.pkl
│   └── scaler.pkl
│
├── app/
│   └── streamlit_app.py
│
├── results/
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── cross_sectional_overview.png
│   ├── diagnosis_distribution.png
│   ├── feature_distributions.png
│   ├── feature_importance.png
│   ├── longitudinal_analysis.png
│   ├── model_comparison.png
│   ├── model_comparison.csv
│   ├── mri_only_comparison.csv
│   ├── conversion_experiment.csv
│   ├── feature_importance.csv
│   ├── mri_only_feature_importance.csv
│   └── evaluation_summary.json
│
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
└── run.bat
```

---

## Methodology & Leakage Prevention

1. **Participant-Level Splitting (`StratifiedGroupKFold`):** All visits of a given `Subject ID` are placed strictly in either the training set (298 visits, 121 subjects) or the test set (75 visits, 29 subjects) — **0 overlapping participants**.
2. **Leak-Free Pipelines:** `SimpleImputer(strategy="median")` and `StandardScaler()` are fitted exclusively on training folds inside scikit-learn `Pipeline` objects.
3. **Target Leakage Control:** `CDR` (which defines impairment) and retrospective `Group` are never used as predictors. Two experiments quantify the impact of `MMSE`:
   - **Experiment 1 (Clinical + MRI):** `Visit`, `MR Delay`, `Sex_Encoded`, `Age`, `EDUC`, `SES`, `MMSE`, `eTIV`, `nWBV`, `ASF`
   - **Experiment 2 (MRI + Demographics Only):** Same features **without `MMSE`**
4. **Causal Longitudinal Features:** Baseline-to-visit differences (`nWBV_Change_From_Baseline`, `nWBV_Annual_Change_Rate`, `MMSE_Change_From_Baseline`) are computed strictly from baseline/prior visits without reading future visits.

---

## Experimental Results

### Experiment 1: Clinical + MRI Features (No CDR) — Holdout Test Split (75 Visits, 29 Subjects)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold Group CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | **0.8133** | **0.8571** | **0.7059** | **0.7742** | **0.8680** | **0.7726** |
| Random Forest | 0.7733 | 0.8400 | 0.6176 | 0.7119 | 0.8085 | 0.7467 |
| XGBoost | 0.7600 | 0.7857 | 0.6471 | 0.7097 | 0.8063 | 0.7220 |
| Decision Tree | 0.7200 | 0.6970 | 0.6765 | 0.6866 | 0.7382 | 0.6976 |
| Support Vector Machine | 0.7067 | 0.7727 | 0.5000 | 0.6071 | 0.7604 | 0.7183 |

### Experiment 2: MRI + Demographics Only (No MMSE / No CDR)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold Group CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Best F1)** | **0.6667** | **0.6286** | **0.6471** | **0.6377** | **0.6923** | 0.6396 |
| Logistic Regression | 0.6800 | 0.6562 | 0.6176 | 0.6364 | **0.7575** | **0.6898** |
| XGBoost | 0.6400 | 0.6296 | 0.5000 | 0.5574 | 0.6865 | 0.6146 |
| Decision Tree | 0.5867 | 0.5517 | 0.4706 | 0.5079 | 0.5782 | 0.5512 |
| Support Vector Machine | 0.5867 | 0.5652 | 0.3824 | 0.4561 | 0.6944 | 0.5895 |

### Longitudinal Brain Atrophy & Conversion Findings

- **Annualized `nWBV` Change Rate (Subjects with > 0.1 yr follow-up):**
  - `Nondemented`: **-0.0036 / year** (mean follow-up 3.32 yrs, mean ΔMMSE -0.03)
  - `Converted`: **-0.0056 / year** (mean follow-up 3.86 yrs, mean ΔMMSE -1.64, mean ΔCDR +0.43)
  - `Demented`: **-0.0064 / year** (mean follow-up 2.28 yrs, mean ΔMMSE -1.51, mean ΔCDR +0.13)
- **Baseline-to-Conversion Experiment:** Among **85** baseline-normal (`CDR = 0`) multi-visit participants, **15** recorded `CDR >= 0.5` on follow-up (13 `Converted` + 2 `Nondemented` transient 0.5). Single-visit baseline CV ROC-AUC ranged from **0.4000** (Logistic Regression) to **0.6667** (SVM), confirming that baseline tabular features alone are insufficient for reliable future conversion forecasting on a small cohort.

---

## Installation & Execution

### Option 1: One-Click Run (Windows)
Double-click `run.bat` or run in Command Prompt / PowerShell:
```bat
run.bat
```

### Option 2: Manual Setup & Commands
```powershell
# 1. Create and activate virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run preprocessing, feature engineering, training & evaluation plots
python -m src.evaluate

# 4. Launch the NeuroPredict AI Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Limitations & Future Scope

- **Limitations:** Small cohort size (150 participants; 14 `Converted`), tabular derived MRI summaries only (no raw 3D neuroimaging or PET biomarkers), and absence of MCI-specific clinical subtyping (`CDR = 0.5` combines very mild impairment cases).
- **Future Scope:** Integration of **ADNI** and **OASIS-3** longitudinal cohorts, raw 3D MRI preprocessing and CNN feature extraction, PET amyloid/tau integration, MCI-to-AD progression modeling, SHAP explainability, and external cohort validation.
