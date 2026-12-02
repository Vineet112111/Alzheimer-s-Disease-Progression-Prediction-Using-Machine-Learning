# PROJECT REPORT
## Predicting Alzheimer's Disease Progression Using Longitudinal MRI Brain Measurements and Clinical Data

---

## 1. Abstract

Alzheimer's disease (AD) is an irreversible neurodegenerative disorder characterized by progressive structural brain atrophy and cognitive decline. This project presents **NeuroPredict AI**, a machine learning and longitudinal analytics prototype developed using the Kaggle **OASIS (Open Access Series of Imaging Studies)** datasets (`oasis_longitudinal.csv` and `oasis_cross-sectional.csv`). The primary OASIS-2 longitudinal cohort comprises **373 MRI visit records** from **150 unique participants** aged 60–98 years, tracked across 2 to 5 visits. Rather than conflating cross-sectional disease classification with future progression forecasting, this work implements two strictly participant-grouped (`StratifiedGroupKFold`) classification experiments—**Clinical + MRI (excluding CDR)** and **MRI + Demographics Only (excluding MMSE and CDR)**—alongside a **longitudinal brain atrophy and baseline-to-conversion analysis**. In Experiment 1, **Logistic Regression** achieved **81.33% test accuracy**, **77.42% F1-score**, and **0.8680 ROC-AUC** (5-fold grouped CV ROC-AUC **0.8931**). Removing MMSE in Experiment 2 reduced performance to **66.67%–68.00% accuracy** and **0.6923–0.7575 ROC-AUC**, quantifying the contribution of structural brain morphometry (`nWBV`, `eTIV`, `ASF`). Longitudinal trajectory analysis revealed nearly double the annualized normalized whole brain volume (`nWBV`) loss in `Demented` (**-0.0064/year**) and `Converted` (**-0.0056/year**) groups compared to `Nondemented` controls (**-0.0036/year**). All pipelines, visualizations, and interactive predictions are deployed in a 6-page **Streamlit** research dashboard.

---

## 2. Introduction

Early identification of Alzheimer's disease and cognitive impairment is vital for patient management and clinical trial recruitment. Structural Magnetic Resonance Imaging (MRI) provides quantitative biomarkers of cerebral atrophy—such as Normalized Whole Brain Volume (`nWBV`) and Estimated Total Intracranial Volume (`eTIV`)—that complement cognitive screening instruments like the Mini-Mental State Examination (`MMSE`) and Clinical Dementia Rating (`CDR`). While large multi-modal consortia such as ADNI and OASIS-3 provide raw 3D MRI/PET imaging across 1,000+ participants, their access approval timelines motivated building a validated prototype on the publicly available Kaggle OASIS tabular MRI datasets.

---

## 3. Problem Statement

Given longitudinal structural MRI-derived measurements and demographic/clinical variables collected across multiple participant visits, can machine learning models:
1. Accurately classify visit-level cognitive impairment (`CDR >= 0.5` vs `CDR = 0`) without participant-level or target-defining data leakage?
2. Quantify how much predictive signal remains when cognitive screening scores (`MMSE`, `CDR`) are removed?
3. Track longitudinal changes in brain volume and cognitive scores across visits to distinguish stable aging from clinical conversion?

---

## 4. Objectives

1. Extract, audit, and analyze the user-provided Kaggle OASIS dataset without fabricating records or assuming unavailable PET/raw MRI scans.
2. Conduct exploratory data analysis (EDA) across demographics, cognitive scores, and MRI brain volume metrics.
3. Build a leak-free preprocessing pipeline using participant-grouped splitting (`Subject ID`), training-only median imputation, and standard scaling.
4. Engineer strictly causal longitudinal features (`nWBV_Change_From_Baseline`, `nWBV_Annual_Change_Rate`, `MMSE_Change_From_Baseline`) without future leakage.
5. Train and benchmark five ML classifiers: Logistic Regression, Decision Tree, Random Forest, Support Vector Machine, and XGBoost.
6. Deploy an interactive medical research dashboard (**NeuroPredict AI**) using Streamlit and Plotly.

---

## 5. Literature Background

Clinical research establishes that Alzheimer's pathology causes progressive cortical thinning and ventricular enlargement measurable via `nWBV` long before severe dementia onset (Marcus et al., OASIS-1 & OASIS-2 studies). The Clinical Dementia Rating (`CDR`: 0 = nondemented, 0.5 = very mild dementia, 1 = mild, 2 = moderate) serves as the clinical staging benchmark, while `MMSE` (0–30) provides brief cognitive assessment. Machine learning studies on OASIS tabular data frequently suffer from two methodological pitfalls: (a) splitting visits randomly instead of by `Subject ID`, allowing the same participant in train and test sets, and (b) leaving `CDR` or retrospective `Group` labels inside input features. This project explicitly resolves both issues.

---

## 6. Dataset Description

The provided archive (`archive.zip`) contains two CSV files extracted to `data/raw/`:

1. **Primary Dataset — `oasis_longitudinal.csv` (OASIS-2):**
   - **Records & Participants:** 373 MRI visit rows across 150 unique participants (`OAS2_0001` to `OAS2_0186`), each scanned on 2–5 visits (`Visit 1`: 150, `Visit 2`: 144, `Visit 3`: 58, `Visit 4`: 15, `Visit 5`: 6).
   - **Groups:** `Nondemented` (190 visits / 72 subjects), `Demented` (146 visits / 64 subjects), `Converted` (37 visits / 14 subjects who transitioned clinically across visits).
   - **Features (15 columns):** `Subject ID`, `MRI ID`, `Group`, `Visit`, `MR Delay` (days since Visit 1), `M/F` (213 F / 160 M visits; 88 F / 62 M subjects), `Hand` (100% `'R'`), `Age` (60–98, mean 77.01), `EDUC` (6–23 yrs, mean 14.60), `SES` (1–5, 19 missing), `MMSE` (4–30, mean 27.34, 2 missing), `CDR` (0, 0.5, 1, 2), `eTIV` (1106–2004, mean 1488.1), `nWBV` (0.644–0.837, mean 0.7296), `ASF` (0.876–1.587, mean 1.195).
   - **Format Note:** Contains derived tabular MRI morphometry rather than raw 3D MRI volumes or PET scans.
2. **Supplementary Dataset — `oasis_cross-sectional.csv` (OASIS-1):**
   - **Records:** 436 single-visit subjects (`OAS1_0001_MR1` to `OAS1_0457_MR1`).
   - **Coverage:** 235 older adults have `CDR`, `MMSE`, and categorical `Educ` (1–5), while 201 younger subjects lack cognitive scores. Because OASIS-1 encodes `Educ` on a 1–5 scale whereas OASIS-2 records `EDUC` in years, OASIS-1 is kept separate for supplementary cross-sectional EDA.

---

## 7. Methodology

```text
Raw OASIS CSVs (data/raw/)
  └─> Cleaning & Audit (src/preprocessing.py)
        ├─> Binary Target: Impaired (CDR >= 0.5 -> 1; CDR == 0 -> 0)
        ├─> Drop constant 'Hand' & leaky 'CDR'/'Group' from predictors
        └─> StratifiedGroupKFold by Subject ID (Train: 298 rows/121 subj | Test: 75 rows/29 subj)
              └─> Causal Longitudinal Features (src/feature_engineering.py)
                    └─> Pipeline: SimpleImputer(median) -> StandardScaler (fitted on Train ONLY)
                          ├─> Experiment 1: Clinical + MRI (10 features, no CDR)
                          ├─> Experiment 2: MRI + Demographics Only (9 features, no MMSE/CDR)
                          └─> Experiment 3: Baseline-to-Conversion Longitudinal CV (n=85 normal baseline)
```

---

## 8. Exploratory Data Analysis

Key empirical observations saved in `results/`:
- **Target Balance:** 206 Nondemented (`CDR = 0`) visits vs 167 Impaired (`CDR >= 0.5`) visits.
- **Cognitive & Brain Volume Differences:** Impaired visits exhibit substantially lower mean `MMSE` (**24.99** vs **29.22**) and lower mean `nWBV` (**0.716** vs **0.740**) compared to Nondemented visits, as well as slightly lower mean education (**13.90** vs **15.16** years).
- **Correlations:** `eTIV` and `ASF` exhibit near-inverse correlation (typical of atlas scaling normalization); `MMSE` and `CDR` are strongly negatively correlated; `nWBV` declines consistently with `Age` and impairment severity.

Visualizations generated: `diagnosis_distribution.png`, `feature_distributions.png`, `correlation_heatmap.png`, `longitudinal_analysis.png`, `cross_sectional_overview.png`.

---

## 9. Data Preprocessing

- **Duplicate Check:** 0 exact duplicate rows and 0 duplicate `MRI ID` entries.
- **Constant Feature Removal:** `Hand` equals `'R'` for all 373 rows and is excluded from modeling.
- **Categorical Encoding:** `M/F` mapped to `Sex_Encoded` (`M=1, F=0`).
- **Missing Value Treatment:** `SES` (19 missing) and `MMSE` (2 missing) are imputed using `SimpleImputer(strategy="median")` fitted strictly on the training fold.
- **Scaling:** `StandardScaler()` fitted strictly on training data and saved to `models/scaler.pkl` and `models/preprocessing_pipeline.pkl`.

---

## 10. Feature Engineering

For longitudinal tracking (`src/feature_engineering.py`), causal visit-level features were engineered per `Subject ID` using only Visit 1 baseline and prior visits:
- `Years_Since_Baseline`, `Age_From_Baseline`
- `nWBV_Change_From_Baseline`, `nWBV_Annual_Change_Rate`
- `MMSE_Change_From_Baseline`, `CDR_Change_From_Baseline`
- Lag-1 visit deltas: `Delta_MMSE_Prev`, `Delta_nWBV_Prev`, `Days_Since_Prev_Visit`
- `Brain_Volume_Index` (`nWBV * eTIV`)

To strictly prevent target leakage in single-visit classification, Experiment 1 uses `[Visit, MR Delay, Sex_Encoded, Age, EDUC, SES, MMSE, eTIV, nWBV, ASF]`, and Experiment 2 drops `MMSE`.

---

## 11. Model Development

Five supervised learning algorithms were trained with `class_weight="balanced"` (for scikit-learn models) on the participant-grouped training split and validated with 5-fold `StratifiedGroupKFold`:
1. **Logistic Regression** (`max_iter=1000`)
2. **Decision Tree Classifier** (`max_depth=5`, `min_samples_leaf=4`)
3. **Random Forest Classifier** (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`)
4. **Support Vector Machine** (`CalibratedClassifierCV` wrapping RBF `SVC`)
5. **XGBoost Classifier** (`n_estimators=150`, `max_depth=4`, `learning_rate=0.05`)

---

## 12. Experimental Results

### Experiment 1: Clinical + MRI Features (Excluding CDR)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | CV Acc (Mean ± Std) | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8133** | **0.8571** | **0.7059** | **0.7742** | **0.8680** | **0.8073 ± 0.0556** | **0.8931** |
| Random Forest | 0.7733 | 0.8400 | 0.6176 | 0.7119 | 0.8085 | 0.7858 ± 0.0460 | 0.8557 |
| XGBoost | 0.7600 | 0.7857 | 0.6471 | 0.7097 | 0.8063 | 0.7645 ± 0.0524 | 0.8594 |
| Decision Tree | 0.7200 | 0.6970 | 0.6765 | 0.6866 | 0.7382 | 0.7190 ± 0.0862 | 0.7744 |
| Support Vector Machine | 0.7067 | 0.7727 | 0.5000 | 0.6071 | 0.7604 | 0.7673 ± 0.0667 | 0.8439 |

### Experiment 2: MRI + Demographics Only (Excluding MMSE & CDR)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | CV Acc (Mean ± Std) | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.6667 | 0.6286 | **0.6471** | **0.6377** | 0.6923 | 0.6706 ± 0.0624 | 0.7010 |
| Logistic Regression | **0.6800** | **0.6562** | 0.6176 | 0.6364 | **0.7575** | **0.7162 ± 0.0715** | **0.7639** |
| XGBoost | 0.6400 | 0.6296 | 0.5000 | 0.5574 | 0.6865 | 0.6705 ± 0.0451 | 0.7065 |
| Decision Tree | 0.5867 | 0.5517 | 0.4706 | 0.5079 | 0.5782 | 0.5897 ± 0.0152 | 0.5969 |
| Support Vector Machine | 0.5867 | 0.5652 | 0.3824 | 0.4561 | 0.6944 | 0.6574 ± 0.0864 | 0.7146 |

---

## 13. Performance Evaluation

- **Confusion Matrix (Best Clinical + MRI Model — Logistic Regression on 75 Test Visits):** `TN = 37`, `FP = 4`, `FN = 10`, `TP = 24`. High precision (85.71%) ensures low false positives, while recall (70.59%) captures most impaired visits without relying on `CDR`.
- **Feature Importance:** In Experiment 1, `MMSE` dominates (**0.4451** relative magnitude), followed by `Sex_Encoded` (**0.1189**), `nWBV` (**0.1120**), `Age` (**0.0928**), and `EDUC` (**0.0674**). In Experiment 2 (without MMSE), structural MRI biomarkers take the top three positions: `nWBV` (**0.2308**), `eTIV` (**0.1612**), and `ASF` (**0.1388**).
- **Clinical vs MRI-Only Comparison:** Dropping `MMSE` reduces F1 from **0.7742** to **0.6377**, demonstrating that while structural MRI summary metrics carry real discriminative signal (AUC ~0.69–0.76), whole-brain volume (`nWBV`) alone is less sensitive than combining morphometry with cognitive testing.

---

## 14. Longitudinal Analysis

Tracking 150 participants across visits reveals distinct biological trajectories (among subjects with > 0.1 year follow-up):
- **Nondemented (`n=72`):** Mean follow-up 3.32 years, minimal MMSE change (**-0.03**), stable CDR (**0.00**), and slower `nWBV` loss (**-0.0036/year**).
- **Converted (`n=14`):** Mean follow-up 3.86 years, clear cognitive decline (**-1.64 MMSE**, **+0.43 CDR**), and accelerated `nWBV` loss (**-0.0056/year**).
- **Demented (`n=64`):** Mean follow-up 2.28 years, **-1.51 MMSE** change, **+0.13 CDR** progression, and fastest `nWBV` atrophy (**-0.0064/year**).

In the exploratory **Baseline-to-Conversion Experiment** (predicting future `CDR >= 0.5` from Visit 1 baseline features among 85 baseline-normal subjects, 15 of whom recorded `CDR >= 0.5` at follow-up), 5-fold Stratified CV ROC-AUC reached at most **0.6667** (SVM; 0.4000–0.4857 for other models), highlighting that static Visit 1 tabular summary features alone are not yet sufficient for reliable clinical progression prediction.

---

## 15. Limitations

1. **Sample Size:** 150 unique participants and only 14 `Converted` subjects limit statistical power for longitudinal conversion forecasting.
2. **Tabular MRI Summaries Only:** OASIS-2 CSV provides global brain ratios (`nWBV`, `eTIV`, `ASF`) rather than regional hippocampal volumes, raw 3D MRI scans, or PET amyloid/tau imaging.
3. **Label Granularity:** `CDR = 0.5` captures very mild dementia without fine-grained Mild Cognitive Impairment (MCI) subtyping or biological biomarker confirmation.
4. **Single-Cohort Validation:** Models were validated via participant-grouped splits within OASIS-2; external multi-center validation is needed before clinical deployment.

---

## 16. Future Scope

- Integration of original **ADNI** clinical, genetic (APOE4), and longitudinal cohorts.
- Integration of **OASIS-3** longitudinal multi-modal neuroimaging data.
- Actual **3D MRI image preprocessing** (skull stripping, registration, bias-field correction) and **CNN-based MRI feature extraction**.
- **PET imaging integration** (FDG-PET, amyloid-PET) and **multimodal deep learning** fusion.
- Dedicated **MCI-to-AD progression prediction** using survival analysis and recurrent/transformer longitudinal architectures.
- **Explainable AI (SHAP)** at both cohort and individual patient levels, validated on larger independent cohorts.

---

## 17. Conclusion

This project delivers a complete, methodologically rigorous machine learning pipeline and interactive Streamlit dashboard (**NeuroPredict AI**) for Alzheimer's cognitive status classification and longitudinal brain atrophy analysis. By enforcing participant-level splitting, separating Clinical+MRI from MRI-only feature sets, and distinguishing cross-visit classification from baseline-to-follow-up conversion forecasting, the system avoids common ML leakage pitfalls while providing an intuitive demonstration platform for medical AI research.

---

## 18. References

1. Marcus, D. S., Wang, T. H., Parker, J., Csernansky, J. G., Morris, J. C., & Buckner, R. L. (2007). Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle aged, nondemented, and demented older adults. *Journal of Cognitive Neuroscience*, 19(9), 1498–1507.
2. Marcus, D. S., Fotenos, A. F., Csernansky, J. G., Morris, J. C., & Buckner, R. L. (2010). Open Access Series of Imaging Studies: Longitudinal MRI data in nondemented and demented older adults. *Journal of Cognitive Neuroscience*, 22(12), 2677–2684.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
