# NeuroPredict AI — Complete Beginner-to-Advanced Project Master Guide

> **How to read this guide:** This single file teaches you **everything** about your project—from basic Machine Learning concepts you already know, all the way to full-stack architecture, every single file in your workspace, how Streamlit works under the hood, how to run/debug it on Windows, and how to ace your professor demo and placement interviews.  
> Every file path, metric, and code snippet in this guide comes **directly from your actual project**. Nothing is assumed or fabricated.

---

## Table of Contents
- [PHASE 1: Understand the Project](#phase-1-understand-the-project)
- [PHASE 2: Understand the Complete Architecture](#phase-2-understand-the-complete-architecture)
- [PHASE 3: Explain Every Folder and File](#phase-3-explain-every-folder-and-file)
- [PHASE 4: Machine Learning Explanation](#phase-4-machine-learning-explanation)
- [PHASE 5: Frontend Explanation (Streamlit UI)](#phase-5-frontend-explanation-streamlit-ui)
- [PHASE 6: Backend, Server & API Explanation](#phase-6-backend-server--api-explanation)
- [PHASE 7: Complete Execution Flow (Click-to-Prediction)](#phase-7-complete-execution-flow-click-to-prediction)
- [PHASE 8: How to Run & Debug the Project on Windows](#phase-8-how-to-run--debug-the-project-on-windows)
- [PHASE 9: How We Built This Project (Chronological Journey)](#phase-9-how-we-built-this-project-chronological-journey)
- [PHASE 10: Placement & Professor Interview Preparation (30+ Q&A)](#phase-10-placement--professor-interview-preparation-30-qa)

---

## PHASE 1: Understand the Project

### 1. What exactly is this project?
**NeuroPredict AI** is an end-to-end Machine Learning web application that:
1. Analyzes **brain MRI measurements** (brain volume numbers extracted from MRI scans) and **clinical/cognitive test scores** from the **OASIS-2** and **OASIS-1** datasets.
2. Classifies whether a patient visit shows **Cognitive Impairment (`CDR >= 0.5`)** or **Nondemented (`CDR = 0`)** patterns.
3. Tracks **longitudinal progression**—how a patient's brain volume (`nWBV`) and memory score (`MMSE`) change across multiple hospital visits over years.
4. Presents everything in an interactive **6-page web dashboard** (`Streamlit`) so a doctor, researcher, or professor can explore data, inspect patient timelines, compare ML models, and run live predictions.

### 2. What real-world problem does it solve?
Alzheimer's disease slowly damages brain tissue years before obvious symptoms appear. Hospitals and drug trials face two huge challenges:
- **Early screening:** Identifying patients with mild cognitive impairment (`CDR = 0.5`) early, before severe dementia (`CDR = 1` or `2`).
- **Tracking progression:** Measuring whether a patient's brain is shrinking faster than normal aging across follow-up visits.

### 3. Why is this project useful?
- Instead of manually looking at spreadsheets of 150 patients and 373 visits, clinicians/researchers get **instant visual dashboards** and **automated risk screening**.
- Scientifically, our project also proves **why data leakage ruins medical ML** and shows the honest difference between *detecting current impairment* vs *predicting future disease conversion*.

### 4. What is the main objective?
1. Clean and audit the OASIS-2 longitudinal dataset (`373` visits, `150` subjects) and OASIS-1 cross-sectional dataset (`436` subjects).
2. Prevent **participant-level data leakage** (same patient never in both train and test) and **target leakage** (never using `CDR` to predict `CDR >= 0.5`).
3. Train and compare **5 ML models** (Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost).
4. Compare **Clinical + MRI** (with `MMSE`) vs **MRI + Demographics Only** (without `MMSE`).
5. Analyze longitudinal brain atrophy rates (`nWBV` loss per year) across `Nondemented`, `Demented`, and `Converted` groups.
6. Build a polished, interactive web UI (**NeuroPredict AI**).

### 5. What input does the user provide?
On the **Alzheimer's Prediction** page, the user enters 10 (or 9 in MRI-only mode) clinical & MRI values for a visit:
- **Demographics:** `Age`, `Sex (M/F)`, `EDUC` (years of education), `SES` (Socioeconomic Status 1–5)
- **Visit metadata:** `Visit` number (`1..5+`), `MR Delay` (days since Visit 1)
- **Cognitive test (optional mode):** `MMSE` (Mini-Mental State Examination, `0–30`)
- **MRI brain measurements:** `eTIV` (skull/intracranial volume), `nWBV` (normalized whole brain volume), `ASF` (atlas scaling factor)

### 6. What output does the project generate?
- **Predicted Class:** `Nondemented Pattern (CDR = 0)` OR `Cognitive Impairment Risk (CDR >= 0.5 Pattern)`
- **Prediction Probabilities:** Exact percentage confidence for both classes (e.g., `95.1% Normal` vs `4.9% Impaired`)
- **Feature Importance Chart:** Which inputs mattered most in the model
- **Medical Disclaimer:** Explicitly clarifying this is a research tool, not a confirmed diagnosis
- Plus across the other 5 pages: interactive cohort charts, missing-value audits, individual patient visit timelines, and model ROC/confusion matrix comparisons.

### 7. Simple Real-World Example (Analogy)
Socho aap ek **health checkup camp** mein ho:
- Aapke paas ek patient ki **MRI report ke numbers** (`nWBV`, `eTIV`) aur **memory quiz score** (`MMSE`) aate hain.
- Purane ML projects mein aap Jupyter Notebook mein `.fit()` aur `.predict()` chalakar chhod dete the—ek doctor ya professor Jupyter Notebook nahi chalayega!
- **End-to-end ML project** ka matlab hai: aapne ek **kitchen** (`src/train.py`) mein recipe (ML model) banayi, usse ek **dabbe** (`models/best_model.pkl`) mein pack kiya, aur ek **restaurant counter + menu** (`app/streamlit_app.py`) banaya jahan koi bhi user form bharke turant result dekh sakta hai.

### 8. Major Technologies Used & Why
| Technology | Role | Why we chose it |
| :--- | :--- | :--- |
| **Python 3.14** | Core programming language | Standard language for ML and data science |
| **Pandas & NumPy** | Data manipulation & math | Fast CSV loading, filtering, grouping by `Subject ID` |
| **Scikit-learn** | Preprocessing, splitting, 4 ML models, metrics | Industry-standard `Pipeline`, `StratifiedGroupKFold`, `LogisticRegression`, `RandomForest`, `SVC`, `DecisionTree` |
| **XGBoost** | Gradient boosting classifier | Strong benchmark model for tabular data |
| **Joblib** | Saving/loading `.pkl` models | Fast binary serialization for scikit-learn objects |
| **Matplotlib & Seaborn** | Static publication charts (`results/*.png`) | Clean high-DPI plots for reports and README |
| **Plotly** | Interactive charts in web UI | Hover tooltips, zoom, clean medical visuals |
| **Streamlit** | Web UI + Server (`app/streamlit_app.py`) | Turns pure Python into a 6-page web app without writing separate HTML/JS/React |

> **Phase 1 Recap & Self-Check:**  
> - *Recap:* We built an end-to-end ML dashboard on OASIS-2 tabular MRI + clinical data that classifies cognitive impairment (`CDR >= 0.5`) and tracks longitudinal brain atrophy.  
> - *Check yourself:*  
>   1. Does our dataset contain raw 3D MRI images or derived numerical measurements?  
>   2. Why is `CDR` excluded from the input features when predicting `Impaired`?

---

## PHASE 2: Understand the Complete Architecture

Before looking at code, let's clarify 4 terms you might have heard in full-stack development:

1. **Frontend:** The visual part you see and click in your web browser (buttons, sliders, forms, charts).
2. **Backend:** The invisible brain running on a server computer that receives inputs, runs Python logic/ML models, and sends results back.
3. **API (Application Programming Interface):** A structured messenger/contract (usually over HTTP with JSON) that lets a separate frontend talk to a separate backend.
4. **How OUR Project Works (Important Truth!):**  
   In traditional web apps, people build **two separate servers**: e.g., a **React** frontend + a **FastAPI/Flask** REST API backend.  
   In **this project**, we used **Streamlit** (`app/streamlit_app.py`), which combines **Frontend + Backend into ONE Python framework**:
   - Your **Browser** displays the Streamlit UI (HTML/CSS/React widgets auto-generated by Streamlit).
   - The **Streamlit Server** (`streamlit run app/streamlit_app.py` running in Python) acts as the **Backend**.
   - Instead of making a manual HTTP REST API call (`POST /predict`), the Streamlit backend imports and calls our Python function `predict_cognitive_status()` from `src/predict.py` **directly in memory**!
   - Meanwhile, Streamlit internally uses **HTTP + WebSockets** between your browser tab (`http://localhost:8501`) and the Streamlit Python server.

### Complete Architecture Diagram

```text
+-------------------------------------------------------------------+
|                   OFFLINE TRAINING PIPELINE                        |
|  (Run once via `python -m src.evaluate` or `run.bat`)             |
|                                                                   |
|  data/raw/oasis_longitudinal.csv                                  |
|       │                                                           |
|       ▼                                                           |
|  src/data_loader.py ──► src/preprocessing.py                      |
|                              │ (StratifiedGroupKFold by Subject)  |
|                              ▼                                    |
|                         src/feature_engineering.py                |
|                              │ (Saves data/processed/*.csv)       |
|                              ▼                                    |
|                         src/train.py ──► src/evaluate.py          |
|                              │                 │                  |
|                              ▼                 ▼                  |
|                     models/*.pkl          results/*.png,csv,json  |
+-------------------------------------------------------------------+

+-------------------------------------------------------------------+
|                   LIVE USER PREDICTION FLOW                        |
|                                                                   |
|  [User in Browser: http://localhost:8501]                         |
|       │  1. Enters Age, MMSE, nWBV, eTIV... & clicks Predict      |
|       ▼  (WebSocket message handled automatically by Streamlit)   |
|  [Streamlit Python Server: app/streamlit_app.py]                  |
|       │  2. Calls predict_cognitive_status(input_payload)         |
|       ▼                                                           |
|  [Inference Engine: src/predict.py]                               |
|       │  3. Loads models/preprocessing_pipeline.pkl               |
|       │     & models/best_model.pkl via joblib                    |
|       │  4. Imputes missing values + scales + runs .predict_proba |
|       ▼                                                           |
|  [Streamlit Server -> Browser]                                    |
|       │  5. Renders Prediction Banner + Plotly Probability Bar    |
+-------------------------------------------------------------------+
```

> **Phase 2 Recap & Self-Check:**  
> - *Recap:* Training happens offline (`src/train.py` -> `models/*.pkl`). Serving happens live when Streamlit (`app/streamlit_app.py`) calls `src/predict.py`, which loads the saved `.pkl` pipeline and model.  
> - *Check yourself:*  
>   1. Do we have a separate React frontend or Flask/FastAPI REST server in this repository? (Answer: No—Streamlit handles both UI rendering and Python backend execution.)  
>   2. Where are the trained models stored on disk?

---

## PHASE 3: Explain Every Folder and File

Here is **every folder and file that actually exists** in `c:\Users\vinee\OneDrive\Desktop\alzheimers-prediction\`, explained in the exact order a beginner should learn them.

*(Note: Files like `.gitignore`, `package.json`, or `.env` are **not** in this repository—`package.json` is for Node.js/JavaScript projects, whereas this is a pure Python project using `requirements.txt`.)*

### 1. Root Configuration & Runner Files

#### `requirements.txt`
- **What is it?** A plain text list of all Python libraries and exact versions needed by the project (`pandas==3.1.2`, `scikit-learn==1.9.1`, `streamlit==1.68.0`, `xgboost==3.4.1`, `plotly==7.2.0`, etc.).
- **Why did we create it?** So anyone (you, your professor, or a cloud server) can recreate the exact same Python environment with `pip install -r requirements.txt`.
- **Who uses it?** `run.bat` and you during setup.
- **If deleted:** `run.bat` fails when setting up a fresh `.venv`, though an already-installed `.venv` keeps working.

#### `run.bat`
- **What is it?** A Windows Batch script for one-click startup.
- **What code does it contain?**
  1. Checks if `.venv\Scripts\python.exe` exists; if not, creates `.venv` and installs `requirements.txt`.
  2. Checks if `models\best_model.pkl` exists; if not, runs `src.preprocessing`, `src.feature_engineering`, `src.train`, `src.evaluate`.
  3. Runs `".venv\Scripts\streamlit.exe" run app/streamlit_app.py`.
- **If deleted:** You can still run the exact same commands manually in PowerShell.

---

### 2. `data/` Folder (Raw & Processed Data)

- **`data/raw/oasis_longitudinal.csv`** & **`data/raw/oasis_cross-sectional.csv`**
  - The untouched CSVs extracted from your `archive.zip`. Never edited directly!
  - Used by `src/data_loader.py` and the notebooks.
  - **If deleted:** The entire pipeline stops working (`FileNotFoundError`).
- **`data/processed/cleaned_dataset.csv`**
  - Created by `src/preprocessing.py`. Adds `Sex_Encoded`, `Impaired`, `Diagnosis_Label`, `CDR_Severity`, and `Split` (`train` or `test` by `Subject ID`).
- **`data/processed/final_dataset.csv`**
  - Created by `src/feature_engineering.py`. Adds causal longitudinal columns (`Years_Since_Baseline`, `nWBV_Change_From_Baseline`, `nWBV_Annual_Change_Rate`, `MMSE_Change_From_Baseline`, `Brain_Volume_Index`, etc.).
  - Read by `app/streamlit_app.py` and `src/evaluate.py`.
- **`data/processed/subject_progression.csv`**
  - Created by `src/feature_engineering.py`. One row per participant (`150` rows) summarizing their entire visit span, total `MMSE` change, `CDR` change, and annualized `nWBV` atrophy rate.
  - Used by Page 4 (`Longitudinal Analysis`) in `app/streamlit_app.py`.

---

### 3. `src/` Folder (Core Python ML Pipeline)

#### `src/__init__.py`
- Empty package marker file so Python lets us run `python -m src.evaluate` and import `from src.predict import ...`.

#### `src/data_loader.py`
- **Responsibility:** Defines project folder paths (`PROJECT_ROOT`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `MODELS_DIR`, `RESULTS_DIR`) and loads raw CSVs safely.
- **Key functions:**
  - `load_longitudinal_data()` -> reads `data/raw/oasis_longitudinal.csv`.
  - `load_cross_sectional_data()` -> reads `data/raw/oasis_cross-sectional.csv`.
  - `get_dataset_summary(df, is_longitudinal=True)` -> computes row counts, missing values, unique participants, and group counts.
- **Used by:** `src/preprocessing.py`, `src/evaluate.py`, `app/streamlit_app.py`, and notebooks.
- **If deleted:** Every module importing paths or data loaders crashes with `ModuleNotFoundError`.

#### `src/preprocessing.py`
- **Responsibility:** Cleans data and prevents participant/target leakage.
- **Important constants & functions:**
  - `CLINICAL_MRI_FEATURES`: `["Visit", "MR Delay", "Sex_Encoded", "Age", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF"]` (excludes `CDR`, `Group`, `Hand`).
  - `MRI_DEMOGRAPHICS_FEATURES`: Same list **without `MMSE`**.
  - `clean_longitudinal_dataframe(df)`: Strips strings, checks duplicates (`0`), sorts by `["Subject ID", "Visit", "MR Delay"]`, maps `M/F` to `1/0`, creates binary target `Impaired = (CDR > 0)`.
  - `split_by_participant(df)`: Uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `Subject ID` and asserts `len(overlap) == 0`.
  - `build_preprocessing_pipeline(feature_names)`: Creates `ColumnTransformer` -> `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])`.
  - `run_preprocessing()`: Fits pipelines **only on `train_df`**, saves `cleaned_dataset.csv`, `preprocessing_pipeline.pkl`, `mri_only_preprocessing_pipeline.pkl`, and `scaler.pkl`.
- **Used by:** `src/feature_engineering.py`, `src/train.py`, `src/predict.py`.

#### `src/feature_engineering.py`
- **Responsibility:** Creates longitudinal features without peeking into future visits.
- **Key functions:**
  - `add_causal_longitudinal_features(df)`: Computes baseline values via `.groupby("Subject ID").first()`, then calculates `nWBV_Change_From_Baseline`, `nWBV_Annual_Change_Rate`, `MMSE_Change_From_Baseline`, and lag-1 differences using `.shift(1)`.
  - `build_subject_progression_table(df)`: Summarizes each of the 150 subjects (`Total_Visits`, `Follow_Up_Years`, `nWBV_Annual_Rate`, `Converted_From_Normal`).
- **Used by:** `src/train.py` and `app/streamlit_app.py` (via `final_dataset.csv` and `subject_progression.csv`).

#### `src/train.py`
- **Responsibility:** Trains 5 classifiers across 2 main experiments + 1 longitudinal conversion experiment, evaluates them, and saves the winning models and metrics.
- **Key functions:**
  - `get_candidate_models()`: Returns `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `CalibratedClassifierCV(SVC(...))`, and `XGBClassifier`.
  - `evaluate_experiment(...)`: Runs 5-fold `StratifiedGroupKFold` CV (fitting a fresh preprocessing pipeline inside every fold!) and evaluates on the 75-visit held-out test set. Selects the best model by `F1-Score`, `ROC-AUC`, and `CV_F1_Mean`.
  - `run_longitudinal_conversion_experiment(...)`: Tests predicting future `CDR >= 0.5` from Visit 1 baseline features among 85 baseline-normal subjects (`15` converted).
  - `train_all()`: Saves `best_model.pkl`, `mri_only_model.pkl`, and all `results/*.csv` + `results/evaluation_summary.json`.

#### `src/evaluate.py`
- **Responsibility:** Generates all static PNG charts in `results/` (`diagnosis_distribution.png`, `feature_distributions.png`, `correlation_heatmap.png`, `longitudinal_analysis.png`, `cross_sectional_overview.png`, `model_comparison.png`, `confusion_matrix.png`, `feature_importance.png`).
- **Note:** Running `python -m src.evaluate` runs `train_all()` + all chart generation in one command.

#### `src/predict.py`
- **Responsibility:** Bridge between saved `.pkl` files and the live Streamlit UI.
- **Key code block:**
  ```python
  def predict_cognitive_status(input_data: Dict[str, float], use_mri_only: bool = False):
      artifacts = load_inference_artifacts(use_mri_only=use_mri_only)
      row = {feat: input_data.get(feat, np.nan) for feat in artifacts["features"]}
      input_df = pd.DataFrame([row], columns=artifacts["features"])
      X_transformed = artifacts["pipeline"].transform(input_df)
      pred_class = int(artifacts["model"].predict(X_transformed)[0])
      probs = artifacts["model"].predict_proba(X_transformed)[0]
      ...
  ```
- **Why written this way?** It puts user dictionary inputs into a single-row DataFrame in the exact column order used during training, transforms it with the **already-fitted** `pipeline.transform()` (never `.fit_transform()`!), and returns both class `0/1` and exact probabilities.
- **Used by:** `app/streamlit_app.py`.

---

### 4. `models/` Folder (Saved Binary Artifacts)
- `best_model.pkl`: Trained `LogisticRegression` for Experiment 1 (Clinical + MRI).
- `preprocessing_pipeline.pkl`: Fitted median imputer + `StandardScaler` for Experiment 1's 10 features.
- `mri_only_model.pkl`: Trained `RandomForestClassifier` for Experiment 2 (MRI + Demographics only).
- `mri_only_preprocessing_pipeline.pkl`: Fitted imputer + scaler for Experiment 2's 9 features.
- `scaler.pkl`: Extracted `StandardScaler` object from Experiment 1.
- **If deleted:** Page 3 (`Alzheimer's Prediction`) fails until you re-run `python -m src.evaluate`.

---

### 5. `results/` Folder (Metrics & Charts)
- `evaluation_summary.json`: Master JSON containing best model names, ROC curves (`fpr`, `tpr`, `auc`), confusion matrices, and data audit stats—read directly by `app/streamlit_app.py`.
- `model_comparison.csv`, `mri_only_comparison.csv`, `conversion_experiment.csv`, `feature_importance.csv`, `mri_only_feature_importance.csv`: Metric tables read by `app/streamlit_app.py`.
- `*.png`: High-resolution static graphs for your report, slides, and README.

---

### 6. `app/` Folder (Web Application)
- **`app/streamlit_app.py`**: The complete 6-page interactive medical research dashboard (**NeuroPredict AI**). Loads `data/processed/*.csv` and `results/*`, renders Plotly charts, and calls `src/predict.py` on user form submission. (Explained in full detail in Phase 5 & Phase 7.)

---

### 7. `notebooks/` & Documentation
- **`notebooks/01_data_exploration.ipynb` .. `05_model_evaluation.ipynb`**: Executed Jupyter notebooks with saved cell outputs documenting EDA, preprocessing, feature engineering, training, and evaluation step-by-step.
- **`README.md`**: GitHub-ready project overview, setup instructions, and summary tables.
- **`PROJECT_REPORT.md`**: Formal academic project report (Abstract through References) for college submission.

---

## PHASE 4: Machine Learning Explanation

### 1. Dataset & Column Dictionary (`oasis_longitudinal.csv`)
| Column | Meaning | Example | Used as Predictor? |
| :--- | :--- | :--- | :--- |
| `Subject ID` | Unique patient ID (`OAS2_0001`) | `OAS2_0001` | No (used to group train/test split!) |
| `MRI ID` | Unique scan ID | `OAS2_0001_MR1` | No |
| `Group` | Retrospective subject label (`Nondemented`, `Demented`, `Converted`) | `Converted` | No (would leak future outcome!) |
| `Visit` | Visit sequence number (`1` to `5`) | `2` | Yes |
| `MR Delay` | Days elapsed since Visit 1 | `457` | Yes |
| `M/F` | Biological sex (`M` or `F`) | `M` | Yes (`Sex_Encoded`: 1/0) |
| `Hand` | Dominant hand (`R` for all 373 rows) | `R` | No (zero variance) |
| `Age` | Age in years (`60–98`) | `87` | Yes |
| `EDUC` | Years of education (`6–23`) | `14` | Yes |
| `SES` | Socioeconomic status (`1` highest – `5` lowest) | `2` | Yes |
| `MMSE` | Mini-Mental State Exam score (`0–30`, higher = better) | `27` | Yes in Exp 1; Excluded in Exp 2 |
| `CDR` | Clinical Dementia Rating (`0`, `0.5`, `1`, `2`) | `0.5` | **Target definition** (`CDR > 0`), NEVER a feature! |
| `eTIV` | Estimated Total Intracranial Volume ($\text{mm}^3$) | `1987` | Yes |
| `nWBV` | Normalized Whole Brain Volume (brain/skull ratio) | `0.696` | Yes |
| `ASF` | Atlas Scaling Factor | `0.883` | Yes |

### 2. Preprocessing & Why Every Step Matters
- **Missing Values:** Only `SES` (`19` missing) and `MMSE` (`2` missing) have NaNs. We use `SimpleImputer(strategy="median")` because `MMSE` is skewed (median 29, mean 27.34, min 4).
- **Encoding:** `M/F` -> `Sex_Encoded` (`M=1`, `F=0`) because ML models require numbers.
- **Scaling:** `Age` (~77) and `eTIV` (~1500) are on huge scales compared to `nWBV` (~0.73). Without `StandardScaler` ($z = (x - \mu)/\sigma$), Logistic Regression and SVM would be dominated by `eTIV` just because its numbers are larger!
- **Participant-Level Splitting (`StratifiedGroupKFold`):** If Patient X has 3 visits and Visit 1 is in `train` while Visit 2 is in `test`, the model memorizes Patient X's skull size (`eTIV`) and age—getting fake 95% accuracy! `StratifiedGroupKFold` keeps all visits of a patient together (`121` train subjects / `29` test subjects).

### 3. Why Logistic Regression Won Experiment 1 (and Other Models)
- **Logistic Regression (Best Exp 1 — 81.33% Acc, 0.868 AUC):** Fits a smooth linear boundary over standardized features. With 373 rows and strong monotonic signals (`MMSE` down + `nWBV` down -> higher impairment risk), a simple linear boundary generalizes best without overfitting.
- **Random Forest (Best Exp 2 F1 — 63.77% F1) & XGBoost:** Great for non-linear interactions (`nWBV` + `eTIV` + `Age`), which helped Random Forest edge out F1 when `MMSE` was removed, though Logistic Regression still had higher ROC-AUC (`0.7575`) in Exp 2.
- **Decision Tree:** Easy to visualize, but a single tree overfits small noisy splits (`72.00%` Acc).
- **SVM (RBF):** Wrapped in `CalibratedClassifierCV` so it outputs calibrated probabilities.

### 4. Metrics Explained Simply
- **Accuracy (`81.33%`):** Out of 75 test visits, how many were classified right (`(37 + 24) / 75 = 61 / 75`).
- **Precision (`85.71%`):** When the model predicts *Impaired*, how often is it actually impaired (`24 / (24 + 4)`). Low false alarms!
- **Recall (`70.59%`):** Out of all truly impaired visits, how many did we catch (`24 / (24 + 10)`). Very important in healthcare so sick patients aren't missed.
- **F1-Score (`77.42%`):** Harmonic mean of Precision and Recall—balances both.
- **ROC-AUC (`0.8680`):** Measures how well the model ranks an impaired visit higher in probability than a healthy visit across all thresholds (`0.5` = random guess, `1.0` = perfect).

> **Phase 4 Recap & Self-Check:**  
> 1. Why did we fit `SimpleImputer` and `StandardScaler` only on `train` data?  
> 2. What happens to accuracy and ROC-AUC when we remove `MMSE` in Experiment 2, and why is that a valuable finding?

---

## PHASE 5: Frontend Explanation (Streamlit UI)

### 1. What is Frontend Development & How Does Streamlit Work?
Normally, web frontends require writing **HTML** (structure), **CSS** (colors/layout), and **JavaScript/React** (button clicks, state, dynamic charts).  
**Streamlit** lets us build a modern web UI purely in Python (`app/streamlit_app.py`):
- **Custom CSS (`st.markdown("<style>...</style>", unsafe_allow_html=True)`):** At the top of `app/streamlit_app.py`, we injected custom CSS for the Google `Inter` font, dark navy medical sidebar gradient, `.hero-banner`, `.metric-card`, and `.disclaimer-box`.
- **Layout & Components:**
  - `st.sidebar.radio(...)` creates the 6-page navigation menu.
  - `st.columns(4)` creates responsive side-by-side KPI cards.
  - `st.tabs([...])` organizes Cohort Trajectories, Participant Explorer, and Conversion Experiment cleanly.
  - `st.plotly_chart(..., width="stretch")` embeds interactive Plotly graphs.
- **Forms & State (`st.form("prediction_form")`):**
  - Normally in Streamlit, changing *any* slider reruns the entire Python script immediately.
  - Wrapping inputs inside `with st.form("prediction_form"):` batches all 10 inputs so the model **only runs when the user clicks `st.form_submit_button("Run Cognitive Status Prediction")`**.
- **Loading & Error Handling:**
  - Startup check wraps `load_app_data()` in `try ... except Exception as exc:` and calls `st.error(...)` + `st.stop()` if `.pkl` or `.csv` files are missing.
  - `with st.spinner("Running preprocessing pipeline and model inference..."):` shows a loading spinner during prediction.

---

## PHASE 6: Backend, Server & API Explanation

Let's connect how traditional **Backend + REST API** works vs **how Streamlit works in our project**:

1. **In a traditional decoupled app (e.g., React + FastAPI):**
   - You run a FastAPI server with an endpoint `@app.post("/predict")`.
   - Frontend sends an **HTTP POST** request with **JSON** body `{"Age": 78, "MMSE": 27, ...}`.
   - Backend validates JSON, calls `predict_cognitive_status()`, and returns HTTP `200 OK` with JSON `{"predicted_class": 1, "probability_impaired": 0.82}`.
2. **In THIS project (`app/streamlit_app.py`):**
   - There is **no separate FastAPI/Flask REST endpoint** (`/predict`).
   - Instead, **Streamlit itself is the Python backend server** (listening on `http://localhost:8501`).
   - When your browser opens `localhost:8501`, Streamlit serves the web page via **HTTP GET**, and then opens a live **WebSocket** connection.
   - When you click **Run Cognitive Status Prediction**, your browser sends the widget values over the WebSocket to the Streamlit Python server, which executes `app/streamlit_app.py` from top to bottom, calls `src/predict.py -> predict_cognitive_status(input_payload)` directly in Python memory, and pushes the updated HTML/Plotly chart back to your browser!

*(Tip for interviews: Being able to say "For this prototype I used Streamlit's integrated server-UI architecture for rapid deployment, and if we scale to a hospital mobile/React app later, we can wrap `src/predict.py` inside a FastAPI `POST /predict` endpoint in 20 lines of code" sounds super mature and senior!)*

---

## PHASE 7: Complete Execution Flow (Click-to-Prediction)

Follow one real user prediction step by step:

1. **User opens `http://localhost:8501`:** Browser loads the app from the Streamlit server.
2. **Data & Cache Load:** `app/streamlit_app.py` runs `load_app_data()` (decorated with `@st.cache_data` so CSVs/JSONs aren't re-read from disk on every click).
3. **User navigates to `🩺 Alzheimer's Prediction`:** `st.sidebar.radio` sets `page = "🩺 Alzheimer's Prediction"`.
4. **User chooses mode & fills form:** Chooses `"Clinical + MRI Model (Includes MMSE)"`, sets Age=`78`, Sex=`F`, EDUC=`14`, SES=`2`, Visit=`1`, MR Delay=`0`, MMSE=`27`, eTIV=`1480`, nWBV=`0.720`, ASF=`1.180`.
5. **User clicks `Run Cognitive Status Prediction`:** `submitted` becomes `True`.
6. **Payload Dictionary Built (`app/streamlit_app.py`):** Packs values into `input_payload` (converting `Sex` `"M"/"F"` to `1.0/0.0`).
7. **Inference Call (`src/predict.py -> predict_cognitive_status()`):**
   - Calls `load_inference_artifacts(use_mri_only=False)` to load `models/best_model.pkl` and `models/preprocessing_pipeline.pkl`.
   - Converts `input_payload` to a 1-row `pd.DataFrame` with exact column order `CLINICAL_MRI_FEATURES`.
   - Calls `pipeline.transform(input_df)` -> applies training-set median imputation and `StandardScaler`.
   - Calls `model.predict(X_transformed)` and `model.predict_proba(X_transformed)`.
8. **Result Returned & Rendered (`app/streamlit_app.py`):** Displays green/red banner (`st.success` or `st.error`), Plotly horizontal probability bar chart, feature importance chart, and medical disclaimer.

---

## PHASE 8: How to Run & Debug the Project on Windows

### Prerequisites
- Windows 10/11, Python 3.10+ (this system has Python 3.14.7 via `py` launcher), VS Code or PowerShell.

### Step-by-Step Terminal Commands (PowerShell in VS Code)
```powershell
# 1. Navigate to the project folder
cd c:\Users\vinee\OneDrive\Desktop\alzheimers-prediction

# 2. (Already done for you) Virtual environment & dependencies:
# py -m venv .venv
# .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Re-run training, evaluation, and chart generation anytime:
.\.venv\Scripts\python.exe -m src.evaluate

# 4. Start the Streamlit web app:
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Then open **`http://localhost:8501`** in Chrome/Edge (Streamlit usually opens it automatically).

### Common Windows Errors & Fixes
| Error | Cause | Fix |
| :--- | :--- | :--- |
| `python : The system cannot find the path specified` | Windows Store `python.exe` stub is ahead in PATH | Always use `.\.venv\Scripts\python.exe` or `py` |
| `ModuleNotFoundError: No module named 'src'` | Running `python src/train.py` directly instead of `-m` | Run `.\.venv\Scripts\python.exe -m src.train` from project root |
| `FileNotFoundError: data/raw/oasis_longitudinal.csv` | Raw CSVs missing | Re-extract `archive.zip` into `data/raw/` |
| `streamlit` not recognized | `.venv` not activated | Use `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py` |

---

## PHASE 9: How We Built This Project (Chronological Journey)

1. **Workspace & Dataset Inspection:** Extracted `archive.zip` into `data/raw/` and wrote a quick inspection script to discover `373` rows, `150` subjects, constant `Hand='R'`, and that `Group='Converted'` is retrospective.
2. **Data Loader (`src/data_loader.py`):** Centralized file paths and raw CSV loading.
3. **Preprocessing (`src/preprocessing.py`):** Implemented duplicate checks, `Impaired = CDR > 0`, `StratifiedGroupKFold` by `Subject ID`, and training-only `Pipeline` (`SimpleImputer` + `StandardScaler`).
4. **Feature Engineering (`src/feature_engineering.py`):** Built causal longitudinal features and `subject_progression.csv`.
5. **Model Training & Experiments (`src/train.py`):** Benchmarked 5 classifiers on Clinical+MRI vs MRI-Only, plus the baseline-to-conversion CV experiment; saved `.pkl` files and JSON/CSV metrics.
6. **Visualization (`src/evaluate.py`):** Generated 8 static PNG charts in `results/`.
7. **Inference & Dashboard (`src/predict.py`, `app/streamlit_app.py`):** Built the 6-page Streamlit app with custom medical styling and Plotly charts.
8. **Automated Verification:** Verified all 5 notebooks (`nbclient`) and all 6 Streamlit pages (`AppTest` + live HTTP `200 OK` check).
9. **Documentation:** Authored `README.md`, `PROJECT_REPORT.md`, `run.bat`, and this complete guide.

**Implemented vs Future Improvements:**
- *Implemented:* Tabular OASIS-2/OASIS-1 analysis, leak-free 5-model benchmark, Clinical vs MRI-only ablation, longitudinal atrophy tracking, interactive 6-page Streamlit UI.
- *Future Improvements:* Raw 3D MRI + PET imaging with 3D CNNs, larger ADNI / OASIS-3 cohorts, SHAP per-patient explainability, and decoupling into a FastAPI + Docker cloud service.

---

## PHASE 10: Placement & Professor Interview Preparation (30+ Q&A)

### 1-Minute Pitch
> "I built **NeuroPredict AI**, an end-to-end Machine Learning and longitudinal analytics system for Alzheimer's disease using the OASIS-2 MRI dataset (`373` visits, `150` participants). Unlike naive approaches that split visits randomly and leak patient identity or `CDR` scores, I enforced participant-level `StratifiedGroupKFold` splitting and training-only scaling pipelines. Across five models, **Logistic Regression** achieved **81.33% accuracy** and **0.868 ROC-AUC** with Clinical+MRI features, and removing `MMSE` revealed how much signal comes from structural brain volume (`nWBV`, `eTIV`, `ASF`) alone. I also tracked longitudinal brain atrophy rates (`-0.0064/yr` in Demented vs `-0.0036/yr` in Nondemented) and deployed everything in a 6-page interactive **Streamlit** dashboard."

### 30 Technical Interview Questions & Beginner-Friendly Answers

1. **Q: What is the difference between classification and progression prediction in your project?**  
   **A:** Classification predicts whether a *current* visit shows impairment (`CDR >= 0.5`). Progression prediction forecasts whether a *healthy* baseline patient will convert to dementia in future visits.
2. **Q: Why did you use `StratifiedGroupKFold` instead of `train_test_split`?**  
   **A:** Because patients have 2–5 visits. Random splitting puts the same patient in both train and test (participant leakage). `StratifiedGroupKFold` groups by `Subject ID` while preserving class balance.
3. **Q: Why did you fit `StandardScaler` only on the training set?**  
   **A:** Fitting on the full dataset leaks test-set mean and standard deviation into training. Fitting only on train simulates unseen real-world patients.
4. **Q: Why did you exclude `CDR` from input features?**  
   **A:** Because our target `Impaired` is defined as `CDR > 0`. Using `CDR` as an input would be 100% target leakage.
5. **Q: Why did you run Experiment 2 without `MMSE`?**  
   **A:** `MMSE` is a cognitive test closely tied to `CDR`. Removing `MMSE` measures how well structural MRI brain measurements (`nWBV`, `eTIV`, `ASF`) and demographics predict impairment on their own.
6. **Q: Why did you drop the `Hand` column?**  
   **A:** Every single row in `oasis_longitudinal.csv` has `Hand = 'R'` (zero variance), so it carries zero predictive information.
7. **Q: Why did Logistic Regression beat XGBoost on this dataset?**  
   **A:** With only 373 rows and 10 features, simpler regularized linear models generalize better than complex tree ensembles, which can overfit small folds.
8. **Q: How did you handle missing values?**  
   **A:** Only `SES` (19 missing) and `MMSE` (2 missing) had NaNs; we imputed them with the training-set median inside `SimpleImputer`.
9. **Q: What does `nWBV` mean biologically?**  
   **A:** Normalized Whole Brain Volume—the ratio of brain tissue volume to intracranial volume. As brain cells atrophy in Alzheimer's, `nWBV` decreases.
10. **Q: What longitudinal finding did you observe for `nWBV`?**  
    **A:** `Demented` (`-0.0064/yr`) and `Converted` (`-0.0056/yr`) participants lose brain volume nearly twice as fast as `Nondemented` controls (`-0.0036/yr`).
11. **Q: Why was the Baseline-to-Conversion AUC low (`~0.67` max)?**  
    **A:** Only 15 out of 85 baseline-normal subjects recorded `CDR >= 0.5` later. Static Visit 1 tabular summaries on a small sample don't capture enough early signal without raw MRI/PET or larger cohorts.
12. **Q: Why did you use `class_weight="balanced"`?**  
    **A:** To penalize mistakes on the slightly smaller Impaired class (`167` vs `206` visits) proportionally so the model doesn't favor the majority class.
13. **Q: What is ROC-AUC and why is it better than Accuracy alone?**  
    **A:** Accuracy depends on a single 0.5 threshold; ROC-AUC evaluates ranking quality across all probability thresholds, which is crucial in medical screening.
14. **Q: What is in your confusion matrix for the best model?**  
    **A:** On 75 test visits: 37 True Negatives, 4 False Positives, 10 False Negatives, 24 True Positives (85.7% precision, 70.6% recall).
15. **Q: Why use `Joblib` instead of `pickle`?**  
    **A:** `Joblib` is faster and more memory-efficient for scikit-learn models containing large NumPy arrays.
16. **Q: Why save `preprocessing_pipeline.pkl` separately or alongside `best_model.pkl`?**  
    **A:** New user inputs arrive in raw units (e.g., Age=78, eTIV=1480). Without the exact same imputer and scaler from training, the model receives unscaled numbers and outputs garbage.
17. **Q: How does Streamlit work—is it frontend or backend?**  
    **A:** Both! The Python script runs on the backend server and automatically renders interactive HTML/JS widgets in the browser over HTTP and WebSockets.
18. **Q: Why did you use `st.form` on the Prediction page?**  
    **A:** Without `st.form`, Streamlit reruns the entire script every time you move a single slider. `st.form` waits until the user clicks Submit.
19. **Q: What does `@st.cache_data` do in `streamlit_app.py`?**  
    **A:** It caches loaded CSVs and JSON metrics in memory so Streamlit doesn't re-read files from disk on every button click.
20. **Q: If you needed a mobile app later, how would you expose this model?**  
    **A:** Wrap `predict_cognitive_status()` from `src/predict.py` inside a **FastAPI** `POST /predict` endpoint returning JSON, while keeping the ML logic unchanged.
21. **Q: What happens if a user enters a missing value or extreme value?**  
    **A:** Streamlit `number_input` and `slider` enforce min/max bounds (`Age 50–105`, `MMSE 0–30`), and `SimpleImputer` handles `NaN` in `MRI-Only` mode where `MMSE` is omitted.
22. **Q: Why didn't you merge `oasis_cross-sectional.csv` into training?**  
    **A:** OASIS-1 uses a 1–5 categorical `Educ` scale and includes 201 young adults without cognitive scores, whereas OASIS-2 uses years of education (`6–23`) for older adults (`60–98`).
23. **Q: What is `CalibratedClassifierCV` doing on SVM?**  
    **A:** Standard SVM outputs distances to a hyperplane, not probabilities. `CalibratedClassifierCV` fits probability calibration so `predict_proba()` is reliable.
24. **Q: What is the difference between `eTIV` and `ASF`?**  
    **A:** `eTIV` estimates total intracranial volume, while `ASF` is the Atlas Scaling Factor used to normalize head size to a reference atlas—they are nearly inversely proportional.
25. **Q: How do you ensure causal longitudinal features don't leak future data?**  
    **A:** We sort by `["Subject ID", "Visit", "MR Delay"]` and only compare against Visit 1 baseline or `.shift(1)` (previous visit), never `.shift(-1)`.
26. **Q: What happens if the dataset changes or new patients are added?**  
    **A:** Drop the updated CSV in `data/raw/` and re-run `python -m src.evaluate`—the entire pipeline retrains, re-evaluates, regenerates charts, and updates `.pkl` files automatically.
27. **Q: How would you deploy this project to the cloud?**  
    **A:** Push to GitHub (excluding `.venv/`) and deploy directly on **Streamlit Community Cloud**, or containerize with a `Dockerfile` on Render/AWS/GCP.
28. **Q: What happens if multiple users access the Streamlit app simultaneously?**  
    **A:** Streamlit creates an isolated session state per browser tab while sharing `@st.cache_data` read-only datasets; for high concurrency, you scale behind a load balancer or separate FastAPI inference workers.
29. **Q: What are the main limitations of this system?**  
    **A:** Small cohort (`150` subjects, `14` converters), tabular MRI summaries instead of raw 3D MRI/PET scans, and single-cohort validation without external clinical trial data.
30. **Q: What is your #1 future improvement?**  
    **A:** Integrating **ADNI** and **OASIS-3** cohorts with 3D CNN feature extraction on raw MRI/PET scans and **SHAP** explainability for clinicians.
