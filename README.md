# HR Attrition & Retention Intelligence System

A Streamlit web application that predicts employee attrition risk, runs a second retention analysis for at-risk employees, and gives HR managers personalised, rule-based retention strategies and a downloadable PDF report.

---

## Overview

Most HR practices (exit interviews, annual surveys) are reactive. This system lets an HR manager enter an employee profile and get an attrition prediction immediately, then decide what to do about it.

It uses two models trained on two separate datasets:

| Model | Dataset | Input | Question it answers |
|---|---|---|---|
| Attrition model | IBM HR Analytics (1,470 records) | 30 static HR profile features | Is this employee structurally likely to leave? |
| Retention model | Kaggle HR Employee Churn (14,999 records) | 8 dynamic engagement features | Is this employee disengaging right now? |

The retention model runs only when the attrition model flags the employee as HIGH or MEDIUM risk.

---

## Features

- **Five-stage guided workflow:** Input → Prediction → Risk Analysis → Retention (conditional) → Output
- **Conditionally gated dual-model inference** that mirrors real HR triage
- **Risk analysis:** eight-factor risk chart and an industry benchmark comparison
- **Rule-based retention strategies** covering overtime, compensation, career growth, equity, engagement and emergency stay interviews
- **Model Explainability page** with a model comparison table, per-model confidence and a decision path trace
- **PDF report** generated in memory with ReportLab
- **Single-process deployment:** no separate backend, API or database

---

## Architecture

```
HR manager input
      │
      ▼
Attrition preprocessor (StandardScaler + OneHotEncoder)
      │
      ▼
Attrition stacking ensemble
  XGBoost · Random Forest · Decision Tree · KNN
      │  (out-of-fold probabilities)
      ▼
Logistic Regression meta-learner ──► p_attrition
      │
      ▼
Risk gate:  HIGH ≥ 0.60 · MEDIUM ≥ 0.35 · LOW < 0.35
      │
      ├── LOW ───────────────────────────────┐
      │                                      │
      ▼ HIGH / MEDIUM                        │
Retention stacking pipeline ──► p_retention  │
      │                                      │
      ▼                                      ▼
Combined risk = (p_attrition + p_retention) / 2
Retention score = (1 − combined risk) × 100
      │
      ▼
Strategy engine → Results dashboard → PDF report
```

For LOW-risk employees the combined risk is the attrition probability alone.

### Why stacking

The four base learners have different inductive biases (boosting, bagging, a single high-variance tree, and instance-based learning), so they make different kinds of errors. A Logistic Regression meta-learner, trained on their out-of-fold probabilities, learns how to weight them. Its L2 regularisation limits over-reliance on the correlated XGBoost and Random Forest outputs.

---

## Project structure

```
.
├── Home.py                          # Main workflow page (run this)
├── utils.py                         # Model loading, prediction, risk logic, strategies, PDF generator
├── pages/
│   └── 1_Model_Explainability.py    # Explainability page (3 tabs)
├── requirements.txt
└── <model files>                    # see "Model files" below
```

### Model files

The app expects three serialised model files (loaded with `joblib`):

| File | Contents |
|---|---|
| `preprocessor.pkl` | Fitted attrition `ColumnTransformer` |
| `attrition_model_latest.pkl` | Fitted attrition stacking classifier |
| `stacking_pipeline.pkl` | Fitted retention pipeline (preprocessing + stacking classifier) |

The exact search paths are defined in `utils.py`. Place the files where `utils.py` expects them, or edit the path constants there. If a file is missing, the sidebar shows a model status warning and the app stops at the prediction step.

---

## Getting started

### Requirements

- Python 3.8+
- streamlit, pandas, numpy, scikit-learn, xgboost, joblib, matplotlib, reportlab

### Install and run

```bash
pip install -r requirements.txt
streamlit run Home.py
```

The app opens at `http://localhost:8501`.

Suggested `requirements.txt`:

```
streamlit>=1.32
pandas
numpy
scikit-learn
xgboost
joblib
matplotlib
reportlab
```

Pin the scikit-learn and xgboost versions to the ones used for training. Pickled models can fail to load, or behave differently, on mismatched versions.

---

## Usage

1. Open **Home** and enter the employee profile (30 attrition features).
2. Review the attrition verdict, probability and risk level.
3. Review the risk factor chart and benchmark comparison.
4. If risk is HIGH or MEDIUM, choose whether to run the retention analysis and enter the 8 engagement metrics.
5. Review the combined risk score, retention score and recommended strategies.
6. Click **Generate PDF Report** to download the report.
7. Open **Model Explainability** from the sidebar. It is available only after a prediction has been made.

---

## Models

| Component | Role |
|---|---|
| XGBoost | Gradient-boosted trees; captures non-linear feature interactions |
| Random Forest | Bagged trees; stable, low-variance predictions |
| Decision Tree | Single CART tree; high-variance signal that adds ensemble diversity |
| KNN (k = 5) | Instance-based; captures local density patterns |
| Logistic Regression | Meta-learner combining the base learners' out-of-fold probabilities |

Training was done in Google Colab and the fitted objects were serialised with `joblib`. The training notebooks are not part of this repository.

### 5-fold cross-validation, averaged confusion matrices (attrition models)

Counts are averaged across folds. Class 0 = retained, class 1 = attrition.

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| XGBoost | 228 | 18 | 5 | 241 |
| Random Forest | 233 | 14 | 7 | 240 |
| Decision Tree | 202 | 45 | 10 | 237 |
| KNN | 186 | 60 | 23 | 224 |
| Stacking | 236 | 11 | 7 | 240 |

The Model Explainability page also shows a comparison table of training metrics for all six models. Those values are hard-coded in `utils.py` (`MODEL_METRICS`) and are not recomputed by the app.

---

## Datasets

- **IBM HR Analytics Employee Attrition & Performance** (Kaggle) — attrition model
- **HR Employee Churn** (Kaggle) — retention model

Both are public datasets and are not redistributed here.

---

## Limitations

- **Explainability is heuristic.** The decision path and risk factor chart are rule-based approximations computed from the input features. They are not SHAP values and not extracted from the model. SHAP is not compatible with the stacking pipeline in its current form (the one-hot encoded inputs and the meta-learner's four-column input make attributions hard to map back to the original features).
- **Benchmarks are static constants.** The industry average (16%), company target (10%) and critical threshold (30%) in the benchmark chart are fixed values in the code, not organisation-specific data.
- **Confusion matrices are not shown in the app.** They come from offline evaluation during training.
- **Models are static.** There is no retraining pipeline or drift detection.
- **No persistence or authentication.** Input and results live in Streamlit session state and are lost when the session ends. There is no login or role-based access control.
- **Manual data entry.** There is no HRIS integration or batch scoring.
- **Decision support only.** Predictions and strategies are recommendations for HR review, not automated decisions about individual employees.

---
