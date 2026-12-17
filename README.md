# Fraud and Account-Takeover Detection for Fintech

## 📌 Project Overview

An AI-powered fraud detection system designed to identify suspicious financial transactions and help fintech companies reduce fraudulent activities while minimizing false declines of legitimate transactions.

The project focuses on applying machine learning techniques to financial transaction data to distinguish between legitimate and fraudulent activities.

## 🎯 Objectives

- Detect fraudulent financial transactions.
- Reduce financial losses caused by fraud.
- Minimize false positives and unnecessary transaction declines.
- Explore machine learning techniques for fraud detection.
- Investigate account-takeover detection as a potential extension.

## 📊 Dataset

**ULB Credit Card Fraud Detection Dataset**

The dataset contains anonymized credit card transactions labeled as legitimate or fraudulent.

Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## 🛠️ Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn, imbalanced-learn
- XGBoost
- SHAP
- FastAPI (scoring API)
- GitHub

## 📁 Project Structure

```text
Fraud-ATO-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
├── docs/
├── reports/
│   └── figures/
├── models/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 👥 Team Members

| Name | Role |
|---|---|
| Selim | Models and tuning (Phase 2), preprocessing and baseline (Phase 1) |
| Lojain | Threshold, SHAP, drift (Phase 2), EDA and repo (Phase 1) |
| Ammar | Scoring API and demo (Phase 2), business cost (Phase 1) |

Details: `docs/Contribution_Log.md`.

## 📅 Project Phases

### Phase 1 – Proposal and Baseline
- Problem definition and market analysis.
- Dataset exploration and analysis.
- Data preprocessing.
- Baseline machine learning model.
- Model evaluation.

### Phase 2 – Final System and Defense
- Model improvement and comparison.
- Hyperparameter tuning.
- Explainable AI using SHAP or LIME.
- Robustness and data drift testing.
- Fraud detection scoring API.

#### Phase 2 results (test period, unseen data)

| | Phase 1 baseline | Phase 2 final (XGBoost) |
|---|---:|---:|
| Average precision | 0.761 | 0.800 |
| Precision / Recall | 6.6% / 89.2% | 84.8% / 75.7% |
| Honest customers blocked | 931 | 10 |
| Net saving vs no model | EUR -3,931 | EUR +4,989 |

| Notebook / file | Content | Owner |
|---|---|---|
| `notebooks/03_Model_Comparison.ipynb` | Class weights vs resampling, tuning (TimeSeriesSplit), LR / RF / XGBoost / Isolation Forest | Selim |
| `notebooks/04_Threshold_SHAP_Drift.ipynb` | Cost-optimal threshold, SHAP (FP, FN, every blocked txn), drift and evasion tests | Lojain |
| `notebooks/05_Scoring_API_Demo.ipynb`, `src/api.py` | FastAPI scoring service, end-to-end demo on unseen data | Ammar |
| `src/fraud_utils.py` | Shared data split, features and business-cost functions | |
| `reports/phase2/Phase2_Report.md` | Phase 2 report (results, deployment, limitations, ethics) | All |

**Run it:** put `creditcard.csv` in `MyDrive/Fraud-ATO-Detection./data/`, then open notebooks 03 → 04 → 05 in Colab and *Run all*.
Locally: `pip install -r requirements.txt`, put the CSV in `data/raw/`, run the notebooks (or, for the API only, `python src/train_final.py`, about 1 minute), then
`uvicorn api:app --app-dir src` and open http://localhost:8000/docs.

## 📌 Course Information

**Course:** CET433 – Selected Topics in Cybersecurity  
**Semester:** Fall 2026  
**Project:** Project 4 – Fraud and Account-Takeover Detection for Fintech
