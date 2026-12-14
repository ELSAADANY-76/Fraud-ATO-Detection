# Fraud and Account-Takeover Detection for Fintech — Phase 2 Report

**Course:** CET433 Selected Topics in Cybersecurity, Fall 2026 · **Project 4**
**Team:** Selim, Lojain, Ammar
**Repository:** https://github.com/ELSAADANY-76/Fraud-ATO-Detection

> Draft built from the Phase 2 notebooks. Every number below comes from `notebooks/03–05` and the CSV files in
> `reports/phase2/`. Figures are in `reports/figures/phase2/`. To reach the 10–15 page format, export this file
> to Word/PDF with the figures inserted where marked **[Figure]**.

---

## Executive summary

We built a fraud scoring system for a mid-sized online payment provider. Our final model is **XGBoost with
class weights**, tuned with time-ordered cross-validation and run at a **cost-optimal threshold**.

On the unseen test period (last 20% of the data in time, 56,746 transactions, 74 frauds):

| | Phase 1 baseline (LogReg) | Phase 2 final (XGBoost) |
|---|---:|---:|
| Average precision (AP) | 0.761 | **0.800** |
| Precision | 6.6% | **84.8%** |
| Recall | 89.2% | 75.7% |
| F1 | 0.123 | **0.800** |
| Honest customers blocked (FP) | 931 | **10** |
| Fraud missed (FN) | 8 | 18 |
| **Net saving vs no model** | **EUR −3,931** | **EUR +4,989** |

The baseline caught more fraud but blocked 931 honest customers, so it lost money. The final model blocks
93 times fewer honest customers and turns the business result from a loss into a saving of about EUR 8,900 more
on the same 7.7 hours of test traffic. Every blocked transaction comes with its top 3 SHAP reasons, and a FastAPI
service scores a transaction with its reasons in about 0.25 ms.

**Against our Phase 1 success targets:** precision ≥ 30% (met: 84.8%) and positive net saving (met: EUR +4,989).
Recall ≥ 80% was **not quite met** (75.7%, i.e. 56 of 74 frauds; 60 would have met it). We chose not to lower the
threshold on the test set to hit it, because that would leak the test set into the decision (section 4).

---

## 1. Problem and customer (recap from Phase 1)

* **Customer:** a mid-sized online payment provider processing card payments for e-commerce merchants.
* **Threat cost:** a missed fraud is a chargeback (direct loss of the amount); a wrongly declined honest customer
  costs review time, a lost sale and trust.
* **Why AI:** fraud is rare (0.17%) and changes shape; fixed rules either miss it or block too many customers.
  A model ranks every payment by risk and lets the business pick the cut-off by money.
* **Business cost matrix** (`docs/Business_Cost_Matrix.md`): FN = transaction amount; FP = **EUR 10** (assumed).

## 2. Data and pipeline changes in Phase 2

* Dataset: ULB Credit Card Fraud (Kaggle, DbCL v1.0), 284,807 transactions over 2 days, 492 frauds.
* Same preparation as Phase 1: drop 1,081 exact duplicates, sort by time, **chronological 80/20 split**
  (train 226,980 rows / 399 frauds; test 56,746 / 74).
* **Phase 1 limitation fixed:** the raw `Time` column (seconds since the first transaction) is **removed**, because
  test values lie outside the training range. It is replaced by `Hour` of day.
* `Amount` is log-transformed and standardised inside the Pipeline.
* **One Pipeline per model**; any resampling sits inside an `imblearn` Pipeline, so in cross-validation it is refit on
  each training fold only.
* **Leakage check** (notebook 03, section 1): train ends before test starts; `Time` and `Class` are not features;
  no identical rows in both sets; all fitting happens inside Pipelines. Inherited limitation: V1–V28 were made by
  the dataset authors with PCA on all data.
* Fixed random seed 42 everywhere.

## 3. Models, imbalance handling and tuning

### 3.1 Class weights vs resampling (Project 4 requirement)

Mean average precision over 3 time-ordered folds of the **training** data:

| Model | No handling | Class weights | SMOTE (10% fraud) | Undersample (10% fraud) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.557 | **0.747** | 0.746 | 0.574 |
| XGBoost | 0.779 | 0.781 | **0.782** | 0.768 |

* For Logistic Regression, handling imbalance is essential (+0.19 AP). Class weights and SMOTE give the same result;
  undersampling throws away 90% of honest data and loses.
* For XGBoost the methods are within 0.004 AP of each other. We keep **class weights**: same quality, no synthetic
  frauds, faster, and nothing extra to explain to an auditor.

### 3.2 Models compared (all tuned on training data only)

`RandomizedSearchCV` with `TimeSeriesSplit(3)`, scoring = average precision.

| Model | Why we chose it | Best settings found |
|---|---|---|
| Logistic Regression | Simple, explainable baseline (Phase 1) | C = 0.001 |
| Random Forest | Robust tree ensemble; course's suggested comparison | 100 trees on 30% of rows each, max_depth 12, min_samples_leaf 5, sqrt features, balanced_subsample (light grid for free Colab) |
| **XGBoost** | Course's preferred model for labelled fraud; handles imbalance via `scale_pos_weight` | 400 trees, depth 6, lr 0.05, min_child_weight 5, scale_pos_weight ≈ 568 |
| Isolation Forest | Anomaly detector for when labels are missing | 300 trees, max_samples 4096, max_features 0.5 |

### 3.3 Comparison on the test period (threshold 0.5)  **[Figure: pr_curves_all_models.png]**

| Model | CV AP (train) | Test AP | ROC-AUC | Precision | Recall | F1 | FP | FN | Net saving EUR | ms / txn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 baseline (LR + raw Time) | – | 0.761 | 0.986 | 0.066 | 0.892 | 0.123 | 931 | 8 | −3,931 | – |
| Logistic Regression (tuned) | 0.765 | 0.773 | 0.986 | 0.966 | 0.378 | 0.544 | 1 | 46 | 296 | 0.003 |
| Random Forest | 0.780 | **0.811** | 0.967 | 0.915 | 0.730 | **0.812** | 5 | 20 | 4,042 | 0.037 |
| **XGBoost (final)** | **0.784** | 0.800 | **0.988** | 0.849 | **0.757** | 0.800 | 10 | 18 | **4,989** | 0.005 |
| Isolation Forest (no labels) | 0.176 | 0.086 | 0.960 | 0.136 | 0.284 | 0.183 | 134 | 53 | −1,036 | 0.035 |

**Choice of final model:** we choose by **cross-validated AP on training data** (XGBoost 0.784 vs Random Forest
0.780), not by the test score, so the test set stays a fair final exam. XGBoost also has the best money result,
the highest recall and is 7× faster per prediction than Random Forest, which matters for real-time payments.

**Isolation Forest:** it ranks well overall (ROC-AUC 0.96) but its top alerts are mostly unusual honest payments,
so its precision is low. It is useful only before a fintech has confirmed fraud labels; once labels exist, the
supervised models are far better.

**Measurable gain over the baseline:** +0.039 AP, F1 from 0.12 to 0.80, false declines from 931 to 10, net saving
from EUR −3,931 to EUR +4,989.

## 4. Threshold chosen by business cost  **[Figure: cost_vs_threshold.png]**

* Total cost = sum of missed fraud amounts + EUR 10 × honest customers blocked.
* To keep the test set clean, the threshold is chosen on **out-of-fold scores of the training period** (5 time-ordered
  folds, each scored by a model trained only on earlier data).
* The cost curve is flat between about 0.3 and 0.5 and rises on both sides. The minimum is **0.50**. This is not
  the default by accident: XGBoost's `scale_pos_weight ≈ 568` already shifts its scores towards fraud, so its
  money-optimal cut-off lands there.

| Setting (test period) | Threshold | Precision | Recall | FP | FN | Total cost EUR | Net saving EUR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 baseline | 0.5 | 0.066 | 0.892 | 931 | 8 | 11,659 | −3,931 |
| XGBoost, "catch 90% of fraud" target | 0.0003 | 0.017 | 0.959 | 4,169 | 3 | 41,753 | −34,026 |
| **XGBoost, cost-optimal** | **0.5** | **0.849** | **0.757** | **10** | **18** | **2,738** | **+4,989** |

Chasing recall without a money view would block 4,169 honest customers and lose EUR 34,000.

**Sensitivity:** with a false-decline cost of EUR 2, 5, 10, 25 or 50, the chosen threshold stays at 0.5 and the net
saving stays positive (EUR 5,069 down to 4,589). The decision does not hinge on our EUR 10 assumption.

**[Figure: confusion_matrix_final.png]** — TN 56,662 · FP 10 · FN 18 · TP 56.

## 5. Explainability with SHAP

TreeExplainer on the XGBoost step; red pushes towards fraud, blue towards legitimate.

* **Global view [Figure: shap_summary.png]:** very negative V14, V10 and V12, and high V4, drive fraud scores.
  Amount and Hour play only a small role.
* **False positive [Figure: shap_fp.png]:** an honest EUR 2.00 payment at 22:00 scored 0.9997. V14 = −3.79 (+4.9)
  and V10 = −2.57 (+1.8) look exactly like fraud. An analyst reviewing it would see why it was stopped.
* **False negative [Figure: shap_fn.png]:** a EUR 1.00 fraud at 20:00 scored 0.0001. Its V-features look normal,
  so nothing pushed it towards fraud. Small "test" payments that look normal are the hardest case; this motivates
  behaviour features (new device, velocity) in future work.
* **Reasons for every blocked transaction:** `reports/phase2/blocked_transactions_reasons.csv` lists all 66 blocked
  test transactions with their top 3 SHAP reasons, e.g. *V14 = −7.04 (+5.53), V10 = −4.92 (+1.76), V4 = 3.25 (+1.13)*.
  The API returns the same reasons with every BLOCK decision.

## 6. Robustness: drift and evasion tests

### 6.1 Drift to a later period
The dataset only covers 2 days, so "later months" becomes "the next day". We trained the final pipeline on day 1
only and scored day 2.

| Evaluated on | Transactions | Fraud | AP | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Day 1 hold-out (same period) | 28,848 | 35 | 0.769 | 0.879 | 0.829 |
| Day 2 (later period) | 139,490 | 201 | 0.775 | **0.585** | 0.791 |

Ranking quality holds (AP), but **precision drops from 88% to 58%**: on new data the same threshold blocks more
honest customers. In production the threshold must be re-checked on fresh labelled data every period.

* **Over the hours of the test period**, AP ranges 0.54–0.91 across four ~2-hour slices; the last slice (late night)
  is weakest, with only 11 frauds per slice so the numbers are noisy.
* **Feature drift (PSI) [Figure: psi_drift.png]:** V1 (0.83), V3 (0.57) and V28 (0.40) show major shift between
  train and test. `Hour` has PSI 5.7 only because the test period is the evening of day 2 — a calendar effect of a
  2-day dataset that a production monitor would need to account for.

### 6.2 Evasion (adversarial) test  **[Figure: evasion_curve.png]**
We moved each test fraud's 5 most important features (V14, V4, V12, V1, V10) a fraction *eps* of the way towards
the median honest customer.

| eps | 0 | 0.10 | 0.25 | 0.50 | 0.75 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| Fraud recall | 0.757 | 0.757 | 0.716 | 0.608 | 0.135 | 0.000 |

The model is stable for small changes but collapses when fraudsters manage to look normal on its top features.
Defences: regular retraining, rules and behaviour features that are harder to fake (device, IP, velocity),
and monitoring of the score distribution.

## 7. Working demo: scoring API  (`src/api.py`, notebook 05)

* **FastAPI** service: `GET /health`, `POST /score` (one transaction), `POST /score_batch` (a list). Interactive
  page at `/docs`.
* Input = the raw columns `Time, V1–V28, Amount`; the API builds `Hour` itself, so the same code path is used in
  training and serving.
* Output = fraud probability, APPROVE/BLOCK at the cost-optimal threshold, and the top 3 SHAP reasons.
* **End-to-end on unseen data:** notebook 05 sends all 56,746 test transactions through the API: 14 s in total
  (**0.25 ms per transaction including SHAP**), with the same result as section 4 (TP 56, FP 10, FN 18, net
  EUR +4,989). It also shows the analyst review queue sorted by risk.

Example response:
```json
{"fraud_probability": 0.9999, "decision": "BLOCK", "threshold": 0.5,
 "top_reasons": [{"feature": "V14", "value": -6.80, "shap": 5.02},
                 {"feature": "V10", "value": -4.82, "shap": 1.66},
                 {"feature": "V4",  "value": 4.02,  "shap": 1.14}]}
```

## 8. Deployment and cost discussion

* **Where it sits:** the payment gateway calls `/score` before authorising a card payment. At 0.25 ms per call a
  single small server (2 vCPU) handles thousands of payments per second, far above a mid-sized provider's load.
* **Decision flow:** BLOCK → hold the payment and send it to the review queue with its SHAP reasons (or ask the
  customer for 3-D Secure). APPROVE → pass.
* **Running cost:** one container on a small cloud VM (about EUR 30–60 per month) plus storage for logs; retraining
  takes about 5 minutes on a laptop-class CPU.
* **Business value (test period, about 7.7 hours of traffic):** net saving EUR 4,989 vs no model, and EUR 8,920 better than
  the Phase 1 baseline. Scaled naively to a year that is several million EUR for this traffic level, but this is
  an optimistic upper bound from 2 days of 2013 data.
* **Monitoring:** daily PSI on features and on the score distribution; weekly precision/recall on newly labelled
  chargebacks; re-choose the threshold when the FP cost or fraud mix changes.
* **Retraining:** monthly, or earlier when PSI > 0.25 on a top feature or precision drops (section 6.1).

## 9. Limitations

1. **Only 2 days of data (September 2013)**: no weekly/seasonal patterns; "drift to later months" could only be
   tested as day 1 → day 2.
2. **Anonymised PCA features (V1–V28)**: we cannot say in business words what "V14 very negative" means, which
   limits the explanations for analysts and customers. The PCA was fitted by the dataset authors on all data.
3. **No account-takeover signals** (device, login, IP, location), so ATO is not modelled directly — only
   transaction fraud.
4. **Cost assumptions**: FP = EUR 10 is assumed; FN = amount ignores fees and fraud-ring follow-up losses. The
   sensitivity test shows the decision is stable from EUR 2 to EUR 50.
5. **Few test frauds (74)**: one fraud more or less moves recall by 1.4 points; confidence intervals are wide.
6. **Recall target (80%) not met** on the test period (75.7%).
7. **Evasion test is a simulation** in feature space; a real attacker cannot set V-features directly.

## 10. Ethics statement

* **Data:** public, anonymised dataset (DbCL v1.0); no personal data, no real customers contacted, no live systems
  touched.
* **Fairness:** a false decline hurts real people (blocked purchase, embarrassment). We minimise it explicitly
  through the cost-based threshold (10 false declines in 56,746 payments). We could not test fairness across
  groups (age, region) because the data has no such attributes; a real deployment must audit this.
* **Human in the loop:** the model **holds** payments for review or step-up authentication; it does not close
  accounts or accuse customers. Each decision carries SHAP reasons so it can be reviewed and contested.
* **Transparency and regulation:** explanations support customer complaints and GDPR's right to an explanation of
  automated decisions; logs of scores and reasons should be kept for audit.
* **Misuse:** the evasion results show how the model can be gamed; they are reported for defence and must not be
  published with real feature meanings.

## 11. Individual contributions

See `docs/Contribution_Log.md`. Each member owns one Phase 2 notebook and presents it in the oral.

| Member | Phase 2 part | Files |
|---|---|---|
| Selim | Final models: class weights vs resampling, tuning, comparison | `notebooks/03_Model_Comparison.ipynb` |
| Lojain | Business threshold, SHAP, drift and evasion tests | `notebooks/04_Threshold_SHAP_Drift.ipynb` |
| Ammar | Scoring API and demo, deployment/cost section | `src/api.py`, `notebooks/05_Scoring_API_Demo.ipynb` |

## 12. How to reproduce

1. Put `creditcard.csv` in Google Drive at `MyDrive/Fraud-ATO-Detection./data/`.
2. Open notebooks 03 → 04 → 05 in Colab (each one clones the repo and mounts Drive by itself) and *Run all*.
   Notebook 03 takes about 10 minutes on Colab; 04 and 05 about 1 minute each.
3. The model and threshold are saved in `MyDrive/Fraud-ATO-Detection./models/` and loaded by the API.
