# Individual Contribution Log

The rubric checks that **commit history matches the claimed work**. Each member commits their own part
from their own GitHub account (Colab: *File → Save a copy in GitHub*, or upload on github.com).

## Phase 1

| Member | Work |
|---|---|
| Selim | Preprocessing pipeline, baseline model, leakage check |
| Lojain | Repository setup, README, EDA |
| Ammar | Business cost matrix, business metric, presentation |

## Phase 2

| Member | Work | Files | Oral: be ready to explain |
|---|---|---|---|
| Selim | Class weights vs resampling, tuning with TimeSeriesSplit, 4-model comparison, final model choice | `notebooks/03_Model_Comparison.ipynb` | Why AP not accuracy; why TimeSeriesSplit; why XGBoost; why Isolation Forest is weak here |
| Lojain | Cost-optimal threshold, SHAP (global, FP, FN, every blocked txn), drift and evasion tests | `notebooks/04_Threshold_SHAP_Drift.ipynb` | How the threshold is chosen without touching test; how to read a SHAP waterfall; what PSI means |
| Ammar | Scoring API, end-to-end demo on unseen data, deployment and cost section | `src/api.py`, `notebooks/05_Scoring_API_Demo.ipynb` | What each endpoint returns; latency; how it would sit in a payment flow; monitoring and retraining |
| All | Phase 2 report and slides | `reports/phase2/Phase2_Report.md` | Limitations and ethics |

## Dated log (fill in as you work)

| Date | Member | What was done | Commit |
|---|---|---|---|
| | | | |
