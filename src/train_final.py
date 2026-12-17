"""Train and save the final model in about a minute, without the full tuning.

Use this when the models folder is empty and you only want to run the API.
It fits XGBoost with the best settings found by notebook 03 and saves the
same three files notebooks 03 and 04 save:
    final_model.joblib, final_model_info.json, threshold.json

Run (from the repository folder):
    python src/train_final.py
Then start the API:
    uvicorn api:app --app-dir src --port 8000      -> open http://localhost:8000/docs
"""
import json
import os
import sys

import joblib
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(__file__))
from fraud_utils import (FP_COST, MODEL_DIR, MODEL_FEATURES, SEED, business_cost,  # noqa: E402
                         load_and_split, make_preprocessor, xy)

# Best settings from notebook 03 (RandomizedSearchCV + TimeSeriesSplit, CV AP 0.784)
BEST = dict(n_estimators=400, max_depth=6, learning_rate=0.05, min_child_weight=5)
THRESHOLD = 0.5  # cost-optimal threshold from notebook 04

train, test = load_and_split()
X_train, y_train = xy(train)
X_test, y_test = xy(test)
spw = float((y_train == 0).sum() / y_train.sum())

model = Pipeline([
    ("prep", make_preprocessor()),
    ("clf", XGBClassifier(subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, n_jobs=-1,
                          random_state=SEED, eval_metric="aucpr", **BEST)),
]).fit(X_train, y_train)

scores = model.predict_proba(X_test)[:, 1]
print("Test AP:", round(average_precision_score(y_test, scores), 4))
print(business_cost(y_test, scores >= THRESHOLD, X_test["Amount"]))

os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, os.path.join(MODEL_DIR, "final_model.joblib"))
json.dump({"model": "XGBoost", "cv_ap": 0.7839, "best_params": {f"clf__{k}": v for k, v in BEST.items()},
           "features": MODEL_FEATURES}, open(os.path.join(MODEL_DIR, "final_model_info.json"), "w"), indent=2)
json.dump({"threshold": THRESHOLD, "fp_cost_eur": FP_COST, "chosen_on": "out-of-fold scores, training period (notebook 04)",
           "model": "XGBoost"}, open(os.path.join(MODEL_DIR, "threshold.json"), "w"), indent=2)
print("Saved model and threshold to", os.path.abspath(MODEL_DIR))
