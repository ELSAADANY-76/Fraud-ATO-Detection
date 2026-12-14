"""Shared helpers for Phase 2 of the Fraud & ATO detection project.

Every notebook and the scoring API import from here, so the data
preparation, the features and the business cost are defined once.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
TARGET = "Class"

# Business cost assumptions (same as Phase 1, docs/Business_Cost_Matrix.md)
FP_COST = 10.0  # EUR: cost of blocking one honest customer (review + friction)
# A missed fraud costs its own transaction amount (Amount column, EUR).

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
# Phase 2: raw Time is dropped (its test values lie outside the training
# range). We keep only the hour of day, which repeats every day.
MODEL_FEATURES = PCA_FEATURES + ["Amount", "Hour"]

# Where trained models are kept. On Colab we use Google Drive so the model from
# notebook 03 is still there when notebooks 04/05 run in a new session.
_DRIVE = "/content/drive/MyDrive/Fraud-ATO-Detection./models"
MODEL_DIR = os.environ.get("MODEL_DIR") or (_DRIVE if os.path.isdir("/content/drive/MyDrive") else "models")

CANDIDATE_PATHS = [
    os.environ.get("CREDITCARD_CSV", ""),
    "/content/drive/MyDrive/Fraud-ATO-Detection./data/creditcard.csv",
    "/content/drive/MyDrive/Fraud-ATO-Detection/data/creditcard.csv",
    "/content/drive/MyDrive/Fraud-ATO-Detection./creditcard.csv",
    "/content/drive/MyDrive/Fraud-ATO-Detection/creditcard.csv",
    "data/raw/creditcard.csv",
    "../data/raw/creditcard.csv",
]


def find_csv() -> str:
    for p in CANDIDATE_PATHS:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(
        "creditcard.csv not found. Put it in MyDrive/Fraud-ATO-Detection./data/ "
        "or set the CREDITCARD_CSV environment variable."
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Hour (0-23) from Time. Works on a single transaction too."""
    out = df.copy()
    out["Hour"] = (out["Time"] // 3600) % 24
    return out


def load_and_split(path: str | None = None, test_size: float = 0.20):
    """Phase 1 preparation, unchanged: drop exact duplicates, sort by Time,
    chronological 80/20 split. Returns train and test DataFrames that still
    hold Time and Class (needed for the leakage check and the drift test)."""
    df = pd.read_csv(path or find_csv())
    df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)
    df = add_features(df)
    split = int(len(df) * (1 - test_size))
    return df.iloc[:split].copy(), df.iloc[split:].copy()


def xy(frame: pd.DataFrame):
    return frame[MODEL_FEATURES], frame[TARGET]


def make_preprocessor() -> ColumnTransformer:
    """Scale Amount (log first: it is heavily skewed). V1-V28 are already
    scaled by PCA and Hour is left as is; trees do not need scaling."""
    amount = [
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ]
    from sklearn.pipeline import Pipeline

    return ColumnTransformer(
        [("amount", Pipeline(amount), ["Amount"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


# ----------------------------------------------------------------- business cost
def business_cost(y_true, y_pred, amount, fp_cost: float = FP_COST) -> dict:
    """Money view of a set of decisions.

    missed  = sum of Amount of fraud we let through (FN)
    caught  = sum of Amount of fraud we blocked (TP) = loss avoided
    fp_cost = number of honest customers blocked x FP_COST
    total_cost = missed + fp_cost      (what the bank still pays)
    net_saving = caught - fp_cost      (vs having no model at all)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    amount = np.asarray(amount, dtype=float)
    fn = (y_true == 1) & (y_pred == 0)
    tp = (y_true == 1) & (y_pred == 1)
    fp = (y_true == 0) & (y_pred == 1)
    missed = amount[fn].sum()
    caught = amount[tp].sum()
    fpc = fp.sum() * fp_cost
    return {
        "TP": int(tp.sum()),
        "FP": int(fp.sum()),
        "FN": int(fn.sum()),
        "fraud_caught_eur": round(caught, 2),
        "fraud_missed_eur": round(missed, 2),
        "false_decline_eur": round(fpc, 2),
        "total_cost_eur": round(missed + fpc, 2),
        "net_saving_eur": round(caught - fpc, 2),
    }


def best_threshold(y_true, scores, amount, fp_cost: float = FP_COST, grid=None):
    """Threshold that minimises total cost (missed fraud + false declines)."""
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), grid or []]))
    rows = []
    for t in grid:
        c = business_cost(y_true, scores >= t, amount, fp_cost)
        rows.append({"threshold": round(float(t), 3), **c})
    table = pd.DataFrame(rows)
    best = table.loc[table["total_cost_eur"].idxmin()]
    return float(best["threshold"]), table
