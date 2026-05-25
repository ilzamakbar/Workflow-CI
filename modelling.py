"""
modelling.py — versi MLProject (dengan argparse)
Digunakan oleh MLProject entry point untuk CI workflow.
"""

import argparse
import os
import json
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── ARGPARSE ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators",      type=int, default=200)
parser.add_argument("--max_depth",         type=int, default=6)
parser.add_argument("--min_samples_split", type=int, default=2)
parser.add_argument("--data_path",         type=str, default="titanic_preprocessing")
args = parser.parse_args()

# ─── MLFLOW ───────────────────────────────────────────────────────────────────
mlflow.set_experiment("Titanic-CI-Workflow")

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
train_df = pd.read_csv(os.path.join(args.data_path, "train.csv"))
test_df  = pd.read_csv(os.path.join(args.data_path, "test.csv"))

X_train = train_df.drop(columns=["survived"])
y_train = train_df["survived"]
X_test  = test_df.drop(columns=["survived"])
y_test  = test_df["survived"]

os.makedirs("artifacts_tmp", exist_ok=True)

# ─── TRAIN ────────────────────────────────────────────────────────────────────
mlflow.sklearn.autolog()

with mlflow.start_run():
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred       = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    acc       = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred)
    roc_auc   = roc_auc_score(y_test, y_pred_proba)

    # Extra artifacts
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_path = "artifacts_tmp/confusion_matrix.png"
    plt.savefig(cm_path); plt.close()
    mlflow.log_artifact(cm_path)

    metric_path = "artifacts_tmp/metrics.json"
    with open(metric_path, "w") as f:
        json.dump({"accuracy": round(acc, 4), "f1": round(f1, 4),
                   "roc_auc": round(roc_auc, 4)}, f, indent=2)
    mlflow.log_artifact(metric_path)

    run_id = mlflow.active_run().info.run_id
    print(f"RUN_ID={run_id}")
    print(f"Accuracy={acc:.4f}  F1={f1:.4f}  ROC-AUC={roc_auc:.4f}")
