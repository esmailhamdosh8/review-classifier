from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from .data import load_dataset
from .model import build_candidates


def train(csv_path, out_dir, model_file_name, metrics_file_name, threshold=0.5, test_size=0.2, cv_folds=5, seed=42):
    out_dir = Path(out_dir)
    df = load_dataset(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["is_positive"],
        test_size=test_size, stratify=df["is_positive"], random_state=seed,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_results = {}
    for name, pipeline in build_candidates(seed).items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=("accuracy", "precision", "recall", "f1")
        )
        cv_results[name] = {
            metric: float(np.mean(scores[f"test_{metric}"]))
            for metric in ("accuracy", "precision", "recall", "f1")
        }
    best_name = max(cv_results, key=lambda n: cv_results[n]["accuracy"])

    candidate = build_candidates(seed)[best_name].fit(X_train, y_train)
    proba = candidate.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred, labels=[0, 1]).ravel())
    test_results = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": {
            "true_negative_predicted_negative": tn,
            "true_negative_predicted_positive": fp,
            "true_positive_predicted_negative": fn,
            "true_positive_predicted_positive": tp,
        },
    }

    final = build_candidates(seed)[best_name].fit(df["text"], df["is_positive"])

    metrics = {
        "model": best_name,
        "threshold": threshold,
        "data": {
            "reviews_after_cleaning": int(len(df)),
            "positive_reviews": int(df["is_positive"].sum()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "cross_validation_on_train": cv_results,
        "test": test_results,
        "note": "Test scores come from the model trained on the train part only. "
                "The saved model was retrained on all data, so it has no held-out score. "
                "Precision, recall and F1 are for the positive class.",
    }

    bundle = {
        "pipeline": final,
        "threshold": threshold,
        "model_name": best_name,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / model_file_name)
    (out_dir / metrics_file_name).write_text(json.dumps(metrics, indent=2))


def main(argv) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model-file-name", type=str, required=True)
    parser.add_argument("--metrics-file-name", required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args(argv)
    train(args.csv, args.out_dir, args.model_file_name, args.metrics_file_name, args.threshold, args.test_size, args.cv_folds, args.seed)
