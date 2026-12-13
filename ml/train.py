"""
End-to-end training & evaluation pipeline following Steps 1-8 of the BAI503 ML Report.
Trains TabTransformer + Baseline models (Logistic Regression, Random Forest, XGBoost)
and saves trained artifacts and evaluation metrics to artifacts/.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.dataset import (
    CATEGORICAL_COLS,
    NUMERICAL_COLS,
    TabularPreprocessor,
    engineer_features,
    generate_synthetic_transactions,
    split_dataset,
)
from ml.tabtransformer import TabTransformerModel

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresh[best_idx], 0.15, 0.85))


def sample_curve(x: np.ndarray, y: np.ndarray, n_points: int = 40) -> list[dict]:
    if len(x) <= n_points:
        idxs = np.arange(len(x))
    else:
        idxs = np.linspace(0, len(x) - 1, n_points, dtype=int)
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idxs]


def run_training() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1 & 2: Data Collection & Inspection
    df = generate_synthetic_transactions(n_samples=12000, seed=42)
    n_total = len(df)
    n_fraud = int(df["is_fraud"].sum())
    n_genuine = n_total - n_fraud

    # Step 3: Preprocessing & Stratified Split
    train_df, val_df, test_df = split_dataset(df, seed=42)
    preprocessor = TabularPreprocessor().fit(train_df)

    x_cat_train, x_num_train = preprocessor.transform(train_df)
    x_cat_val, x_num_val = preprocessor.transform(val_df)
    x_cat_test, x_num_test = preprocessor.transform(test_df)

    y_train = train_df["is_fraud"].values
    y_val = val_df["is_fraud"].values
    y_test = test_df["is_fraud"].values

    # Step 5 & 6: TabTransformer Training
    tab_model = TabTransformerModel(
        cat_cardinalities=preprocessor.get_cardinalities(),
        num_continuous=x_num_train.shape[1],
        d_embed=16,
        num_blocks=3,
        num_heads=4,
        mlp_hidden=(64, 32),
        seed=42,
    )
    history = tab_model.fit(
        x_cat_train,
        x_num_train,
        y_train,
        x_cat_val,
        x_num_val,
        y_val,
        epochs=28,
        batch_size=256,
        lr=3e-3,
        patience=7,
        seed=42,
    )

    tab_val_probs = tab_model.predict_proba(x_cat_val, x_num_val)
    tab_best_thresh = find_best_threshold(y_val, tab_val_probs)
    tab_test_probs = tab_model.predict_proba(x_cat_test, x_num_test)

    # Baseline Models (Report Section 4 & 7)
    train_fe = engineer_features(train_df)
    val_fe = engineer_features(val_df)
    test_fe = engineer_features(test_df)

    baseline_pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERICAL_COLS),
        ]
    )

    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    pos_ratio = n_neg / n_pos

    baselines = {
        "Logistic Regression": Pipeline(
            [
                ("pre", baseline_pre),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", baseline_pre),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=10,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("pre", baseline_pre),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=160,
                        max_depth=5,
                        learning_rate=0.08,
                        scale_pos_weight=pos_ratio,
                        eval_metric="aucpr",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    model_results = {}
    roc_curves = {}
    pr_curves = {}

    # Evaluate TabTransformer
    model_results["TabTransformer"] = compute_metrics(y_test, tab_test_probs, tab_best_thresh)
    fpr, tpr, _ = roc_curve(y_test, tab_test_probs)
    roc_curves["TabTransformer"] = sample_curve(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_test, tab_test_probs)
    pr_curves["TabTransformer"] = sample_curve(rec[::-1], prec[::-1])

    # Fit & evaluate baselines
    test_probs_all = {"TabTransformer": tab_test_probs}
    for name, pipe in baselines.items():
        pipe.fit(train_fe[feature_cols], y_train)
        val_p = pipe.predict_proba(val_fe[feature_cols])[:, 1]
        best_t = find_best_threshold(y_val, val_p)
        test_p = pipe.predict_proba(test_fe[feature_cols])[:, 1]
        test_probs_all[name] = test_p
        model_results[name] = compute_metrics(y_test, test_p, best_t)

        f, t, _ = roc_curve(y_test, test_p)
        roc_curves[name] = sample_curve(f, t)
        p, r, _ = precision_recall_curve(y_test, test_p)
        pr_curves[name] = sample_curve(r[::-1], p[::-1])

    # Dataset breakdown for Overview charts
    by_channel = (
        df.groupby("transaction_channel")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .reset_index()
    )
    by_channel["fraud_rate"] = (by_channel["fraud"] / by_channel["total"] * 100).round(2)

    by_merchant = (
        df.groupby("merchant_category")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .reset_index()
        .sort_values("fraud_rate" if "fraud_rate" in [] else "fraud", ascending=False)
    )
    by_merchant["fraud_rate"] = (by_merchant["fraud"] / by_merchant["total"] * 100).round(2)
    by_merchant = by_merchant.sort_values("fraud_rate", ascending=False)

    # Save test set with TabTransformer probabilities for Alert Prioritisation Queue & Live Threshold Tuning
    test_export = test_df.copy()
    test_export["tabtransformer_prob"] = np.round(tab_test_probs, 5)
    test_export.to_csv(ARTIFACTS_DIR / "test_transactions.csv", index=False)

    # Save models
    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.pkl")
    joblib.dump(tab_model, ARTIFACTS_DIR / "tabtransformer.pkl")
    joblib.dump(baselines, ARTIFACTS_DIR / "baselines.pkl")

    report_payload = {
        "dataset_summary": {
            "total_transactions": n_total,
            "fraud_count": n_fraud,
            "genuine_count": n_genuine,
            "fraud_rate_pct": round(n_fraud / n_total * 100, 2),
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "categorical_features": CATEGORICAL_COLS,
            "numerical_features": NUMERICAL_COLS,
        },
        "architecture": {
            "d_embed": tab_model.d_embed,
            "num_blocks": tab_model.num_blocks,
            "num_heads": tab_model.num_heads,
            "mlp_hidden": list(tab_model.mlp_hidden),
            "cardinalities": preprocessor.get_cardinalities(),
            "optimal_threshold": round(tab_best_thresh, 3),
        },
        "training_history": history,
        "model_comparison": model_results,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "channel_breakdown": by_channel.to_dict(orient="records"),
        "merchant_breakdown": by_merchant.to_dict(orient="records"),
    }

    with open(ARTIFACTS_DIR / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print("Training complete! Model Comparison (Test Set):")
    for m_name, m_vals in model_results.items():
        print(
            f"  {m_name:20s} | PR-AUC: {m_vals['pr_auc']:.4f} | ROC-AUC: {m_vals['roc_auc']:.4f} "
            f"| F1: {m_vals['f1_score']:.4f} | Prec: {m_vals['precision']:.4f} | Rec: {m_vals['recall']:.4f}"
        )
    return report_payload


if __name__ == "__main__":
    run_training()
