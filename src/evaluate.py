#!/usr/bin/env python3
"""
evaluate.py - Load saved models, print classification reports and confusion matrices,
generate comparison plots.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

from src.preprocess import load_and_preprocess
from src.config import MODEL_DIR


def _iso_predict(iso, X):
    raw = iso.predict(X)
    return np.where(raw == 1, "Normal", "Attack")


def load_models():
    dt  = joblib.load(os.path.join(MODEL_DIR, "decision_tree.pkl"))
    rf  = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    iso = joblib.load(os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    return {"Decision Tree": dt, "Random Forest": rf, "Isolation Forest": iso}, scaler


def evaluate_all():
    print("=" * 60)
    print("  IoT ANOMALY DETECTION - MODEL EVALUATION")
    print("=" * 60)

    models, _ = load_models()
    X_train, X_test, y_train, y_test, scaler, le, feature_cols = \
        load_and_preprocess(mode="binary")

    accuracies = {}
    conf_matrices = {}
    reports = {}

    for name, model in models.items():
        print(f"\n{'-'*60}")
        print(f"  Model: {name}")
        print(f"{'-'*60}")

        if name == "Isolation Forest":
            y_pred = _iso_predict(model, X_test)
        else:
            y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        accuracies[name] = acc
        conf_matrices[name] = confusion_matrix(y_test, y_pred)
        reports[name] = classification_report(y_test, y_pred)

        print(f"\n  Accuracy: {acc:.4f}")
        print(f"\n  Classification Report:\n")
        print(reports[name])

        # Print confusion matrix as table
        cm = conf_matrices[name]
        labels = sorted(set(y_test))
        print("  Confusion Matrix:")
        header = "          " + "  ".join(f"{l:>8}" for l in labels)
        print(header)
        for i, row_lbl in enumerate(labels):
            row = "  ".join(f"{cm[i, j]:>8}" for j in range(len(labels)))
            print(f"  {row_lbl:>8}  {row}")

    # -------------------------------------------------------------------
    # Save plots
    # -------------------------------------------------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Accuracy comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(accuracies.keys())
    vals  = list(accuracies.values())
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Accuracy Comparison - IoT Anomaly Detection", fontsize=13)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "accuracy_comparison.png"), dpi=120)
    plt.close()
    print(f"\n[CHART] Saved: {MODEL_DIR}/accuracy_comparison.png")

    # 2. Confusion matrix heatmaps
    labels_all = sorted(set(y_test))
    for name, cm in conf_matrices.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels_all, yticklabels=labels_all, ax=ax)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual",    fontsize=11)
        ax.set_title(f"Confusion Matrix - {name}", fontsize=12)
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        out_path = os.path.join(MODEL_DIR, f"cm_{safe_name}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"[CHART] Saved: {out_path}")

    # Save accuracy dict for dashboard
    joblib.dump(accuracies, os.path.join(MODEL_DIR, "accuracies.pkl"))
    joblib.dump(reports,    os.path.join(MODEL_DIR, "reports.pkl"))

    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETE")
    print("=" * 60)

    return accuracies


if __name__ == "__main__":
    evaluate_all()
