#!/usr/bin/env python3
"""
train.py - Train Decision Tree, Random Forest, and Isolation Forest models.
Saves all models to models/ directory.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score

from src.preprocess import load_and_preprocess
from src.config import MODEL_DIR


def train_all():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 55)
    print("  IoT ANOMALY DETECTION - MODEL TRAINING")
    print("=" * 55)

    # Load data (binary mode)
    X_train, X_test, y_train, y_test, scaler, label_encoders, feature_cols = \
        load_and_preprocess(mode="binary")

    results = {}

    # -------------------------------------------------------------------
    # 1. Decision Tree
    # -------------------------------------------------------------------
    print("[DT] Training Decision Tree ...")
    t0 = time.time()
    dt = DecisionTreeClassifier(max_depth=20, min_samples_split=5, random_state=42)
    dt.fit(X_train, y_train)
    dt_time = time.time() - t0

    dt_acc = accuracy_score(y_test, dt.predict(X_test))
    results["Decision Tree"] = dt_acc
    print(f"   Done in {dt_time:.2f}s  |  Test accuracy: {dt_acc:.4f}")

    # -------------------------------------------------------------------
    # 2. Random Forest
    # -------------------------------------------------------------------
    print("[RF] Training Random Forest ...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_time = time.time() - t0

    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    results["Random Forest"] = rf_acc
    print(f"   Done in {rf_time:.2f}s  |  Test accuracy: {rf_acc:.4f}")

    # -------------------------------------------------------------------
    # 3. Isolation Forest  (unsupervised - train on features only)
    # -------------------------------------------------------------------
    print("[IF] Training Isolation Forest ...")
    t0 = time.time()
    iso = IsolationForest(n_estimators=100, contamination=0.3, random_state=42)
    iso.fit(X_train)          # no labels
    iso_time = time.time() - t0

    # Map predictions: 1 -> Normal, -1 -> Attack
    iso_raw = iso.predict(X_test)
    iso_pred = np.where(iso_raw == 1, "Normal", "Attack")
    iso_acc = accuracy_score(y_test, iso_pred)
    results["Isolation Forest"] = iso_acc
    print(f"   Done in {iso_time:.2f}s  |  Test accuracy: {iso_acc:.4f}")

    # -------------------------------------------------------------------
    # Save models
    # -------------------------------------------------------------------
    print("\n[SAVE] Saving models ...")
    joblib.dump(dt,             os.path.join(MODEL_DIR, "decision_tree.pkl"))
    joblib.dump(rf,             os.path.join(MODEL_DIR, "random_forest.pkl"))
    joblib.dump(iso,            os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(scaler,         os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    joblib.dump(feature_cols,   os.path.join(MODEL_DIR, "feature_cols.pkl"))

    print(f"   Saved to {MODEL_DIR}/")

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("  TRAINING SUMMARY")
    print("=" * 55)
    for name, acc in results.items():
        bar = "#" * int(acc * 30)
        print(f"  {name:<20}  {acc:.4f}  {bar}")
    print("=" * 55)

    return results


if __name__ == "__main__":
    train_all()
