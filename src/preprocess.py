#!/usr/bin/env python3
"""
preprocess.py - Data loading, cleaning, and feature engineering.

Tries to load NSL-KDD from data/KDDTrain+.txt and data/KDDTest+.txt.
Falls back to synthetic data if files are not present.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

from src.config import NSL_KDD_COLUMNS, CATEGORICAL_COLS, ATTACK_CATEGORY_MAP, DATA_DIR


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def generate_synthetic_data(n_samples=10000, random_state=42):
    """
    Generate a realistic synthetic IoT network traffic dataset with known
    class-discriminating feature distributions.
    """
    rng = np.random.default_rng(random_state)

    # Class proportions
    class_counts = {
        "Normal": int(n_samples * 0.70),
        "DDoS":   int(n_samples * 0.12),
        "Probe":  int(n_samples * 0.08),
        "R2L":    int(n_samples * 0.05),
        "U2R":    int(n_samples * 0.05),
    }
    # Fix rounding
    class_counts["Normal"] += n_samples - sum(class_counts.values())

    rows = []
    for label, count in class_counts.items():
        if label == "Normal":
            duration      = rng.exponential(5,  count)
            src_bytes     = rng.normal(500,  200, count).clip(0)
            dst_bytes     = rng.normal(1000, 400, count).clip(0)
            count_f       = rng.integers(1, 15,  count)
            srv_count     = rng.integers(1, 10,  count)
            dst_host_count     = rng.integers(1, 50, count)
            dst_host_srv_count = rng.integers(1, 30, count)
            protocol = rng.choice(["TCP", "UDP", "ICMP"], count, p=[0.6, 0.3, 0.1])
            flag     = rng.choice(["SF", "S0", "REJ", "RSTO"], count, p=[0.85, 0.05, 0.05, 0.05])

        elif label == "DDoS":
            duration      = rng.exponential(0.5, count)
            src_bytes     = rng.normal(5000, 1500, count).clip(0)  # high
            dst_bytes     = rng.normal(200,  100,  count).clip(0)
            count_f       = rng.integers(200, 512, count)           # very high
            srv_count     = rng.integers(200, 512, count)
            dst_host_count     = rng.integers(200, 256, count)
            dst_host_srv_count = rng.integers(200, 256, count)
            protocol = rng.choice(["TCP", "UDP", "ICMP"], count, p=[0.2, 0.5, 0.3])
            flag     = rng.choice(["SF", "S0", "REJ", "RSTO"], count, p=[0.1, 0.6, 0.2, 0.1])

        elif label == "Probe":
            duration      = rng.exponential(1,   count)
            src_bytes     = rng.normal(200,  80,  count).clip(0)
            dst_bytes     = rng.normal(100,  50,  count).clip(0)
            count_f       = rng.integers(1,  30,  count)
            srv_count     = rng.integers(1,  30,  count)
            dst_host_count     = rng.integers(200, 256, count)      # high - scanning
            dst_host_srv_count = rng.integers(1,   30,  count)
            protocol = rng.choice(["TCP", "UDP", "ICMP"], count, p=[0.4, 0.2, 0.4])
            flag     = rng.choice(["SF", "S0", "REJ", "RSTO"], count, p=[0.3, 0.4, 0.2, 0.1])

        elif label == "R2L":
            duration      = rng.exponential(20,  count)
            src_bytes     = rng.normal(1500, 600, count).clip(0)
            dst_bytes     = rng.normal(3000, 800, count).clip(0)
            count_f       = rng.integers(1,  20,  count)
            srv_count     = rng.integers(1,  10,  count)
            dst_host_count     = rng.integers(1,  40,  count)
            dst_host_srv_count = rng.integers(1,  20,  count)
            protocol = rng.choice(["TCP", "UDP", "ICMP"], count, p=[0.8, 0.15, 0.05])
            flag     = rng.choice(["SF", "S0", "REJ", "RSTO"], count, p=[0.6, 0.1, 0.2, 0.1])

        else:  # U2R
            duration      = rng.exponential(50,   count)
            src_bytes     = rng.normal(2000,  700, count).clip(0)
            dst_bytes     = rng.normal(5000, 1500, count).clip(0)
            count_f       = rng.integers(1,   10,  count)
            srv_count     = rng.integers(1,   10,  count)
            dst_host_count     = rng.integers(1, 30, count)
            dst_host_srv_count = rng.integers(1, 20, count)
            protocol = rng.choice(["TCP", "UDP", "ICMP"], count, p=[0.9, 0.05, 0.05])
            flag     = rng.choice(["SF", "S0", "REJ", "RSTO"], count, p=[0.5, 0.1, 0.3, 0.1])

        for i in range(count):
            rows.append({
                "duration": duration[i],
                "protocol_type": protocol[i],
                "flag": flag[i],
                "src_bytes": src_bytes[i],
                "dst_bytes": dst_bytes[i],
                "count": count_f[i],
                "srv_count": srv_count[i],
                "dst_host_count": dst_host_count[i],
                "dst_host_srv_count": dst_host_srv_count[i],
                "label": label,
            })

    df = pd.DataFrame(rows).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Real NSL-KDD loader
# ---------------------------------------------------------------------------

def _load_nsl_kdd():
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path  = os.path.join(DATA_DIR, "KDDTest+.txt")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        return None, None

    train_df = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    test_df  = pd.read_csv(test_path,  header=None, names=NSL_KDD_COLUMNS)

    # Drop difficulty column
    train_df.drop(columns=["difficulty"], inplace=True)
    test_df.drop(columns=["difficulty"],  inplace=True)

    return train_df, test_df


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def load_and_preprocess(mode="binary"):
    """
    Load and preprocess dataset.

    Parameters
    ----------
    mode : "binary"     -> Normal vs Attack
           "multiclass" -> Normal / DoS / Probe / R2L / U2R

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler, label_encoders
    """
    print("=" * 55)
    print("  PREPROCESSING DATA")
    print("=" * 55)

    # --- Load data ---
    train_df, test_df = _load_nsl_kdd()
    using_synthetic = False

    if train_df is None:
        print("[WARN]  NSL-KDD files not found in data/")
        print("   Falling back to synthetic data (10,000 samples)")
        print("   To use real data: place KDDTrain+.txt and KDDTest+.txt in data/")
        raw_df = generate_synthetic_data(n_samples=10000)
        train_df, test_df = train_test_split(raw_df, test_size=0.2, random_state=42,
                                              stratify=raw_df["label"])
        using_synthetic = True
    else:
        print("[OK] Loaded NSL-KDD dataset")
        print(f"   Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")

    # --- Ensure label column exists and is lowercase ---
    for df in [train_df, test_df]:
        df["label"] = df["label"].str.lower() if df["label"].dtype == object else df["label"]

    # --- Map labels ---
    if mode == "binary":
        def _binary_label(lbl):
            return "Normal" if lbl in ("normal", "Normal") else "Attack"
        train_df["label"] = train_df["label"].apply(_binary_label)
        test_df["label"]  = test_df["label"].apply(_binary_label)

    elif mode == "multiclass":
        def _multi_label(lbl):
            lbl_lower = lbl.lower()
            if lbl_lower == "normal":
                return "Normal"
            # For synthetic data already categorised
            if lbl in ("DDoS", "Probe", "R2L", "U2R", "DoS"):
                return lbl
            return ATTACK_CATEGORY_MAP.get(lbl_lower, "Other")
        train_df["label"] = train_df["label"].apply(_multi_label)
        test_df["label"]  = test_df["label"].apply(_multi_label)

    # --- Feature / label split ---
    feature_cols = [c for c in train_df.columns if c != "label"]
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in feature_cols]

    # --- Label-encode categorical features ---
    label_encoders = {}
    for col in cat_cols_present:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
        le.fit(combined)
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col]  = le.transform(test_df[col].astype(str))
        label_encoders[col] = le

    # --- X / y ---
    X_train = train_df[feature_cols].values.astype(float)
    X_test  = test_df[feature_cols].values.astype(float)
    y_train = train_df["label"].values
    y_test  = test_df["label"].values

    # --- Scale ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"\n[OK] Preprocessing complete ({mode} mode)")
    print(f"   X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"   Classes: {sorted(set(y_train))}")
    for cls in sorted(set(y_train)):
        n = (y_train == cls).sum()
        print(f"     {cls}: {n:,} ({100*n/len(y_train):.1f}%)")
    print()

    return X_train, X_test, y_train, y_test, scaler, label_encoders, feature_cols


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, le, features = load_and_preprocess("binary")
    print(f"Feature columns: {features}")
