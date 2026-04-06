#!/usr/bin/env python3
"""
detect.py - Demo detection loop: simulate real-time anomaly detection
and log confirmed attacks to the local Ethereum blockchain.

Usage:
  python src/detect.py
  python src/detect.py --model rf --samples 200 --delay 0.2
  python src/detect.py --no-blockchain
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import random
import argparse
import numpy as np
import joblib

from src.preprocess import load_and_preprocess
from src.config import MODEL_DIR

# ANSI colour helpers
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# Realistic IP pools
SRC_IPS  = [f"192.168.{random.randint(0,5)}.{i}" for i in range(1, 30)]
DEST_IPS = [f"10.0.{random.randint(0,3)}.{i}" for i in range(1, 20)]


def _load_model(model_key: str):
    paths = {
        "dt":  "decision_tree.pkl",
        "rf":  "random_forest.pkl",
        "if":  "isolation_forest.pkl",
    }
    path = os.path.join(MODEL_DIR, paths[model_key])
    if not os.path.exists(path):
        print(f"[FAIL] Model file not found: {path}")
        print("   Run:  python src/train.py")
        sys.exit(1)
    return joblib.load(path)


def _predict(model, model_key: str, X_sample):
    """Return (prediction_label, confidence_pct)."""
    if model_key == "if":
        raw = model.predict(X_sample)
        label = "Normal" if raw[0] == 1 else "Attack"
        # Isolation Forest: use decision_function as proxy confidence
        score = model.decision_function(X_sample)[0]
        # Normalise score to 0-100: negative = more anomalous
        conf = int(max(0, min(100, 50 - score * 50)))
        return label, conf
    else:
        label = model.predict(X_sample)[0]
        proba = model.predict_proba(X_sample)[0]
        classes = model.classes_
        idx = list(classes).index(label)
        conf = int(proba[idx] * 100)
        return label, conf


def _try_blockchain_connect():
    try:
        from src.blockchain import connect
        connect()
        return True
    except Exception as e:
        return False


def run_demo(model_key="rf", n_samples=100, delay=0.3, use_blockchain=True):
    MODEL_NAMES = {"dt": "Decision Tree", "rf": "Random Forest", "if": "Isolation Forest"}
    model_name = MODEL_NAMES[model_key]

    print(f"\n{'='*60}")
    print(f"  {BOLD}IoT ANOMALY DETECTION - DEMO{RESET}")
    print(f"  Model: {model_name} | Samples: {n_samples} | Delay: {delay}s")
    print(f"{'='*60}\n")

    # Load model
    model = _load_model(model_key)

    # Load test data
    _, X_test, _, y_test, *_ = load_and_preprocess(mode="binary")
    X_test = X_test[:n_samples]
    y_test = y_test[:n_samples]

    # Blockchain setup
    blockchain_ok = False
    if use_blockchain:
        print("[CHAIN] Connecting to Hardhat blockchain node ...")
        blockchain_ok = _try_blockchain_connect()
        if blockchain_ok:
            print("   [OK] Connected\n")
        else:
            print(f"   {YELLOW}[WARN]  Hardhat node not running - blockchain logging disabled{RESET}")
            print("      Start it with:  npx hardhat node")
            print("      Then deploy:    npx hardhat run scripts/deploy.js --network localhost\n")

    # Counters
    total_processed = 0
    attacks_found   = 0
    txs_sent        = 0

    print(f"  {'#':>4}  {'Label':<8}  {'Pred':<8}  {'Conf':>5}  {'Source IP':<16}  Status")
    print(f"  {'─'*4}  {'─'*8}  {'─'*8}  {'─'*5}  {'─'*16}  {'─'*25}")

    for i, (x, true_label) in enumerate(zip(X_test, y_test)):
        X_sample = x.reshape(1, -1)
        pred, conf = _predict(model, model_key, X_sample)

        src_ip  = random.choice(SRC_IPS)
        dest_ip = random.choice(DEST_IPS)
        total_processed += 1

        is_attack = (pred != "Normal")
        colour = RED if is_attack else GREEN
        status = ""

        if is_attack:
            attacks_found += 1
            if blockchain_ok:
                try:
                    from src.blockchain import log_anomaly
                    log_anomaly(src_ip, dest_ip, pred, conf, model_name)
                    txs_sent += 1
                    status = f"[TX]  TX #{txs_sent}"
                except Exception as e:
                    status = f"[WARN]  bc error"
            else:
                status = "[WARN]  no blockchain"

        # Pretty print
        tick = "[ATTACK]" if is_attack else "[NORMAL]"
        print(
            f"  {i+1:>4}  {true_label:<8}  {colour}{pred:<8}{RESET}  "
            f"{conf:>4}%  {src_ip:<16}  {tick} {status}"
        )

        # Running stats every 20 samples
        if (i + 1) % 20 == 0:
            pct = 100 * attacks_found / total_processed
            print(
                f"\n  {CYAN}--- [{i+1}/{n_samples}] "
                f"Normal: {total_processed - attacks_found} | "
                f"Attacks: {attacks_found} ({pct:.1f}%) | "
                f"Tx sent: {txs_sent} ---{RESET}\n"
            )

        time.sleep(delay)

    # Final summary
    print(f"\n{'='*60}")
    print(f"  {BOLD}DETECTION COMPLETE{RESET}")
    print(f"{'='*60}")
    print(f"  Total processed : {total_processed}")
    print(f"  Normal          : {total_processed - attacks_found}")
    print(f"  Attacks detected: {attacks_found} ({100*attacks_found/total_processed:.1f}%)")
    if blockchain_ok:
        print(f"  Blockchain txs  : {txs_sent}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IoT Anomaly Detection Demo")
    parser.add_argument("--model",   choices=["dt", "rf", "if"], default="rf",
                        help="Model to use: dt=DecisionTree, rf=RandomForest, if=IsolationForest")
    parser.add_argument("--samples", type=int, default=100,
                        help="Number of test samples to process")
    parser.add_argument("--delay",   type=float, default=0.3,
                        help="Seconds between samples (default 0.3)")
    parser.add_argument("--no-blockchain", action="store_true",
                        help="Skip blockchain logging (useful for testing)")
    args = parser.parse_args()

    run_demo(
        model_key=args.model,
        n_samples=args.samples,
        delay=args.delay,
        use_blockchain=not args.no_blockchain,
    )
