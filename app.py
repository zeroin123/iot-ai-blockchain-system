#!/usr/bin/env python3
"""
app.py — Streamlit dashboard for the IoT Anomaly Detection system.

Run with:  streamlit run app.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import random
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IoT Anomaly Detection",
    page_icon="🔐",
    layout="wide",
)

st.title("🔐 IoT Anomaly Detection — AI + Blockchain")
st.caption("ITBP 410 | UAEU Spring 2026")

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
MODEL_DIR = "models"
MODEL_OPTIONS = {
    "Random Forest":    "rf",
    "Decision Tree":    "dt",
    "Isolation Forest": "if",
}

@st.cache_resource
def load_model(model_key):
    paths = {"dt": "decision_tree.pkl", "rf": "random_forest.pkl", "if": "isolation_forest.pkl"}
    path = os.path.join(MODEL_DIR, paths[model_key])
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_resource
def load_test_data():
    try:
        from src.preprocess import load_and_preprocess
        _, X_test, _, y_test, *_ = load_and_preprocess(mode="binary")
        return X_test, y_test
    except Exception as e:
        return None, None

@st.cache_data
def load_accuracies():
    path = os.path.join(MODEL_DIR, "accuracies.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data
def load_reports():
    path = os.path.join(MODEL_DIR, "reports.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

def predict_sample(model, model_key, x):
    X = x.reshape(1, -1)
    if model_key == "if":
        raw = model.predict(X)
        label = "Normal" if raw[0] == 1 else "Attack"
        score = model.decision_function(X)[0]
        conf  = int(max(0, min(100, 50 - score * 50)))
    else:
        label = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        idx   = list(model.classes_).index(label)
        conf  = int(proba[idx] * 100)
    return label, conf

SRC_IPS  = [f"192.168.{r}.{i}" for r in range(6) for i in range(1, 10)]
DEST_IPS = [f"10.0.{r}.{i}"   for r in range(4) for i in range(1, 10)]

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")
    selected_model_name = st.selectbox("Model", list(MODEL_OPTIONS.keys()))
    model_key = MODEL_OPTIONS[selected_model_name]
    n_samples = st.slider("Samples to process", 10, 200, 50)
    run_btn   = st.button("▶ Run Detection", use_container_width=True, type="primary")
    st.divider()
    bc_btn    = st.button("⛓ Refresh Blockchain Logs", use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Live Detection", "Model Performance", "Blockchain Logs"])

# =====================================================================
# TAB 1 — Live Detection
# =====================================================================
with tab1:
    st.subheader("Live Anomaly Detection")

    if run_btn:
        model = load_model(model_key)
        if model is None:
            st.error("Model not found. Run `python src/train.py` first.")
        else:
            X_test, y_test = load_test_data()
            if X_test is None:
                st.error("Could not load test data.")
            else:
                X_sub = X_test[:n_samples]
                y_sub = y_test[:n_samples]

                # Counters
                col_n, col_a, col_t = st.columns(3)
                counter_n = col_n.metric("Normal",  0)
                counter_a = col_a.metric("Attacks", 0)
                counter_t = col_t.metric("Total",   0)

                results_placeholder = st.empty()
                rows = []
                normal_count = 0
                attack_count = 0

                # Try blockchain
                bc_available = False
                bc_log_fn = None
                try:
                    from src.blockchain import connect, log_anomaly as _log_anomaly
                    connect()
                    bc_available = True
                    bc_log_fn = _log_anomaly
                except Exception:
                    pass

                for i, (x, true_lbl) in enumerate(zip(X_sub, y_sub)):
                    pred, conf = predict_sample(model, model_key, x)
                    src_ip  = random.choice(SRC_IPS)
                    dest_ip = random.choice(DEST_IPS)
                    is_attack = pred != "Normal"

                    bc_status = ""
                    if is_attack and bc_available and bc_log_fn:
                        try:
                            bc_log_fn(src_ip, dest_ip, pred, conf, selected_model_name)
                            bc_status = "⛓ Logged"
                        except Exception:
                            bc_status = "⚠ BC err"

                    rows.append({
                        "#":          i + 1,
                        "True Label": true_lbl,
                        "Prediction": pred,
                        "Confidence": f"{conf}%",
                        "Source IP":  src_ip,
                        "Dest IP":    dest_ip,
                        "Blockchain": bc_status,
                    })

                    if is_attack:
                        attack_count += 1
                    else:
                        normal_count += 1

                    df_display = pd.DataFrame(rows)

                    def _row_colour(row):
                        colour = "background-color: #ffe0e0" if row["Prediction"] == "Attack" else ""
                        return [colour] * len(row)

                    results_placeholder.dataframe(
                        df_display.style.apply(_row_colour, axis=1),
                        use_container_width=True,
                        hide_index=True,
                    )

                    col_n.metric("Normal",  normal_count)
                    col_a.metric("Attacks", attack_count)
                    col_t.metric("Total",   i + 1)

                    time.sleep(0.05)  # small delay for visual effect in browser

                if bc_available:
                    st.success(f"Detection complete. Attack records logged to blockchain.")
                else:
                    st.info("Detection complete. (Blockchain not connected — start `npx hardhat node` and deploy to enable logging.)")

    else:
        st.info("Select a model and click **Run Detection** to start.")

# =====================================================================
# TAB 2 — Model Performance
# =====================================================================
with tab2:
    st.subheader("Model Performance")

    accuracies = load_accuracies()
    reports    = load_reports()

    if accuracies is None:
        st.warning("No evaluation results found. Run `python src/evaluate.py` first.")
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Accuracy bar chart
        st.markdown("#### Accuracy Comparison")
        acc_img = os.path.join(MODEL_DIR, "accuracy_comparison.png")
        if os.path.exists(acc_img):
            st.image(acc_img, use_column_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 4))
            names = list(accuracies.keys())
            vals  = list(accuracies.values())
            ax.bar(names, vals, color=["#4C72B0", "#55A868", "#C44E52"])
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Accuracy")
            ax.set_title("Model Accuracy Comparison")
            st.pyplot(fig)
            plt.close()

        st.divider()

        # Confusion matrix for selected model
        st.markdown(f"#### Confusion Matrix — {selected_model_name}")
        safe = selected_model_name.lower().replace(" ", "_")
        cm_img = os.path.join(MODEL_DIR, f"cm_{safe}.png")
        if os.path.exists(cm_img):
            st.image(cm_img, use_column_width=False, width=500)
        else:
            st.info("Run `python src/evaluate.py` to generate confusion matrix images.")

        st.divider()

        # Classification report
        st.markdown(f"#### Classification Report — {selected_model_name}")
        if reports and selected_model_name in reports:
            st.code(reports[selected_model_name], language=None)
        else:
            st.info("No saved report found. Run `python src/evaluate.py`.")

        # Accuracy table
        st.divider()
        st.markdown("#### All Models — Accuracy")
        df_acc = pd.DataFrame([
            {"Model": k, "Accuracy": f"{v:.4f}", "Bar": "█" * int(v * 30)}
            for k, v in accuracies.items()
        ])
        st.dataframe(df_acc, hide_index=True, use_container_width=True)

# =====================================================================
# TAB 3 — Blockchain Logs
# =====================================================================
with tab3:
    st.subheader("Blockchain Anomaly Logs")

    def _fetch_logs():
        try:
            from src.blockchain import connect, get_all_anomalies, get_anomaly_count
            connect()
            count = get_anomaly_count()
            records = get_all_anomalies()
            return count, records, None
        except ConnectionError as e:
            return 0, [], str(e)
        except FileNotFoundError as e:
            return 0, [], str(e)
        except Exception as e:
            return 0, [], str(e)

    if bc_btn or True:  # always show on load
        total, records, err = _fetch_logs()

        if err:
            st.warning(
                "Blockchain not available.\n\n"
                "To enable:\n"
                "1. `npx hardhat node`  ← keep open\n"
                "2. `npx hardhat run scripts/deploy.js --network localhost`"
            )
            st.code(str(err), language=None)
        else:
            st.metric("Total anomalies on-chain", total)
            if records:
                import datetime
                df_bc = pd.DataFrame(records)
                df_bc["timestamp"] = df_bc["timestamp"].apply(
                    lambda ts: datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
                )
                df_bc.columns = ["ID", "Timestamp", "Source IP", "Dest IP",
                                  "Attack Type", "Confidence (%)", "Model"]
                st.dataframe(df_bc, hide_index=True, use_container_width=True)
            else:
                st.info("No anomalies logged yet. Run the detection demo first.")
