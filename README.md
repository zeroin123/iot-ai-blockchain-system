# IoT Anomaly Detection — AI + Blockchain

A working demo of an IoT network traffic anomaly detection system that uses machine learning (Decision Tree, Random Forest, Isolation Forest) to classify network intrusions and logs all confirmed anomalies immutably to a local Ethereum blockchain via a Solidity smart contract.

---

## Team Members

| Name | Role |
|------|------|
| Khalifa Alkaabi | ML Pipeline |
| Khalifa Alkarbi | Blockchain Integration |
| Hamad Alrashdi | Smart Contract |
| Rashed Alkaabi | Dashboard |
| Saif Alkaabi | Data & Preprocessing |
| Sheikh Hori | Testing & Documentation |

**Course:** ITBP 410 — Blockchain and IoT Security
**University:** UAE University (UAEU) — Spring 2026

---

## Architecture

```
 ┌─────────────────────────────────────────────────────────────┐
 │                     IoT Network Traffic                     │
 │           (NSL-KDD dataset or synthetic fallback)           │
 └──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                   AI Detection Engine                       │
 │   Decision Tree  ·  Random Forest  ·  Isolation Forest      │
 │              (scikit-learn, Python)                         │
 └──────────────────────────┬──────────────────────────────────┘
                            │  Attack detected?
                            ▼
 ┌─────────────────────────────────────────────────────────────┐
 │              Local Ethereum Blockchain                      │
 │          (Hardhat Network — no external testnet)            │
 │          AnomalyLog.sol  ·  Web3.py / ethers.js             │
 └──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
 ┌─────────────────────────────────────────────────────────────┐
 │               Streamlit Dashboard (app.py)                  │
 │   Live Detection  ·  Model Performance  ·  Blockchain Logs  │
 └─────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

- **Python 3.9+**
- **Node.js 18+** — download from https://nodejs.org

---

## Installation

```bash
# 1. Python dependencies
pip install -r requirements.txt

# 2. Node / Hardhat dependencies
npm install
```

---

## Dataset Setup

### Option A — NSL-KDD (real dataset, recommended)

1. Go to: https://www.unb.ca/cic/datasets/nsl.html
2. Download `KDDTrain+.txt` and `KDDTest+.txt`
3. Place them in the `data/` folder:
   ```
   data/KDDTrain+.txt
   data/KDDTest+.txt
   ```

### Option B — Synthetic data (no download needed)

If the files above are not present, `preprocess.py` automatically generates a realistic 10,000-sample synthetic IoT dataset. The demo works immediately with no manual setup.

---

## Quick Start

Run these commands in order (each in its own terminal where noted):

```bash
# Step 1 — Compile the smart contract
npx hardhat compile

# Step 2 — Start local blockchain (KEEP THIS TERMINAL OPEN)
npx hardhat node

# Step 3 — Deploy contract (new terminal)
npx hardhat run scripts/deploy.js --network localhost

# Step 4 — Train ML models
python src/train.py

# Step 5 — Evaluate models (optional but generates charts)
python src/evaluate.py

# Step 6 — Run detection demo
python src/detect.py --samples 50

# Step 7 — Launch dashboard
streamlit run app.py
```

---

## Usage

| Script | Description |
|--------|-------------|
| `python setup_check.py` | Verify all dependencies are installed |
| `python src/preprocess.py` | Test data loading / synthetic fallback |
| `python src/train.py` | Train all 3 models, save to `models/` |
| `python src/evaluate.py` | Print reports + save comparison charts |
| `python src/detect.py` | Real-time detection demo with blockchain logging |
| `python src/blockchain.py` | Quick blockchain connectivity test |
| `streamlit run app.py` | Launch the web dashboard |
| `npx hardhat test` | Run smart contract unit tests |

### detect.py arguments

```
--model    dt / rf / if   Model to use (default: rf)
--samples  N              Number of samples to process (default: 100)
--delay    S              Seconds between samples (default: 0.3)
--no-blockchain           Skip blockchain logging
```

Example:
```bash
python src/detect.py --model dt --samples 200 --delay 0.1 --no-blockchain
```

---

## Project Structure

```
iot-anomaly-detection/
├── README.md
├── requirements.txt           # Python dependencies
├── package.json               # Node/Hardhat dependencies
├── hardhat.config.js          # Hardhat configuration
├── setup_check.py             # Verify setup
├── app.py                     # Streamlit dashboard
│
├── contracts/
│   └── AnomalyLog.sol         # Solidity smart contract
│
├── scripts/
│   └── deploy.js              # Hardhat deployment script
│
├── test/
│   └── AnomalyLog.test.js     # Smart contract tests (Mocha/Chai)
│
├── data/
│   ├── KDDTrain+.txt          # (place NSL-KDD files here)
│   └── KDDTest+.txt
│
├── models/                    # Trained models (created by train.py)
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── isolation_forest.pkl
│   ├── scaler.pkl
│   └── *.png                  # Evaluation charts
│
├── notebooks/
│   └── exploration.ipynb      # EDA and model training notebook
│
└── src/
    ├── config.py              # Shared constants
    ├── preprocess.py          # Data loading, cleaning, feature engineering
    ├── train.py               # Train all 3 models
    ├── evaluate.py            # Load models, print reports, save charts
    ├── blockchain.py          # Web3 / contract interaction helpers
    └── detect.py              # Real-time detection + blockchain logging loop
```

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| **scikit-learn** | Machine learning (DT, RF, Isolation Forest) |
| **pandas / numpy** | Data manipulation and preprocessing |
| **Hardhat** | Local Ethereum development environment and testing framework |
| **Solidity 0.8.24** | Smart contract for immutable anomaly logging |
| **Web3.py** | Python–Ethereum bridge for sending/reading transactions |
| **ethers.js** | JavaScript–Ethereum library (used by Hardhat tests) |
| **Streamlit** | Web dashboard for live demo |
| **NSL-KDD** | Network intrusion detection benchmark dataset |
| **joblib** | Model serialisation |
| **matplotlib / seaborn** | Evaluation visualisations |

---

## How the Blockchain Logging Works

1. The Hardhat node runs a local EVM blockchain on `localhost:8545`
2. `AnomalyLog.sol` stores anomaly records (IP addresses, attack type, confidence, model name) permanently on-chain
3. When an attack is detected, `blockchain.py` calls `logAnomaly()` via a signed transaction using Hardhat's pre-funded test account #0
4. Each log emits an `AnomalyDetected` event and increments the on-chain counter
5. The dashboard reads all records back via `getRecentAnomalies()`

The blockchain provides **tamper-proof audit logging** — once written, records cannot be altered.
