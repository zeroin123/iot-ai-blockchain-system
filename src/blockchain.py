#!/usr/bin/env python3
"""
blockchain.py - Web3 connection and AnomalyLog contract interaction helpers.

Requires:
  - Hardhat node running:  npx hardhat node
  - Contract deployed:     npx hardhat run scripts/deploy.js --network localhost
  - deployed_address.txt   (written by deploy.js)
  - artifacts/contracts/AnomalyLog.sol/AnomalyLog.json  (written by npx hardhat compile)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from src.config import (
    HARDHAT_URL, CONTRACT_ADDRESS_FILE, ARTIFACT_PATH,
    HARDHAT_DEFAULT_ACCOUNT, HARDHAT_DEFAULT_PRIVATE_KEY
)

# --- Module-level state ---
_w3       = None
_contract = None


def _load_abi():
    if not os.path.exists(ARTIFACT_PATH):
        raise FileNotFoundError(
            f"Contract ABI not found at {ARTIFACT_PATH}\n"
            "Run:  npx hardhat compile"
        )
    with open(ARTIFACT_PATH) as f:
        artifact = json.load(f)
    return artifact["abi"]


def _load_address():
    if not os.path.exists(CONTRACT_ADDRESS_FILE):
        raise FileNotFoundError(
            f"Contract address file not found: {CONTRACT_ADDRESS_FILE}\n"
            "Run:  npx hardhat run scripts/deploy.js --network localhost"
        )
    with open(CONTRACT_ADDRESS_FILE) as f:
        return f.read().strip()


def connect(provider_url=HARDHAT_URL):
    """
    Connect to the Hardhat local blockchain.
    Returns (web3_instance, contract_instance).
    Raises ConnectionError with a helpful message if the node is not running.
    """
    global _w3, _contract

    try:
        from web3 import Web3
        w3 = Web3(Web3.HTTPProvider(provider_url, request_kwargs={"timeout": 5}))
        if not w3.is_connected():
            raise ConnectionError()
    except Exception:
        raise ConnectionError(
            f"Cannot connect to Hardhat node at {provider_url}\n"
            "Start it with:  npx hardhat node\n"
            "(Keep that terminal open, then re-run this command)"
        )

    abi     = _load_abi()
    address = _load_address()

    contract = w3.eth.contract(
        address=Web3.to_checksum_address(address),
        abi=abi
    )

    _w3       = w3
    _contract = contract
    return w3, contract


def _ensure_connected():
    global _w3, _contract
    if _w3 is None or _contract is None:
        connect()


def log_anomaly(source_ip: str, dest_ip: str, attack_type: str,
                confidence: int, model_name: str):
    """
    Send a transaction to log an anomaly on-chain.
    Returns the transaction receipt.
    """
    _ensure_connected()
    from web3 import Web3

    tx = _contract.functions.logAnomaly(
        source_ip, dest_ip, attack_type, int(confidence), model_name
    ).build_transaction({
        "from":  HARDHAT_DEFAULT_ACCOUNT,
        "nonce": _w3.eth.get_transaction_count(HARDHAT_DEFAULT_ACCOUNT),
        "gas":   300_000,
        "gasPrice": _w3.eth.gas_price,
    })

    signed  = _w3.eth.account.sign_transaction(tx, private_key=HARDHAT_DEFAULT_PRIVATE_KEY)
    tx_hash = _w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = _w3.eth.wait_for_transaction_receipt(tx_hash)
    return receipt


def get_anomaly(anomaly_id: int) -> dict:
    """Read a single anomaly record from the blockchain."""
    _ensure_connected()
    record = _contract.functions.getAnomaly(anomaly_id).call()
    return _record_to_dict(record)


def get_anomaly_count() -> int:
    """Get total number of logged anomalies."""
    _ensure_connected()
    return _contract.functions.getAnomalyCount().call()


def get_recent_anomalies(count: int = 10) -> list:
    """Get the most recent N anomaly records."""
    _ensure_connected()
    records = _contract.functions.getRecentAnomalies(count).call()
    return [_record_to_dict(r) for r in records]


def get_all_anomalies() -> list:
    """Get all logged anomalies (for dashboard display)."""
    _ensure_connected()
    total = get_anomaly_count()
    if total == 0:
        return []
    return get_recent_anomalies(min(total, 50))


def _record_to_dict(record) -> dict:
    """Convert a contract struct tuple to a Python dict."""
    return {
        "id":          record[0],
        "timestamp":   record[1],
        "source_ip":   record[2],
        "dest_ip":     record[3],
        "attack_type": record[4],
        "confidence":  record[5],
        "model_name":  record[6],
    }


# ---------------------------------------------------------------------------
# Standalone entry point - quick connectivity test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        w3, contract = connect()
        print(f"[OK] Connected to Hardhat node: {HARDHAT_URL}")
        count = get_anomaly_count()
        print(f"   Anomalies logged on-chain: {count}")

        print("\n[TEST] Logging a test anomaly ...")
        receipt = log_anomaly("192.168.1.1", "10.0.0.1", "DDoS", 95, "Test")
        print(f"   Tx hash: {receipt.transactionHash.hex()}")
        print(f"   New count: {get_anomaly_count()}")
    except ConnectionError as e:
        print(f"[FAIL] {e}")
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
