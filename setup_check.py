#!/usr/bin/env python3
"""
setup_check.py — Verify all dependencies are installed correctly.
Run this before starting the project to ensure everything is in place.
"""
import subprocess
import sys

PASS = "[OK] PASS"
FAIL = "[FAIL] FAIL"

def check_python_package(name, import_name=None):
    if import_name is None:
        import_name = name
    try:
        __import__(import_name)
        print(f"  {PASS}  {name}")
        return True
    except ImportError:
        print(f"  {FAIL}  {name}  →  pip install {name}")
        return False

def check_command(cmd, args, label, install_hint):
    try:
        result = subprocess.run(
            [cmd] + args,
            capture_output=True, text=True, timeout=15
        )
        version = result.stdout.strip() or result.stderr.strip()
        print(f"  {PASS}  {label}  ({version[:60]})")
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  {FAIL}  {label}  →  {install_hint}")
        return False

def main():
    print("=" * 60)
    print("  IoT Anomaly Detection — Setup Check")
    print("=" * 60)

    # --- Python packages ---
    print("\n[Python Packages]")
    py_packages = [
        ("pandas", None),
        ("numpy", None),
        ("scikit-learn", "sklearn"),
        ("joblib", None),
        ("matplotlib", None),
        ("seaborn", None),
        ("web3", None),
        ("streamlit", None),
        ("jupyter", None),
        ("python-dotenv", "dotenv"),
    ]
    py_results = [check_python_package(name, imp) for name, imp in py_packages]

    # --- Node / Hardhat ---
    print("\n[Node.js & Hardhat]")
    node_ok = check_command("node", ["--version"], "Node.js", "Install from https://nodejs.org (v18+)")
    npm_ok = check_command("npm", ["--version"], "npm", "Comes with Node.js")
    hardhat_ok = check_command(
        "npx", ["hardhat", "--version"],
        "Hardhat (npx hardhat)",
        "Run: npm install  (in project root)"
    )

    # --- Summary ---
    print("\n" + "=" * 60)
    py_ok = all(py_results)
    node_all_ok = node_ok and npm_ok and hardhat_ok

    if py_ok and node_all_ok:
        print("  ALL CHECKS PASSED — you're ready to run the demo!")
    else:
        print("  Some checks failed. Fix the issues above, then re-run this script.")
        if not py_ok:
            print("\n  To install all Python deps:")
            print("    pip install -r requirements.txt")
        if not hardhat_ok:
            print("\n  To install Hardhat:")
            print("    npm install")
    print("=" * 60)

if __name__ == "__main__":
    main()
