#!/usr/bin/env bash
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/src"

python3 q1_data_leakage.py
python3 q2_calssification.py
python3 q3_regression.py
python3 q4_with_overfitting_check.py
python3 q5_diagnostics_final_eval.py

echo "All experiments completed successfully."
