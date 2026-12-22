#!/usr/bin/env bash
# Menjalankan ulang seluruh siklus: offline v1 -> demo online v1 (+umpan balik) -> offline v2 -> demo online v2
set -e
cd "$(dirname "$0")"
rm -f logs/log_demo.csv logs/feedback.csv
python3 src/offline_train.py --version v1
python3 app/demo_session.py --model v1 --export
python3 src/offline_train.py --version v2 --feedback data/feedback/feedback_corrections.csv
python3 app/demo_session.py --model v2
python3 src/benchmark_and_compare.py
