#!/usr/bin/env bash
# Лабораторная работа №4: полный цикл замеров, таблиц и графиков.
# Запуск из папки lab4:  bash run_all.sh
set -e
cd "$(dirname "$0")"

source ~/venv/bin/activate 2>/dev/null || true

python3 -u bench.py all
python3 make_tables.py
python3 plot_scaling.py
