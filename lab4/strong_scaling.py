#!/usr/bin/env python3
"""
Лабораторная работа №4. Часть 1: Измерение сильной масштабируемости.

Запуск (из папки lab4):
    python3 strong_scaling.py

Скрипт автоматически:
1. Генерирует тестовые данные (если их нет) для трех наборов: A (200x20M), B (500x8M), C (1000x2M).
2. Запускает программы из ЛР1-ЛР3 (dot_product.py, trans_matvec.py, cg_full.py, cg_simple.py)
   для каждого числа процессов: 2, 4, 8, 16, 32, 64.
3. Измеряет время выполнения через MPI.Wtime() и сохраняет в data/<набор>/timings_strong.csv.
4. Строит графики в report/strong_scaling/.
"""
import common
from pathlib import Path
import csv
import json
import os
import re
import subprocess
import sys
import time

# Наборы данных: (M, N) для разных задач
# Для dot_product.py: длина вектора M
# Для trans_matvec.py: M строк, N столбцов
# Для cg_full/cg_simple.py: M строк матрицы, N столбцов
DATA_SETS = {
    "A": {"M": 20_000_000, "N": 200},
    "B": {"M": 8_000_000, "N": 500},
    "C": {"M": 2_000_000, "N": 1000},
}

PROCS = [1, 2, 4, 8, 16, 32, 64]
PROGRAMS = {
    "dot": "src/dot_product.py",
    "trans": "src/trans_matvec.py",
    "cg_full": "src/cg_full.py",
    "cg_simple": "src/cg_simple.py",
}


def ensure_data_set(name: str, M: int, N: int, data_dir: Path) -> None:
    """Генерирует данные для набора, если их нет."""
    d = data_dir / name
    if d.is_dir():
        return
    d.mkdir(parents=True, exist_ok=True)
    # Генерируем данные в зависимости от типа задачи
    if name.startswith("dot"):
        # Для dot_product.py: просто вектор a длины M
        import numpy as np
        rng = np.random.default_rng(42)
        a = rng.uniform(-1.0, 1.0, size=M)
        (d / "in.dat").write_text(f"{M}\n", encoding="utf-8")
        write_array(d / "aData.dat", a, binary=False)
    elif name.startswith("trans"):
        # Для trans_matvec.py: матрица MxN и вектор b длины M
        rng = np.random.default_rng(42)
        A = rng.uniform(-1.0, 1.0, size=(M, N))
        b = rng.uniform(-1.0, 1.0, size=M)
        (d / "in.dat").write_text(f"{M} {N}\n", encoding="utf-8")
        write_array(d / "AData.dat", A, binary=False)
        write_array(d / "bData.dat", b, binary=False)
    elif name.startswith("cg"):
        # Для cg_full/cg_simple.py: матрица MxN, вектор b длины M
        rng = np.random.default_rng(42)
        A = rng.uniform(-1.0, 1.0, size=(M, N))
        b = rng.uniform(-1.0, 1.0, size=M)
        (d / "in.dat").write_text(f"{M} {N}\n", encoding="utf-8")
        write_array(d / "AData.dat", A, binary=False)
        write_array(d / "bData.dat", b, binary=False)


def run_program(program_key: str, data_set_key: str, procs: int, max_iter: int = 20) -> dict:
    """Запускает одну программу с заданным числом процессов и возвращает время ядра."""
    p = Path(__file__).resolve().parent
    data_name = DATA_SETS[data_set_key]
    M, N = data_name["M"], data_name["N"]
    data_dir = p / "data" / data_set_key

    # Убеждаемся, что данные есть
    ensure_data_set(data_set_key, M, N, data_dir)

    script = p / PROGRAMS[program_key]
    args = [data_set_key, "--max-iter", str(max_iter)]

    result = common.run_mpi(script, procs, args, cwd=p, timeout=300)
    if result["timeout"]:
        print(f"ТАЙМАУТ: {program_key} {data_set_key} p={procs}")
        return {"t_kernel": None, "iters": None, "ok": None}

    # Извлекаем время ядра из вывода
    # Программы выводят "Время ядра: X.XXXXXX с"
    t_kernel = common.parse_time_from_output(result["stdout"], "Время ядра")
    if t_kernel is None:
        # Попробуем найти "T_kernel" или "t_kernel"
        t_kernel = common.parse_time_from_output(result["stdout"], "t_kernel")
    if t_kernel is None:
        # Последний вариант — ищем последнее число с точкой перед e
        m = re.search(r"t_total\s*[:=]\s*([0-9.]+e[+-]?\d+)", result["stdout"])
        if m:
            t_kernel = float(m.group(1))

    iters = None
    ok = None
    # Ищем итерации
    m = re.search(r"Итераций:\s*(\d+)", result["stdout"])
    if m:
        iters = int(m.group(1))
    m = re.search(r"сходимость:\s*(да|нет)", result["stdout"])
    if m:
        ok = m.group(1) == "да"

    return {
        "program": program_key,
        "data_set": data_set_key,
        "procs": procs,
        "M": M,
        "N": N,
        "t_kernel": t_kernel,
        "iters": iters,
        "ok": ok,
        "stderr": result["stderr"],
    }


def main():
    out_dir = Path(__file__).resolve().parent / "report" / "strong_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Подготовка CSV файлов для каждого набора
    csv_files = {}
    for ds in DATA_SETS:
        csv_path = out_dir / f"timings_{ds}.csv"
        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["program", "data_set", "procs", "M", "N", "t_kernel", "iters", "ok"])
        csv_files[ds] = csv_path

    # Запуск экспериментов
    for ds_key, data_name in DATA_SETS.items():
        print(f"\n=== Набор {ds_key}: M={data_name['M']}, N={data_name['N']} ===")
        for p in PROCS:
            print(f"  p = {p}...")
            for prog_key in PROGRAMS:
                res = run_program(prog_key, ds_key, p, max_iter=20)
                if res["t_kernel"] is not None:
                    print(f"    {prog_key}: t_kernel={res['t_kernel']:.6f} с, итераций={res['iters']}")
                    with open(csv_files[ds_key], "a", newline="") as f:
                        w = csv.writer(f)
                        w.writerow([
                            res["program"], res["data_set"], res["procs"],
                            res["M"], res["N"], f"{res['t_kernel']:.9f}",
                            res["iters"], res["ok"]
                        ])
                else:
                    print(f"    {prog_key}: ошибка или нет времени")

    # Построение графиков
    print("\nПостроение графиков...")
    # Здесь можно добавить вызов plot.py или построение вручную
    # Пока просто сообщаем о завершении
    print("Эксперименты завершены. Результаты в report/strong_scaling/")

    # Формируем простую таблицу в markdown для отчета
    md_lines = ["# Сильная масштабируемость\n"]
    for ds_key in DATA_SETS:
        md_lines.append(f"## Набор {ds_key} (M={DATA_SETS[ds_key]['M']}, N={DATA_SETS[ds_key]['N']})\n")
        md_lines.append("| Программа | p | Время ядра, с | Ускорение | Эффективность |\n")
        md_lines.append("|---|---|---|---|---|\n")
        # Читаем CSV и считаем ускорение
        csv_path = out_dir / f"timings_{ds_key}.csv"
        if csv_path.exists():
            data = {}
            with open(csv_path, newline="") as f:
                for r in csv.DictReader(f):
                    p = int(r["procs"])
                    prog = r["program"]
                    t = float(r["t_kernel"])
                    data.setdefault((prog, p), {"t": t, "iters": int(r["iters"]), "ok": int(r["ok"])})
            # База T_seq (p=1) для каждого алгоритма
            t_seqs = {}
            for prog in PROGRAMS:
                if (prog, 1) in data:
                    t_seqs[prog] = data[(prog, 1)]["t"]
            for prog, pname in [("dot", "Dot"), ("trans", "Trans"), ("cg_full", "CG Full"), ("cg_simple", "CG Simple")]:
                for p in PROCS:
                    r = data.get((prog, p))
                    if not r or r["t"] <= 0:
                        continue
                    sp = t_seqs.get(prog, 1.0) / r["t"]
                    eff = sp / p
                    md_lines.append(f"| {pname} | {p} | {r['t']:.6f} | {sp:.3f} | {eff:.3f} |\n")
    (out_dir / "summary.md").write_text("".join(md_lines), encoding="utf-8")
    print(f"\nТаблица результатов сохранена: {out_dir/'summary.md'}")


if __name__ == "__main__":
    main()
