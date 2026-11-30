#!/usr/bin/env python3
"""
Лабораторная работа №2. Часть 1: параллельное скалярное произведение a * a
на MPI (mpi4py) с коллективными операциями Scatterv + Reduce / Allreduce.

Запуск (из папки lab2):
    mpiexec -n 4 python dot_product.py 1000000
    mpiexec -n 2 python dot_product.py 1000000 --allreduce
    mpiexec -n 3 python dot_product.py 1000001   # M не делится на число процессов

Читает/генерирует: вектор a длины M (генерируется процессом 0 как arange(1, M+1)).
Пишет:            <data_dir>/Results_dot.dat (скалярное произведение),
                  <data_dir>/Time_dot.json   (времена фаз).
"""
import common  # ставит OMP_NUM_THREADS=1 ДО импорта numpy

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI


def run(comm, data_dir: Path, M: int, repeat: int, use_allreduce: bool) -> None:
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---- 1. Процесс 0 создаёт вектор a, остальные выделяют память ----
    a = None
    if rank == 0:
        t0 = time.perf_counter()
        a = np.arange(1, M + 1, dtype=np.float64)
        t_gen = time.perf_counter() - t0
        print(f"Набор: {data_dir.name}, M = {M}, процессов: {size}, "
              f"генерация: {t_gen:.3f} с")

    # ---- 2. Разбиение на блоки (одинаково на всех процессах) ----
    rcounts, displs = common.split_rows(M, size)
    local_M = rcounts[rank]
    a_part = np.empty(local_M, dtype=np.float64)

    # ---- 3. Функция одного цикла: Scatterv -> локальный dot -> Reduce/Allreduce ----
    def run_once():
        """Один полный цикл. Возвращает (фазы, result)."""
        comm.Barrier()
        t0 = MPI.Wtime()

        # --- рассылка блоков a одной коллективной операцией ---
        sendA = [a, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(sendA, a_part, root=0)
        t1 = MPI.Wtime()

        # --- локальное скалярное произведение части ---
        local_dot = float(np.dot(a_part, a_part)) if local_M > 0 else 0.0
        t2 = MPI.Wtime()

        # --- глобальная редукция ---
        if use_allreduce:
            global_dot = np.empty(1, dtype=np.float64)
            comm.Allreduce(np.array([local_dot], dtype=np.float64),
                           global_dot, op=MPI.SUM)
            result = float(global_dot[0])
        else:
            result_buf = np.empty(1, dtype=np.float64)
            comm.Reduce(np.array([local_dot], dtype=np.float64), result_buf,
                        op=MPI.SUM, root=0)
            result = float(result_buf[0]) if rank == 0 else None
        t3 = MPI.Wtime()

        return np.array([t1 - t0, t2 - t1, t3 - t2, t3 - t0]), result

    # ---- 4. Прогрев + повторные замеры ----
    run_once()  # прогрев
    runs = []
    results = []
    for _ in range(repeat):
        local, res = run_once()
        worst = np.empty(4)
        comm.Reduce(local, worst, op=MPI.MAX, root=0)
        runs.append(worst)
        results.append(res)

    # ---- 5. Вывод, проверка, запись (только процесс 0) ----
    if rank != 0:
        return

    runs = np.array(runs)
    best_idx = np.argmin(runs[:, 3])
    mean_total = float(runs[:, 3].mean())
    t_dist, t_comp, t_reduce, t_total = (float(v) for v in runs[best_idx])
    best_result = results[best_idx]

    print(f"Лучший из {repeat} прогонов (с):")
    print(f"  Scatterv         : {t_dist:.6f}")
    print(f"  локальный dot    : {t_comp:.6f}")
    print(f"  редукция         : {t_reduce:.6f}")
    print(f"  ИТОГО            : {t_total:.6f}   (среднее {mean_total:.6f})")

    # последовательная проверка
    t0 = time.perf_counter()
    seq_dot = float(np.dot(a, a))
    t_seq = time.perf_counter() - t0
    print(f"T_seq (numpy.dot)  = {t_seq:.6f} с")
    print(f"  скалярное произведение (параллельно) = {best_result:.15e}")
    print(f"  скалярное произведение (последовательно) = {seq_dot:.15e}")
    ok = abs(best_result - seq_dot) <= 1e-9 * max(1.0, abs(seq_dot))
    print(f"Сверка: {'OK' if ok else 'ОШИБКА'}, "
          f"max |diff| = {abs(best_result - seq_dot):.3e}")

    np.savetxt(data_dir / "Results_dot.dat", np.array([best_result]), fmt="%.15e")

    info = {
        "M": M, "size": size, "use_allreduce": use_allreduce,
        "t_gen": t_gen,
        "t_dist": t_dist, "t_comp": t_comp, "t_reduce": t_reduce,
        "t_total_min": t_total, "t_total_mean": mean_total,
        "t_seq": t_seq,
        "result_parallel": best_result,
        "result_sequential": seq_dot,
        "ok": ok,
        "repeat": repeat,
        "blas_threads": os.environ["OMP_NUM_THREADS"],
    }
    (data_dir / "Time_dot.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    print(f"Результат сохранён: {data_dir / 'Results_dot.dat'}")

    # дописываем строку в timings.csv для будущего графика
    csv_path = data_dir / "timings.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["program", "procs", "M", "repeat", "use_allreduce",
                        "t_dist", "t_comp", "t_reduce", "t_total_min",
                        "t_total_mean", "t_seq", "ok"])
        w.writerow(["dot", size, M, repeat, int(use_allreduce),
                    f"{t_dist:.9f}", f"{t_comp:.9f}", f"{t_reduce:.9f}",
                    f"{t_total:.9f}", f"{mean_total:.9f}",
                    f"{t_seq:.9f}", int(ok)])

    if not ok:
        sys.exit(1)


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(
        description="MPI: параллельное скалярное произведение a * a")
    parser.add_argument("M", type=int, help="длина вектора a")
    parser.add_argument("--repeat", type=int, default=5,
                        help="число замеров")
    parser.add_argument("--allreduce", action="store_true",
                        help="использовать Allreduce вместо Reduce")
    args = parser.parse_args()

    if args.M <= 0:
        parser.error("M должно быть положительным")

    data_dir = Path(__file__).resolve().parent / "data" / f"dot_{args.M}"
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        run(comm, data_dir, args.M, args.repeat, args.allreduce)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()
