#!/usr/bin/env python3
"""
Лабораторная работа №2. Часть 2: умножение транспонированной матрицы на вектор b = A.T @ x
на MPI (mpi4py) с согласованным Scatterv для A и x, и Reduce (MPI.SUM) для результата.

Запуск (из папки lab2):
    mpiexec -n 4 python trans_matvec.py 1000x1000
    mpiexec -n 3 python trans_matvec.py 5x4
    mpiexec -n 8 python trans_matvec.py 1001x1000

Читает:   data/<data_dir>/in.dat, AData.dat, xData.dat
Пишет:    data/<data_dir>/Results_trans.dat, data/<data_dir>/Time_trans.json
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


def resolve_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    p = Path(__file__).resolve().parent / "data" / arg
    if p.is_dir():
        return p
    sys.exit(f"Папка с данными не найдена: {arg}")


def run(comm, data_dir: Path, repeat: int) -> None:
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---- 1. Размеры: читает процесс 0, Bcast рассылает ----
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir)
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    # ---- 2. Разбиение строк M по процессам (согласованное для A и x) ----
    rcounts, displs = common.split_rows(M, size)
    local_M = rcounts[rank]

    # Для Scatterv матрицы A (пересылаем элементы):
    counts_A = [r * N for r in rcounts]
    displs_A = [d * N for d in displs]

    # ---- 3. Процесс 0 читает A и x, остальные выделяют память ----
    A = x = b = None
    if rank == 0:
        t0 = time.perf_counter()
        A, x = common.read_data_trans(data_dir, M, N)
        t_read = time.perf_counter() - t0
        b = np.empty(N, dtype=np.float64)
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {size}, "
              f"чтение: {t_read:.3f} с")
        print(f"  rcounts (строки M) = {rcounts}")
        print(f"  displs  (строки M) = {displs}")
    else:
        # Нужен пустой буфер для вектора x на процессе 0 (будет рассылаться Scatterv)
        pass

    # Память для локальных частей
    A_part = np.empty((local_M, N), dtype=np.float64)
    x_part = np.empty(local_M, dtype=np.float64)
    b_temp = np.empty(N, dtype=np.float64)

    def run_once():
        comm.Barrier()
        t0 = MPI.Wtime()

        # --- рассылка согласованных блоков матрицы A и вектора x ---
        sendA = [A, counts_A, displs_A, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(sendA, A_part, root=0)

        sendX = [x, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(sendX, x_part, root=0)
        t1 = MPI.Wtime()

        # --- локальное вычисление: b_temp = A_part.T @ x_part ---
        if local_M > 0:
            # np.dot(A_part.T, x_part) или A_part.T @ x_part
            b_temp[:] = np.dot(A_part.T, x_part)
        else:
            b_temp.fill(0.0)
        t2 = MPI.Wtime()

        # --- глобальная редукция с MPI.SUM на процесс 0 ---
        comm.Reduce([b_temp, MPI.DOUBLE], [b, MPI.DOUBLE] if rank == 0 else None,
                    op=MPI.SUM, root=0)
        t3 = MPI.Wtime()

        return np.array([t1 - t0, t2 - t1, t3 - t2, t3 - t0])

    # ---- 4. Прогрев + повторные замеры ----
    run_once()
    runs = []
    for _ in range(repeat):
        local = run_once()
        worst = np.empty(4)
        comm.Reduce(local, worst, op=MPI.MAX, root=0)
        runs.append(worst)

    if rank != 0:
        return

    # ---- 5. Вывод, проверка, запись ----
    runs = np.array(runs)
    best = runs[np.argmin(runs[:, 3])]
    mean_total = float(runs[:, 3].mean())
    t_dist, t_comp, t_reduce, t_total = (float(v) for v in best)

    print(f"Лучший из {repeat} прогонов (с):")
    print(f"  Scatterv A и x     : {t_dist:.6f}")
    print(f"  вычисление A_t @ x : {t_comp:.6f}")
    print(f"  редукция Reduce    : {t_reduce:.6f}")
    print(f"  ИТОГО              : {t_total:.6f}   (среднее {mean_total:.6f})")

    # последовательная проверка
    t0 = time.perf_counter()
    b_seq = np.dot(A.T, x)
    t_seq = time.perf_counter() - t0
    print(f"T_seq (numpy.dot)    = {t_seq:.6f} с")

    ok = np.allclose(b, b_seq, rtol=1e-9, atol=1e-10)
    max_diff = float(np.max(np.abs(b - b_seq))) if M > 0 and N > 0 else 0.0
    print(f"Сверка: {'OK' if ok else 'ОШИБКА'}, max |diff| = {max_diff:.3e}")

    if N <= 10:
        np.set_printoptions(precision=4, suppress=True, linewidth=150)
        print("b      =", b)
        print("b_seq  =", b_seq)

    np.savetxt(data_dir / "Results_trans.dat", b, fmt="%.15e")

    info = {
        "M": M, "N": N, "size": size,
        "t_read": t_read,
        "t_dist": t_dist, "t_comp": t_comp, "t_reduce": t_reduce,
        "t_total_min": t_total, "t_total_mean": mean_total,
        "t_seq": t_seq,
        "max_diff": max_diff,
        "ok": ok,
        "repeat": repeat,
        "blas_threads": os.environ["OMP_NUM_THREADS"],
    }
    (data_dir / "Time_trans.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    print(f"Результат сохранён: {data_dir / 'Results_trans.dat'}")

    csv_path = data_dir / "timings.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["program", "procs", "M", "N", "repeat",
                        "t_dist", "t_comp", "t_reduce", "t_total_min",
                        "t_total_mean", "t_seq", "ok"])
        w.writerow(["trans", size, M, N, repeat,
                    f"{t_dist:.9f}", f"{t_comp:.9f}", f"{t_reduce:.9f}",
                    f"{t_total:.9f}", f"{mean_total:.9f}",
                    f"{t_seq:.9f}", int(ok)])

    if not ok:
        sys.exit(1)


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(
        description="MPI: умножение транспонированной матрицы на вектор b = A.T @ x")
    parser.add_argument("data_dir", help="папка с данными или имя набора, например 1000x1000")
    parser.add_argument("--repeat", type=int, default=5, help="число замеров")
    args = parser.parse_args()

    try:
        data_dir = resolve_dir(args.data_dir)
        run(comm, data_dir, args.repeat)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()
