#!/usr/bin/env python3
"""
Лабораторная работа №4. Замеры производительности и масштабируемости.

Запуск из папки lab4:
    python3 bench.py prepare      # сгенерировать данные (по одному набору, с удалением)
    python3 bench.py strong       # Часть 1: сильная масштабируемость
    python3 bench.py weak         # Часть 3: слабая масштабируемость
    python3 bench.py profile      # Часть 2: профиль коммуникаций
    python3 bench.py all          # всё по порядку

Ключи: -p/--proc-list, --repeat, --data-sets, --programs.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
DATA = HERE / "data"
REPORT = HERE / "report"

# Наборы по мотивам методички: сохранены соотношения N и M (A: N=200/M=20e6,
# B: N=500/M=8e6, C: N=1000/M=2e6), но масштаб уменьшен в SCALE раз: в методичке
# набор A — 30 ГБ, а WSL имеет 7.7 ГБ ОЗУ. SCALE=25 даёт матрицы <=1.28 ГБ,
# чтобы CG с копиями умещался в память при 1 процессе.
SCALE = 25
DATA_SETS = {
    "A": {"M": 20_000_000 // SCALE, "N": 200},
    "B": {"M": 8_000_000 // SCALE, "N": 500},
    "C": {"M": 2_000_000 // SCALE, "N": 1000},
}
DS_ORDER = ["A", "B", "C"]

PROGRAMS = ["dot", "trans", "cg_full", "cg_simple"]
SCRIPTS = {
    "dot": SRC / "dot_product.py",
    "trans": SRC / "trans_matvec.py",
    "cg_full": SRC / "cg_full.py",
    "cg_simple": SRC / "cg_simple.py",
}

DEFAULT_PROCS = [1, 2, 4, 8, 16]
MIN_INNER_TIME = 0.20   # с: минимальное время тела цикла в замере
MAX_INNER_REPEAT = 20000
CG_MAX_ITER = 40        # фиксированное число итераций CG (сильная масштабируемость)
CG_MAX_ITER_WEAK = 80   # для слабой: при M0=2000, N=1000 нужно >=80 итераций сходимости
CG_TOL = -1.0           # недостижимый критерий => ровно заданное число итераций
CG_REPEAT = 2           # независимых запусков CG-точек (каждый ~10-40 с)

HEADER = ["program", "data_set", "procs", "M", "N", "inner_repeat",
          "t_total", "t_dist", "t_comp", "t_reduce", "iters", "ok"]


# ----------------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------------
def ds_dir(ds: str) -> Path:
    d = DATA / ds
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_ready(ds: str) -> bool:
    p = DATA_SETS[ds]
    d = DATA / ds
    return ((d / "AData.dat").exists() and (d / "AData.dat").stat().st_size == p["M"] * p["N"] * 8
            and (d / "bData.dat").exists() and (d / "in.dat").exists())


def prepare_one(ds: str) -> None:
    p = DATA_SETS[ds]
    M, N = p["M"], p["N"]
    d = ds_dir(ds)
    need = M * N * 8 / 1024 ** 3
    free = shutil.disk_usage(DATA).free / 1024 ** 3
    if free < need * 1.1:
        sys.exit(f"Набор {ds}: нужно ~{need * 1.1:.1f} ГБ, свободно {free:.1f} ГБ")

    a_file, b_file = d / "AData.dat", d / "bData.dat"
    if not (a_file.exists() and a_file.stat().st_size == M * N * 8):
        print(f"Набор {ds}: генерация A {M}x{N} ({need:.1f} ГБ)...", flush=True)
        t0 = time.time()
        rng = np.random.default_rng(42)
        chunk = max(1, 64_000_000 // N)   # ~512 МБ блок
        with open(a_file, "wb") as f:
            for start in range(0, M, chunk):
                rows = min(chunk, M - start)
                rng.uniform(-1.0, 1.0, size=(rows, N)).astype(np.float64).tofile(f)
        print(f"  готово за {time.time() - t0:.1f} с", flush=True)
    if not (b_file.exists() and b_file.stat().st_size == M * 8):
        rng = np.random.default_rng(4242)
        rng.uniform(-1.0, 1.0, size=M).astype(np.float64).tofile(b_file)
    (d / "in.dat").write_text(f"{M} {N}\n", encoding="utf-8")


def drop_one(ds: str) -> None:
    shutil.rmtree(DATA / ds, ignore_errors=True)
    print(f"  данные набора {ds} удалены")


# ----------------------------------------------------------------------------
# Запуск / разбор
# ----------------------------------------------------------------------------
def launch(script: Path, procs: int, args: list[str]) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    cmd = ["mpiexec", "--oversubscribe", "-n", str(procs), "python3", str(script)] + args
    try:
        r = subprocess.run(cmd, cwd=str(SRC), env=env, capture_output=True,
                           text=True, timeout=3600)
        return {"ok": r.returncode == 0, "stdout": r.stdout, "stderr": r.stderr}
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": "TIMEOUT"}


NUM = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def grab(text: str, pattern: str, cast=float):
    m = re.search(pattern, text)
    if not m:
        return None
    if m.lastindex and m.lastindex >= 1:
        return cast(m.group(1))
    return cast(m.group(0))


def parse(stdout: str, prog: str) -> dict:
    out = {"t_total": None, "t_dist": None, "t_comp": None, "t_reduce": None,
           "iters": None, "ok": 0}
    if prog in ("dot", "trans"):
        out["t_dist"] = grab(stdout, r"Scatterv[^\n:]*:\s*(" + NUM + ")")
        out["t_comp"] = grab(stdout, r"(?:вычисление A_t @ x|локальный dot)[^\n:]*:\s*(" + NUM + ")")
        out["t_reduce"] = grab(stdout, r"редукция[^\n:]*:\s*(" + NUM + ")")
        out["t_total"] = grab(stdout, r"ИТОГО\s*:\s*(" + NUM + ")")
        out["ok"] = int(grab(stdout, r"Сверка:\s*(OK|ОШИБКА)", str) == "OK")
        return out

    out["t_total"] = grab(stdout, r"время ядра:\s*(" + NUM + ")")
    out["iters"] = grab(stdout, r"Итераций:\s*(\d+)", int)
    out["ok"] = int(grab(stdout, r"Сверка с lstsq:\s*(OK|ОШИБКА)", str) == "OK")
    prof = grab(stdout, r"\[профиль\][^\n]*", str) or ""
    out["t_dist"] = grab(prof, r"t_gatherv=(" + NUM + ")")
    out["t_comp"] = grab(prof, r"t_comp=(" + NUM + ")")
    out["t_reduce"] = grab(prof, r"t_comm=(" + NUM + ")")
    return out


def cg_args(ds: str) -> list[str]:
    return [str(ds_dir(ds)), "--max-iter", str(CG_MAX_ITER), "--tol", str(CG_TOL)]


def run_point(prog: str, ds: str, procs: int, repeat: int, profile: bool = False):
    p = DATA_SETS[ds]
    area = p["M"] * p["N"]
    d = ds_dir(ds)

    # Внутренние повторы: подбираем так, чтобы суммарное время цикла было
    # не меньше MIN_INNER_TIME (по порядку величины ~2.5e6 элементов/с на 1 поток).
    inner = max(1, min(MAX_INNER_REPEAT, int(round(MIN_INNER_TIME * 2.5e6 / max(area, 1)))))
    if prog == "dot":
        args = [str(area), "--repeat", str(inner)]
    elif prog == "trans":
        args = [str(d), "--repeat", str(inner)]
    else:
        args = cg_args(ds) + (["--profile"] if profile else [])

    best = None
    n_runs = CG_REPEAT if prog.startswith("cg") else repeat
    for _ in range(max(1, n_runs)):
        r = launch(SCRIPTS[prog], procs, args)
        if not r["ok"]:
            tail = (r["stderr"].strip().splitlines() or ["?"])[-1]
            print(f"    ! {prog:<9} {ds} p={procs:<3} ошибка: {tail[:160]}")
            continue
        res = parse(r["stdout"], prog)
        if res["t_total"] is None:
            continue
        res["inner_repeat"] = 1 if prog.startswith("cg") else inner
        if best is None or res["t_total"] < best["t_total"]:
            best = res

    if best:
        print(f"    {prog:<9} p={procs:<3} T={best['t_total']:.4f} с  "
              f"dist={f4(best['t_dist'])} comp={f4(best['t_comp'])} "
              f"red={f4(best['t_reduce'])} ok={best['ok']}")
    return best


def f4(x):
    return f"{x:.4f}" if x is not None else "-"


def f9(x):
    return f"{x:.9f}" if x is not None else ""


# ----------------------------------------------------------------------------
# Сильная масштабируемость (фиксированная задача)
# ----------------------------------------------------------------------------
def run_strong(procs_list, repeat, data_sets, programs):
    out = REPORT / "strong_scaling"
    out.mkdir(parents=True, exist_ok=True)
    for ds in data_sets:
        if not data_ready(ds):
            prepare_one(ds)
        p = DATA_SETS[ds]
        work = p["M"] * p["N"]
        print(f"\n=== Сильная масштабируемость, набор {ds}: M={p['M']}, N={p['N']} ===")
        rows = []
        for prog in programs:
            print(f"  {prog}: p=1 (база)")
            base = run_point(prog, ds, 1, repeat)
            if base is None:
                continue
            rows.append(row(prog, ds, 1, base, base["t_total"], p["M"], p["N"]))
            for pn in procs_list:
                if pn == 1:
                    continue
                print(f"  {prog}: p={pn}")
                res = run_point(prog, ds, pn, repeat)
                if res is None:
                    continue
                rows.append(row(prog, ds, pn, res, base["t_total"], p["M"], p["N"]))
        with open(out / f"timings_{ds}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rows)
        print(f"  -> {out / f'timings_{ds}.csv'}")


# ----------------------------------------------------------------------------
# Слабая масштабируемость: объём работы на процесс постоянен (N фиксировано, M ~ p)
# ----------------------------------------------------------------------------
def run_weak(procs_list, repeat, data_sets, programs):
    out = REPORT / "weak_scaling"
    out.mkdir(parents=True, exist_ok=True)
    rows = [[], [], []]
    for ds in data_sets:
        N = DATA_SETS[ds]["N"]
        # постоянный объём работы на процесс: M0 строк на процесс, M = M0 * p
        M0 = 2_000
        print(f"\n=== Слабая масштабируемость, N={N}, M={M0}*p ===")
        for pn in procs_list:
            M = M0 * pn
            d = DATA / f"weak_{ds}_{pn}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "in.dat").write_text(f"{M} {N}\n", encoding="utf-8")
            rng = np.random.default_rng(42)
            rng.uniform(-1.0, 1.0, size=(M, N)).astype(np.float64).tofile(d / "AData.dat")
            rng.uniform(-1.0, 1.0, size=M).astype(np.float64).tofile(d / "bData.dat")
            for prog in programs:
                args = ([str(M * N), "--repeat", "3"] if prog == "dot"
                        else [str(d), "--repeat", "3"] if prog == "trans"
                        else [str(d), "--max-iter", str(CG_MAX_ITER_WEAK), "--tol", str(CG_TOL)])
                res = None
                runs = CG_REPEAT if prog.startswith("cg") else repeat
                for _ in range(max(1, runs)):
                    r = launch(SCRIPTS[prog], pn, args)
                    if not r["ok"]:
                        continue
                    cur = parse(r["stdout"], prog)
                    if cur["t_total"] is not None and (res is None or cur["t_total"] < res["t_total"]):
                        res = cur
                if res:
                    print(f"    {prog:<9} p={pn:<3} M={M:<9} T={res['t_total']:.4f}")
                    res["inner_repeat"] = 3 if prog in ("dot", "trans") else 1
                    rows[DS_ORDER.index(ds)].append(row(prog, ds, pn, res, None, M, N))
            shutil.rmtree(d, ignore_errors=True)

    for ds, rs in zip(DS_ORDER, rows):
        with open(out / f"weak_{ds}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rs)
        print(f"  -> {out / f'weak_{ds}.csv'}")


# ----------------------------------------------------------------------------
# Профиль коммуникаций
# ----------------------------------------------------------------------------
def run_profile(data_sets):
    out = REPORT / "profile"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in data_sets:
        if not data_ready(ds):
            prepare_one(ds)
        print(f"\n=== Профиль коммуникаций, набор {ds} ===")
        for prog in ("cg_full", "cg_simple"):
            for pn in (2, 4, 8, 16):
                res = run_point(prog, ds, pn, 1, profile=True)
                if not res:
                    continue
                rows.append([prog, ds, pn, f9(res["t_total"]), f9(res["t_dist"]),
                             f9(res["t_comp"]), f9(res["t_reduce"])])
    with open(out / "profile.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "data_set", "procs", "t_total", "t_allgatherv", "t_comp", "t_comm"])
        w.writerows(rows)
    print(f"  -> {out / 'profile.csv'}")


def row(prog, ds, pn, res, t1, M, N):
    return [prog, ds, pn, M, N, res["inner_repeat"],
            f9(res["t_total"]), f9(res["t_dist"]), f9(res["t_comp"]), f9(res["t_reduce"]),
            res["iters"] if res["iters"] is not None else "", res["ok"]]


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Замеры ЛР №4")
    ap.add_argument("mode", choices=["prepare", "strong", "weak", "profile", "all"])
    ap.add_argument("-p", "--proc-list", type=int, nargs="+", default=DEFAULT_PROCS)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--data-sets", nargs="+", default=DS_ORDER, choices=DS_ORDER)
    ap.add_argument("--programs", nargs="+", default=PROGRAMS, choices=PROGRAMS)
    a = ap.parse_args()

    if a.mode in ("prepare", "all"):
        for ds in a.data_sets:
            if not data_ready(ds):
                prepare_one(ds)
    if a.mode in ("strong", "all"):
        run_strong(a.proc_list, a.repeat, a.data_sets, a.programs)
    if a.mode in ("weak", "all"):
        run_weak(a.proc_list, a.repeat, a.data_sets, a.programs)
    if a.mode in ("profile", "all"):
        run_profile(a.data_sets)


if __name__ == "__main__":
    main()
