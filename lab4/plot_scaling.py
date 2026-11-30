#!/usr/bin/env python3
"""
Лабораторная работа №4. Часть 2: Построение графиков сильной масштабируемости.

Запуск: python3 plot_scaling.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report" / "strong_scaling"
OUT = HERE / "report" / "plots"
OUT.mkdir(exist_ok=True)

DATA_SETS = ["A", "B", "C"]
PROGRAMS = ["dot", "trans", "cg_full", "cg_simple"]
PROCS = [1, 2, 4, 8, 16, 32, 64]


def load_csv(ds: str) -> dict:
    """Загружает данные из timings_<ds>.csv."""
    data = {}
    csv_path = HERE / "data" / f"timings_{ds}.csv"
    if not csv_path.exists():
        return data
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            p = int(r["procs"])
            prog = r["program"]
            t = float(r["t_kernel"])
            iters = int(r["iters"]) if r["iters"] else None
            ok = int(r["ok"])
            data.setdefault((prog, p), {"t": t, "iters": iters, "ok": ok})
    return data


def main():
    # Загружаем все данные
    all_data = {ds: load_csv(ds) for ds in DATA_SETS}

    # --- График 1: Время выполнения ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for ax, prog in zip(axes, PROGRAMS):
        for ds in DATA_SETS:
            data = all_data[ds]
            key = (prog, 1)  # T_seq
            t_seq = data[key]["t"] if key in data else 1.0
            ps = []
            ts = []
            for p in PROCS:
                k = (prog, p)
                if k in data and data[k]["t"] is not None:
                    ps.append(p)
                    ts.append(data[k]["t"])
            if ps:
                ax.plot(ps, ts, "-o", label=f"{ds} ({prog})", markersize=4)
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Время ядра, с")
        ax.set_title(f"{prog}: Время vs p")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("Сила масштабируемость: Время выполнения")
    fig.tight_layout()
    fig.savefig(OUT / "time.png", dpi=150)

    # --- График 2: Ускорение ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for ax, prog in zip(axes, PROGRAMS):
        for ds in DATA_SETS:
            data = all_data[ds]
            # Базовое T_seq (p=1) для этого алгоритма
            t_seq_key = (prog, 1)
            t_seq = data[t_seq_key]["t"] if t_seq_key in data else None
            ps = []
            sps = []
            for p in PROCS:
                k = (prog, p)
                if k in data and data[k]["t"] is not None and t_seq and t_seq > 0:
                    sp = t_seq / data[k]["t"]
                    ps.append(p)
                    sps.append(sp)
            if ps:
                ax.plot(ps, sps, "-o", label=f"{ds} ({prog})", markersize=4)
        # Идеальная линия y = p
        ax.plot(PROCS, PROCS, "k--", label="идеал y = p")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Ускорение Speedup")
        ax.set_title(f"{prog}: Ускорение vs p")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("Сила масштабируемость: Ускорение Speedup")
    fig.tight_layout()
    fig.savefig(OUT / "speedup.png", dpi=150)

    # --- График 3: Эффективность ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for ax, prog in zip(axes, PROGRAMS):
        for ds in DATA_SETS:
            data = all_data[ds]
            t_seq_key = (prog, 1)
            t_seq = data[t_seq_key]["t"] if t_seq_key in data else None
            ps = []
            effs = []
            for p in PROCS:
                k = (prog, p)
                if k in data and data[k]["t"] is not None and t_seq and t_seq > 0:
                    sp = t_seq / data[k]["t"]
                    eff = sp / p
                    ps.append(p)
                    effs.append(eff)
            if ps:
                ax.plot(ps, effs, "-o", label=f"{ds} ({prog})", markersize=4)
        ax.plot(PROCS, [1.0] * len(PROCS), "k--", label="эффективность 1.0")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Эффективность Efficiency")
        ax.set_title(f"{prog}: Эффективность vs p")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("Сила масштабируемость: Эффективность Efficiency")
    fig.tight_layout()
    fig.savefig(OUT / "efficiency.png", dpi=150)

    # --- График 4: Сравнение версий (только для CG) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, prog_key in zip(axes, ["cg_full", "cg_simple"]):
        for ds in DATA_SETS:
            data = all_data[ds]
            t_seq_key = (prog_key, 1)
            t_seq = data[t_seq_key]["t"] if t_seq_key in data else None
            ps = []
            sps = []
            for p in PROCS:
                k = (prog_key, p)
                if k in data and data[k]["t"] is not None and t_seq and t_seq > 0:
                    sp = t_seq / data[k]["t"]
                    ps.append(p)
                    sps.append(sp)
            if ps:
                ax.plot(ps, sps, "-o", label=f"{ds}", markersize=4)
        ax.plot(PROCS, PROCS, "k--", label="идеал y = p")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Ускорение Speedup")
        ax.set_title(f"{prog_key}: Сравнение версий")
        ax.set_xticks(PROCS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("Сравнение полной и упрощенной версий CG")
    fig.tight_layout()
    fig.savefig(OUT / "cg_comparison.png", dpi=150)

    print(f"Графики сохранены в {OUT}:")
    for f in OUT.iterdir():
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
