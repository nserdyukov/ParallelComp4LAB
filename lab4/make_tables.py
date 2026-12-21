#!/usr/bin/env python3
"""
Лабораторная работа №4. Сборка markdown-таблиц из CSV замеров.

Запуск из папки lab4:  python3 make_tables.py
Пишет report/tables.md (сильная и слабая масштабируемость, профиль).
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
DS_ORDER = ["A", "B", "C"]
LABELS = {"dot": "dot_product", "trans": "trans_matvec",
          "cg_full": "cg_full", "cg_simple": "cg_simple"}


def read(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def strong_tables():
    lines = ["## Сильная масштабируемость", ""]
    for ds in DS_ORDER:
        rows = read(REPORT / "strong_scaling" / f"timings_{ds}.csv")
        if not rows:
            continue
        lines += [f"### Набор {ds} (M={rows[0]['M']}, N={rows[0]['N']})", "",
                  "| Программа | p | T, с | T_рассылка, с | T_расчёт, с | T_редукция, с | S(p) | E(p) | ok |",
                  "|---|---|---|---|---|---|---|---|---|"]
        base = {}
        for r in rows:
            if int(r["procs"]) == 1:
                base[r["program"]] = float(r["t_total"])
        for r in rows:
            pn = int(r["procs"])
            t = float(r["t_total"])
            t1 = base.get(r["program"], t)
            s = t1 / t
            e = s / pn
            lines.append(
                f"| {LABELS.get(r['program'], r['program'])} | {pn} | {fmt(t)} | "
                f"{fmt(r['t_dist'])} | {fmt(r['t_comp'])} | {fmt(r['t_reduce'])} | "
                f"{fmt(s, 3)} | {fmt(e, 3)} | {r['ok']} |")
        lines.append("")
    return lines


def weak_tables():
    lines = ["## Слабая масштабируемость", ""]
    for ds in DS_ORDER:
        rows = read(REPORT / "weak_scaling" / f"weak_{ds}.csv")
        if not rows:
            continue
        lines += [f"### Набор {ds} (N={rows[0]['N']}, M = M0·p)", "",
                  "| Программа | p | M | T, с | T_1/T_p (E_w) | ok |",
                  "|---|---|---|---|---|---|"]
        base = {}
        for r in rows:
            if int(r["procs"]) == 1:
                base[r["program"]] = float(r["t_total"])
        for r in rows:
            pn = int(r["procs"])
            t = float(r["t_total"])
            t1 = base.get(r["program"], t)
            lines.append(f"| {LABELS.get(r['program'], r['program'])} | {pn} | {r['M']} | "
                         f"{fmt(t)} | {fmt(t1 / t, 3)} | {r['ok']} |")
        lines.append("")
    return lines


def profile_table():
    rows = read(REPORT / "profile" / "profile.csv")
    if not rows:
        return []
    lines = ["## Профиль коммуникаций CG", "",
             "| Программа | Набор | p | T ядра, с | T Allgatherv, с | T вычисл., с | T коммуник., с | Доля коммуник., % |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        try:
            share = 100.0 * float(r["t_comm"]) / float(r["t_total"])
        except (ValueError, ZeroDivisionError):
            share = float("nan")
        lines.append(f"| {r['program']} | {r['data_set']} | {r['procs']} | "
                     f"{fmt(r['t_total'])} | {fmt(r['t_allgatherv'])} | "
                     f"{fmt(r['t_comp'])} | {fmt(r['t_comm'])} | {fmt(share, 1)} |")
    lines.append("")
    return lines


def main():
    lines = ["# Таблицы результатов замеров ЛР №4", ""]
    lines += strong_tables()
    lines += weak_tables()
    lines += profile_table()
    (REPORT / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Таблицы сохранены: {REPORT / 'tables.md'}")


if __name__ == "__main__":
    main()
