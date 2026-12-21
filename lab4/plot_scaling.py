#!/usr/bin/env python3
"""
Лабораторная работа №4. Графики масштабируемости.

Запуск из папки lab4:  python3 plot_scaling.py

Читает CSV из report/strong_scaling, report/weak_scaling, report/profile
и сохраняет PNG в report/plots/.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
OUT = REPORT / "plots"
OUT.mkdir(parents=True, exist_ok=True)

DS_ORDER = ["A", "B", "C"]
LABELS = {
    "dot": "Скалярное произведение",
    "trans": "A^T x",
    "cg_full": "CG (полная)",
    "cg_simple": "CG (упрощённая)",
}
MARKERS = {"dot": "o", "trans": "s", "cg_full": "^", "cg_simple": "D"}
COLORS = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}


def read_csv(path: Path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def strong_data():
    data = {}
    for ds in DS_ORDER:
        for r in read_csv(REPORT / "strong_scaling" / f"timings_{ds}.csv"):
            data[(ds, r["program"], int(r["procs"]))] = r
    return data


def series(data, ds, prog, field, base_field=None):
    """Возвращает (p, значения). Для speedup/eff базовая точка при p=1."""
    pts = sorted(((k[2], v) for k, v in data.items() if k[0] == ds and k[1] == prog),
                 key=lambda x: x[0])
    if not pts:
        return [], []
    t1 = float(pts[0][1]["t_total"])
    out_p, out_v = [], []
    for pn, r in pts:
        t = float(r["t_total"])
        if field == "t_total":
            val = t
        elif field == "speedup":
            val = t1 / t
        elif field == "efficiency":
            val = t1 / t / pn
        else:
            raise ValueError(field)
        out_p.append(pn)
        out_v.append(val)
    return out_p, out_v


def plot_strong():
    data = strong_data()
    progs = [p for p in ("dot", "trans", "cg_full", "cg_simple")
             if any(k[1] == p for k in data)]
    if not progs:
        print("Нет данных сильной масштабируемости — пропуск.")
        return

    # 1. Время
    fig, axes = plt.subplots(1, len(progs), figsize=(4.2 * len(progs), 3.8), squeeze=False)
    for ax, prog in zip(axes[0], progs):
        allp = set()
        for ds in DS_ORDER:
            p, v = series(data, ds, prog, "t_total")
            if p:
                allp.update(p)
                ax.loglog(p, v, marker=MARKERS[prog], color=COLORS[ds], label=f"набор {ds}")
        ax.set_title(LABELS[prog])
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("время, с")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        if allp:
            ps = sorted(allp)
            ax.set_xticks(ps)
            ax.set_xticklabels([str(x) for x in ps])
    fig.suptitle("Сильная масштабируемость: время выполнения")
    fig.tight_layout()
    fig.savefig(OUT / "strong_time.png", dpi=150)
    plt.close(fig)

    # 2. Ускорение и 3. Эффективность
    for field, fname, title, ideal in [
        ("speedup", "strong_speedup.png", "Сильная масштабируемость: ускорение", True),
        ("efficiency", "strong_efficiency.png", "Сильная масштабируемость: эффективность", False),
    ]:
        fig, axes = plt.subplots(1, len(progs), figsize=(4.2 * len(progs), 3.8), squeeze=False)
        for ax, prog in zip(axes[0], progs):
            allp = set()
            for ds in DS_ORDER:
                p, v = series(data, ds, prog, field)
                if p:
                    allp.update(p)
                    ax.plot(p, v, marker=MARKERS[prog], color=COLORS[ds], label=f"набор {ds}")
            if allp:
                ps = sorted(allp)
                if ideal:
                    ax.plot(ps, ps, "k--", lw=1, label="идеал y = p")
                else:
                    ax.axhline(1.0, color="k", ls="--", lw=1, label="идеал 1.0")
                ax.set_xticks(ps)
            ax.set_title(LABELS[prog])
            ax.set_xlabel("число процессов p")
            ax.set_ylabel("ускорение S(p)" if ideal else "эффективность E(p)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=150)
        plt.close(fig)

    # 4. Сравнение двух версий CG
    if "cg_full" in progs and "cg_simple" in progs:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, field, ylab in [(axes[0], "speedup", "ускорение S(p)"),
                                (axes[1], "efficiency", "эффективность E(p)")]:
            allp = set()
            for ds in DS_ORDER:
                for prog, ls in (("cg_full", "--"), ("cg_simple", "-")):
                    p, v = series(data, ds, prog, field)
                    if p:
                        allp.update(p)
                        ax.plot(p, v, ls, marker=MARKERS[prog], color=COLORS[ds],
                                label=f"{ds}: {LABELS[prog]}")
            if allp:
                ps = sorted(allp)
                if field == "speedup":
                    ax.plot(ps, ps, "k:", lw=1, label="идеал y = p")
                else:
                    ax.axhline(1.0, color="k", ls=":", lw=1)
                ax.set_xticks(ps)
            ax.set_xlabel("число процессов p")
            ax.set_ylabel(ylab)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("Сравнение полной и упрощённой версий CG")
        fig.tight_layout()
        fig.savefig(OUT / "cg_comparison.png", dpi=150)
        plt.close(fig)

    # 5. Доля коммуникаций (если есть профиль)
    plot_comm_share(data)


def plot_comm_share(data):
    """Доля коммуникаций в ядре CG по профилю (report/profile/profile.csv)."""
    rows = read_csv(REPORT / "profile" / "profile.csv")
    if not rows:
        return
    progs = [p for p in ("cg_full", "cg_simple") if any(r["program"] == p for r in rows)]
    if not progs:
        return
    fig, axes = plt.subplots(1, len(progs), figsize=(5 * len(progs), 3.8), squeeze=False)
    for ax, prog in zip(axes[0], progs):
        allp = set()
        for ds in DS_ORDER:
            pts = sorted(((int(r["procs"]), 100.0 * float(r["t_comm"]) / float(r["t_total"]))
                          for r in rows if r["program"] == prog and r["data_set"] == ds))
            if not pts:
                continue
            xs = [p for p, _ in pts]
            ys = [y for _, y in pts]
            allp.update(xs)
            ax.plot(xs, ys, marker=MARKERS[prog], color=COLORS[ds], label=f"набор {ds}")
        if allp:
            ax.set_xticks(sorted(allp))
        ax.set_title(LABELS[prog])
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("доля коммуникаций в ядре, %")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Доля времени коммуникаций (профиль CG)")
    fig.tight_layout()
    fig.savefig(OUT / "comm_share.png", dpi=150)
    plt.close(fig)


def plot_weak():
    """Слабая масштабируемость: время и E_w = T_1 / T_p (объём работы на процесс постоянен)."""
    rows = {}
    for ds in DS_ORDER:
        for r in read_csv(REPORT / "weak_scaling" / f"weak_{ds}.csv"):
            rows.setdefault((ds, r["program"]), []).append((int(r["procs"]), float(r["t_total"])))
    if not rows:
        print("Нет данных слабой масштабируемости — пропуск.")
        return

    progs = [p for p in ("dot", "trans", "cg_full", "cg_simple")
             if any(k[1] == p for k in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in [(axes[0], "time"), (axes[1], "eff")]:
        for (ds, prog), pts in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if prog not in progs:
                continue
            pts = sorted(pts)
            ps = [p for p, _ in pts]
            t0 = pts[0][1]
            if kind == "time":
                ys = [t for _, t in pts]
                ax.plot(ps, ys, marker=MARKERS[prog], color=COLORS[ds],
                        label=f"{ds}: {LABELS[prog]}")
            else:
                ys = [t0 / t for _, t in pts]
                ax.plot(ps, ys, marker=MARKERS[prog], color=COLORS[ds],
                        label=f"{ds}: {LABELS[prog]}")
        if kind == "eff":
            ps = sorted({p for pts in rows.values() for p, _ in pts})
            ax.plot(ps, [1.0] * len(ps), "k--", lw=1, label="идеал 1.0")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("время, с" if kind == "time" else "эффективность E_w")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6)
    fig.suptitle("Слабая масштабируемость (объём работы на процесс постоянен)")
    fig.tight_layout()
    fig.savefig(OUT / "weak_scaling.png", dpi=150)
    plt.close(fig)


def plot_amdahl(data):
    """Экспериментальное ускорение vs предсказание закона Амдала."""
    per_prog = {}
    for (ds, prog, pn), r in data.items():
        per_prog.setdefault(prog, {})
        t = float(r["t_total"])
        per_prog[prog].setdefault(ds, {})[pn] = t
    fig, axes = plt.subplots(1, len(per_prog), figsize=(4.2 * len(per_prog), 3.8), squeeze=False)
    for ax, (prog, by_ds) in zip(axes[0], sorted(per_prog.items())):
        allp = set()
        for ds, pts in sorted(by_ds.items()):
            if 1 not in pts:
                continue
            t1 = pts[1]
            ps = sorted(pts)
            allp.update(ps)
            sp = [t1 / pts[p] for p in ps]
            ax.plot(ps, sp, marker=MARKERS[prog], color=COLORS[ds], label=f"набор {ds}")
            # оценка доли последовательной части: S_max из данных при максимальном p
            pmax = ps[-1]
            smax = t1 / pts[pmax]
            if smax < pmax:
                f = (pmax / smax - 1) / (pmax - 1)
                f = min(max(f, 0.0), 1.0)
                grid = [x for x in ps]
                ax.plot(grid, [1 / (f + (1 - f) / x) for x in grid], ":",
                        color=COLORS[ds], lw=1,
                        label=f"Амдал f={f:.3f} ({ds})")
        if allp:
            ps = sorted(allp)
            ax.plot(ps, ps, "k--", lw=1, label="идеал")
            ax.set_xticks(ps)
        ax.set_title(LABELS.get(prog, prog))
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("ускорение S(p)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6)
    fig.suptitle("Сравнение с законом Амдала")
    fig.tight_layout()
    fig.savefig(OUT / "amdahl.png", dpi=150)
    plt.close(fig)


def main():
    data = strong_data()
    plot_strong()
    plot_weak()
    if data:
        plot_amdahl(data)
    print(f"Графики сохранены в {OUT}:")
    for f in sorted(OUT.iterdir()):
        if f.suffix == ".png":
            print(f"  - {f.name}")


if __name__ == "__main__":
    main()
