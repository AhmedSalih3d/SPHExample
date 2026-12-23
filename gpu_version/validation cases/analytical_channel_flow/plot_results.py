"""Plot the channel results. Usage: python plot_results.py [runs folder]. Writes velocity.png, friction.png and convergence.png."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs"
SOLVERS = (("wcsph_SalihBC", "WCSPH", "tab:red", "o"), ("isph_UpdatedMDBC", "ISPH", "tab:orange", "s"))
TITLES = {"poiseuille": "Poiseuille (driven fluid)", "couette": "Couette (moving upper plate)"}


def read(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def rows_mean(rows, dx):
    eta = column(rows, "eta")
    layer = np.round(eta / dx - 0.5)
    return [np.array([column(rows, name)[layer == k].mean() for k in np.unique(layer)]) for name in ("eta", "u", "exact")]


def velocity():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    dual = [row for row in read(HERE / "results/dualsphysics_profiles.csv") if row["boundary"] == "mDBC no-slip" and row["dx"] == "0.04"]
    for ax, flow in zip(axes, TITLES):
        for solver, label, color, marker in SOLVERS:
            rows = read(RUNS / f"{flow}_{solver}_Re10_dx0.04/profiles.csv")
            for k, t in enumerate(sorted({row["t"] for row in rows}, key=float)):
                eta, u, exact = rows_mean([row for row in rows if row["t"] == t], 0.04)
                if solver.startswith("wcsph"):
                    ax.plot(np.r_[0, eta, 1], np.r_[0, exact, 1 if flow == "couette" else 0], "k", lw=1.4, label="Exact" if k == 0 else None)
                offset = 0 if solver.startswith("wcsph") else 1
                ax.plot(eta[offset::2], u[offset::2], marker, color=color, ms=5, mfc="none", label=label if k == 0 else None)
        if flow == "poiseuille":
            for k, t in enumerate(sorted({row["t"] for row in dual}, key=float)):
                part = [row for row in dual if row["t"] == t]
                ax.plot(column(part, "eta"), column(part, "u"), "x", color="tab:blue", ms=5, label="DualSPHysics (mDBC no-slip)" if k == 0 else None)
        ax.set(title=f"{TITLES[flow]}, Re = 10, 25 particles across", xlabel="position between the plates, y / H", ylabel="velocity / U", ylim=(-0.05, 1.35))
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "velocity.png", dpi=130)


def friction():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, flow in zip(axes, TITLES):
        for solver, label, color, marker in SOLVERS:
            rows = read(RUNS / f"{flow}_{solver}_Re10_dx0.02/friction.csv")
            if solver.startswith("wcsph"):
                ax.plot(column(rows, "t"), column(rows, "exact_upper"), "k", lw=1.6, label="Exact, upper plate")
                if flow == "couette":
                    ax.plot(column(rows, "t"), column(rows, "exact_lower"), "k--", lw=1.6, label="Exact, lower plate")
            for side in ("upper", "lower") if flow == "couette" else ("upper",):
                ax.plot(column(rows, "t")[::6], column(rows, side)[::6], marker, color=color, ms=5, mfc="none", label=label if side == "upper" else None)
        ax.set(title=f"{TITLES[flow]}, Re = 10, 50 particles across", xlabel="time, nu t / H^2", ylabel="wall friction / (rho nu U / H)", ylim=(0, 6 if flow == "couette" else None))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "friction.png", dpi=130)


def convergence():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    summary = read(RUNS / "summary.csv")
    for ax, flow in zip(axes, TITLES):
        for solver, label, color, marker in SOLVERS:
            for reynolds, style in (("1", ":"), ("10", "-"), ("100", "--")):
                rows = [row for row in summary if (row["flow"], f"{row['solver']}_{row['boundary']}", row["reynolds"]) == (flow, solver, reynolds)]
                ax.loglog(1 / column(rows, "dx"), 100 * column(rows, "velocity_rms"), style, marker=marker, color=color, label=f"{label}, Re = {reynolds}")
        if flow == "poiseuille":
            for boundary, marker in (("mDBC no-slip", "x"), ("DBC", "+")):
                rows = [row for row in read(HERE / "results/dualsphysics_summary.csv") if row["boundary"] == boundary]
                ax.loglog(1 / column(rows, "dx"), 100 * column(rows, "velocity_rms"), "-", marker=marker, color="tab:blue", label=f"DualSPHysics, {boundary}, Re = 10")
        ax.set(title=TITLES[flow], xlabel="particles across the channel", xticks=[25, 50, 100], xticklabels=["25", "50", "100"])
        ax.minorticks_off()
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("RMS velocity error, % of U")
    fig.tight_layout()
    fig.savefig(HERE / "convergence.png", dpi=130)


velocity()
friction()
convergence()
