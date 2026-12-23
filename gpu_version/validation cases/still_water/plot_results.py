"""Plot the still-water results. Usage: python plot_results.py [runs folder]. Writes pressure.png, field.png and performance.png."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs"
SOLVERS = (("wcsph", "wcsph", "WCSPH", "tab:red", "o"), ("isph", "isph", "ISPH", "tab:orange", "s"), ("dbc", "dbc", "Plain WCSPH (DBC)", "tab:purple", "^"),
           ("DBC", "dualsphysics_DBC", "DualSPHysics, DBC", "tab:cyan", "v"), ("mDBC 2022", "dualsphysics_mDBC_2022", "DualSPHysics, mDBC 2022", "tab:gray", "P"),
           ("mDBC no-slip", "dualsphysics_mDBC_no-slip", "DualSPHysics, mDBC no-slip", "tab:blue", "x"))
RHO_G = 1000 * 9.81


def final(folder, dx):
    return np.genfromtxt(RUNS / f"{folder}_dx{dx}/final.csv", delimiter=",", names=True)


def level(dx):
    """Half a spacing above the highest row of water at the start."""
    return {0.02: 0.48, 0.01: 0.49, 0.005: 0.495}[dx] + dx / 2


def pressure(dx=0.01):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    for ax, (_, folder, label, color, _) in zip(axes.flat, SOLVERS):
        frame = final(folder, dx)
        ax.plot(frame["pressure"] / 1000, frame["z"], ".", color=color, ms=2)
        ax.plot([RHO_G * level(dx) / 1000, 0], [0, level(dx)], "k", lw=1.4, label="Exact")
        ax.set(title=label, xlim=(-1, 8))
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("pressure [kPa]")
    for ax in axes[:, 0]:
        ax.set_ylabel("height [m]")
    fig.suptitle(f"Every water particle after 4 s, dx = {dx} m")
    fig.tight_layout()
    fig.savefig(HERE / "pressure.png", dpi=130)


def field(dx=0.01):
    fig, axes = plt.subplots(3, 2, figsize=(14, 6.6), sharex=True, sharey=True, layout="constrained")
    for ax, (_, folder, label, _, _) in zip(axes.flat, SOLVERS):
        frame = final(folder, dx)
        image = ax.scatter(frame["x"], frame["z"], c=100 * frame["speed"] / np.sqrt(9.81 * level(dx)), s=3, cmap="viridis", vmin=0, vmax=5)
        ax.set(title=label, aspect="equal")
    fig.colorbar(image, ax=axes, label="false current, % of sqrt(g D)", extend="max", shrink=0.8)
    fig.savefig(HERE / "field.png", dpi=130)


def performance():
    with open(RUNS / "summary.csv") as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for solver, _, label, color, marker in SOLVERS:
        part = [row for row in rows if row["solver"] == solver]
        get = lambda name: np.array([float(row[name]) for row in part])
        axes[0].loglog(get("particles"), get("seconds"), marker=marker, color=color, label=label)
        axes[1].loglog(get("particles"), 100 * get("pressure_rms"), marker=marker, color=color, label=label)
        axes[2].loglog(get("particles"), 100 * get("velocity_rms"), marker=marker, color=color, label=label)
    for ax, title in zip(axes, ("Solving time for 4 s of still water [s]", "RMS pressure error [% of rho g D]", "RMS false current [% of sqrt(g D)]")):
        ax.set(title=title, xlabel="particles", xticks=[3027, 11250, 43235], xticklabels=["3,027", "11,250", "43,235"])
        ax.minorticks_off()
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "performance.png", dpi=130)


pressure()
field()
performance()
