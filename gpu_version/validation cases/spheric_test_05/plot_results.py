"""Plot the wet-bed dam break. Usage: python plot_results.py [runs folder].
Writes comparison_d18.png, comparison_d38.png and definitions.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs"
SOLVERS = (("julia_dbc", "This solver, DBC", "tab:red"), ("julia_wcsph", "This solver, WCSPH", "tab:orange"), ("dualsphysics_DBC", "DualSPHysics, DBC", "tab:blue"))
SPACINGS = (0.002, 0.001)
TIMES = {18: (0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531), 38: (0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531, 0.593)}


def table(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)


def photograph(ax, depth, k, profile):
    """Digitised points, the surface measured from them, and grey where the outline is multi-valued."""
    points = np.loadtxt(HERE / "reference" / f"d{depth}_{k}") / 100
    ax.plot(points[:, 0], 1000 * points[:, 1], "k.", ms=3.5, label="Photograph, digitised outline")
    ax.plot(profile["x"], 1000 * profile["measured"], "k", lw=1.1, label="Photograph, water connected to the bed")
    multi = profile["multi"] if profile["multi"].dtype == bool else profile["multi"] == "true"
    ax.fill_between(profile["x"], 0, 160, where=multi, color="0.85", lw=0, label="Outline multi-valued")
    ax.set(xlim=(0.38, 1.04), ylim=(0, 130))
    ax.grid(alpha=0.3)


def comparison(depth):
    times = TIMES[depth]
    fig, axes = plt.subplots(len(times), len(SPACINGS), figsize=(15, 1.9 * len(times) + 1), sharex=True, sharey=True, squeeze=False)
    for column, dx in enumerate(SPACINGS):
        for number, (folder, label, color) in enumerate(SOLVERS):
            profile = table(RUNS / f"{folder}_d{depth}_dx{dx}/profiles.csv")
            for k, ax in enumerate(axes[:, column], start=1):
                part = profile[profile["snapshot"] == k]
                if number == 0:
                    photograph(ax, depth, k, part)
                    ax.text(0.99, 0.9, f"t = {times[k - 1]} s", transform=ax.transAxes, ha="right", va="top")
                ax.plot(part["x"], 1000 * part["simulated"], color=color, lw=1.1, label=label)
        axes[0, column].set_title(f"dx = {1000 * dx:g} mm")
        axes[-1, column].set_xlabel("distance from the back wall [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("height [mm]")
    axes[0, 0].legend(fontsize=7, ncol=2, loc="upper center")
    fig.suptitle(f"Bed of {depth} mm: top of the water that is connected to the bed")
    fig.tight_layout()
    fig.savefig(HERE / f"comparison_d{depth}.png", dpi=110)


def definitions(dx=0.002):
    """The particles of one photograph per bed depth with the two definitions of the surface."""
    cases = ((18, 6), (38, 7))
    fig, axes = plt.subplots(len(cases), 2, figsize=(17, 4.3 * len(cases)), sharex=True, sharey=True, squeeze=False)
    for row, (depth, k) in zip(axes, cases):
        for ax, (folder, label, _) in zip(row, SOLVERS[:2]):
            frame = table(RUNS / f"{folder}_d{depth}_dx{dx}/frames/snapshot_{k}.csv")
            water = frame["water"] if frame["water"].dtype == bool else frame["water"] == "true"
            profile = table(RUNS / f"{folder}_d{depth}_dx{dx}/profiles.csv")
            profile = profile[profile["snapshot"] == k]
            ax.plot(frame["x"][water], 1000 * frame["y"][water], ".", color="0.6", ms=1.2)
            ax.plot(profile["x"], 1000 * profile["gap2"], color="tab:green", lw=0.9, label="Column, gap 2 dx")
            ax.plot(profile["x"], 1000 * profile["simulated"], color="tab:red", lw=1.3, label="Column, gap 3 dx (used)")
            ax.plot(profile["x"], 1000 * profile["kernel"], color="tab:blue", lw=1.0, ls="--", label="Kernel sum = 0.5")
            ax.set(title=f"{label}, bed {depth} mm, t = {TIMES[depth][k - 1]} s, dx = {1000 * dx:g} mm", xlim=(0.38, 1.04), ylim=(0, 130))
    for ax in axes[:, 0]:
        ax.set_ylabel("height [mm]")
    for ax in axes[-1]:
        ax.set_xlabel("distance from the back wall [m]")
    axes[0, 0].legend(fontsize=8, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(HERE / "definitions.png", dpi=110)


for depth in TIMES:
    comparison(depth)
definitions()
