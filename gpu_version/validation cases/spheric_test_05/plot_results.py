"""Plot the wet-bed dam break. Usage: python plot_results.py [runs folder] [--particles]. --particles draws only the particle pictures.
Writes comparison_d18.png, comparison_d38.png, definitions.png, particles_wcsph_d18.png and particles_wcsph_d38.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FOLDERS = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
RUNS = Path(FOLDERS[0]) if FOLDERS else HERE / "runs"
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


def particles(depth, dx=0.001, folder="julia_wcsph", speed_max=2.0):
    """The water particles of the WCSPH run at every photograph, coloured by speed, under the digitised points."""
    times = TIMES[depth]
    frames = [table(RUNS / f"{folder}_d{depth}_dx{dx}/frames/snapshot_{k}.csv") for k in range(1, len(times) + 1)]
    outlines = [np.loadtxt(HERE / "reference" / f"d{depth}_{k}") / 100 for k in range(1, len(times) + 1)]
    mismatch = max(abs(frame["time"][0] - t) for frame, t in zip(frames, times))
    inside = [(frame["x"] >= 0.38) & (frame["x"] <= 1.04) for frame in frames]
    # The axis follows the photographs and the bulk of the water, not single drops.
    top = max(max(points[:, 1].max() for points in outlines), max(np.percentile(frame["y"][frame["water"] & near], 99) for frame, near in zip(frames, inside)))
    top, bed = np.ceil(1.08 * top / 0.01) * 0.01, -6 * dx
    width = 16.0
    height = width * 0.86 * (top - bed) / 0.66
    fig, axes = plt.subplots(len(times), 1, figsize=(width, len(times) * (height + 0.25) + 1.6), sharex=True, layout="constrained")
    for ax in axes:
        ax.set(xlim=(0.38, 1.04), ylim=(bed, top), aspect="equal", ylabel="height [m]")
    fig.canvas.draw()
    # A marker as wide as one particle spacing: points per metre of the axes, times dx.
    size = (72 * axes[0].get_window_extent().width / fig.dpi / 0.66 * dx) ** 2
    for ax, frame, near, points, t in zip(axes, frames, inside, outlines, times):
        water = frame["water"] & near
        ax.scatter(frame["x"][~frame["water"]], frame["y"][~frame["water"]], s=size, c="0.82", lw=0, rasterized=True)
        image = ax.scatter(frame["x"][water], frame["y"][water], s=size, c=frame["speed"][water], cmap="viridis", vmin=0, vmax=speed_max, lw=0, rasterized=True)
        ax.plot(points[:, 0], points[:, 1], "o", ms=4.5, mfc="k", mec="w", mew=0.7)
        cut = frame["y"][water][frame["y"][water] > top]
        note = f"\n{len(cut)} water particles above the axis, up to {cut.max():.2f} m" if len(cut) else ""
        ax.text(0.995, 0.95, f"t = {t} s" + note, transform=ax.transAxes, ha="right", va="top",
                bbox=dict(fc="w", ec="0.7", lw=0.5))
    axes[-1].set_xlabel("distance from the back wall [m]")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="k", mec="w", mew=0.7, label="Photograph, digitised outline (Janosi et al. 2004)"),
               plt.Line2D([], [], ls="", marker="o", ms=5, color="tab:green", label="Water particles, one spacing wide, coloured by speed"),
               plt.Line2D([], [], ls="", marker="o", ms=5, color="0.82", label="Bed and gate particles")]
    axes[0].legend(handles=handles, loc="center right", fontsize=9)
    fig.colorbar(image, ax=axes, location="bottom", label="speed [m/s]", extend="max", shrink=0.4, aspect=40, pad=0.01)
    fig.suptitle(f"This solver, WCSPH (SalihBC + ConservativePressure), dx = {1000 * dx:g} mm, bed {depth} mm, gate ramp 0.08 s.\n"
                 "Equal scales. The axis ends above the bulk of the water; the panels state how many particles lie above it.")
    fig.savefig(HERE / f"particles_wcsph_d{depth}.png", dpi=100)
    speeds = np.concatenate([frame["speed"][frame["water"] & near] for frame, near in zip(frames, inside)])
    print(f"bed {depth} mm: largest difference between frame and photograph time {mismatch:.2e} s, top of axis {top:.2f} m, "
          f"speed 99.9 % {np.percentile(speeds, 99.9):.2f} m/s, max {speeds.max():.2f} m/s, {100 * (speeds > speed_max).mean():.3f} % above the scale")


if "--particles" not in sys.argv:
    for depth in TIMES:
        comparison(depth)
    definitions()
for depth in TIMES:
    particles(depth)
