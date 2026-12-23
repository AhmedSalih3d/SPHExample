"""Plot the cylinder results. Usage: python plot_results.py [runs folder] [DualSPHysics folder]. Writes field.png, forces.png, drag.png and wall_test.png."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np

HERE = Path(__file__).parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs"
DUAL = Path(sys.argv[2]) if len(sys.argv) > 2 else RUNS
SOLVERS = (("wcsph_SalihBC", "WCSPH", "tab:red"), ("isph_UpdatedMDBC", "ISPH, mirrored wall", "tab:orange"))


def rows(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def table(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def finest(solver, reynolds):
    found = [n for n in (40, 20, 10) if (RUNS / f"{solver}_Re{reynolds}_n{n}/field.csv").exists()]
    return found[0]


def field():
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.4), sharex=True, sharey=True, layout="constrained")
    for line, reynolds in zip(axes, (20, 100)):
        for ax, (solver, label, _) in zip(line, SOLVERS):
            n = finest(solver, reynolds)
            f = table(RUNS / f"{solver}_Re{reynolds}_n{n}/field.csv")
            image = ax.scatter(f["x"], f["y"], c=np.hypot(f["u"], f["v"]), s=30 / n, cmap="turbo", vmin=0, vmax=1.4, linewidths=0)
            ax.add_patch(plt.Circle((0, 0), 0.5, color="0.3"))
            ax.set(title=f"{label}, Re = {reynolds}, {n} particles per diameter", aspect="equal", xlim=(-2, 9), ylim=(-3, 3))
    fig.colorbar(image, ax=axes, label="speed / U", shrink=0.8)
    fig.savefig(HERE / "field.png", dpi=130)


def forces():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for solver, label, color in SOLVERS:
        n = finest(solver, 20)
        h = table(RUNS / f"{solver}_Re20_n{n}/history.csv")
        axes[0].plot(h["time"], h["cd_pressure"] + h["cd_viscous"], color=color, label=f"{label}, {n} per diameter")
        h = table(RUNS / f"{solver}_Re100_n{finest(solver, 100)}/history.csv")
        axes[1].plot(h["time"], h["cd_pressure"] + h["cd_viscous"], color=color, label=label)
        axes[2].plot(h["time"], h["cl_pressure"] + h["cl_viscous"], color=color, label=label)
    for ax, reynolds, name in ((axes[0], 20, "cd"), (axes[1], 100, "cd"), (axes[2], 100, "cl")):
        path = DUAL / f"Re{reynolds}_n20/mirrored.csv"
        if path.exists():
            h = table(path)
            ax.plot(h["time"], h[name + "_pressure"] + h[name + "_viscous"], color="tab:blue", lw=1, label="DualSPHysics, mDBC no-slip, 20 per diameter", zorder=0)
    axes[0].axhspan(2.00, 2.05, color="k", alpha=0.35, lw=0, label="Published, unlimited stream")
    axes[1].axhspan(1.33, 1.35, color="k", alpha=0.35, lw=0, label="Published, unlimited stream")
    for sign in (-1, 1):
        axes[2].axhspan(*sorted((sign * 0.332, sign * 0.339)), color="k", alpha=0.35, lw=0, label="Published peaks" if sign == 1 else None)
    axes[0].set(title="Drag, Re = 20", ylim=(1.5, 3.5))
    axes[1].set(title="Drag, Re = 100", ylim=(0.8, 2.2))
    axes[2].set(title="Lift, Re = 100", ylim=(-0.8, 0.8))
    for ax in axes:
        ax.set_xlabel("time, U t / D")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(HERE / "forces.png", dpi=130)


def drag():
    """Pressure and friction drag at Re = 20 for every resolution and for the larger tank."""
    data = [r for r in rows(HERE / "results/summary.csv") if r["reynolds"] == "20" and r["h_over_dx"] == "1.5" and (r["solver"], r["boundary"]) != ("wcsph", "UpdatedMDBC")]
    reference = [r for r in rows(HERE / "results/body_fitted.csv") if float(r["reynolds"]) == 20][-1]
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    names = {"wcsph": "WCSPH", "isph": "ISPH"}
    walls = {"SalihBC": "", "UpdatedMDBC": "", "NoMDBC": "\nplain wall"}
    bars = [(f"{names[r['solver']]}\n{r['n']} per D{walls[r['boundary']]}" + ("\ndouble tank" if float(r["tank"]) == 2 else ""),
             float(r["cd_pressure"]), float(r["cd_viscous"])) for r in sorted(data, key=lambda r: (r["solver"], r["boundary"], float(r["tank"]), int(r["n"])))]
    bars.append(("Body-fitted\nunlimited", float(reference["cd_pressure"]), float(reference["cd_viscous"])))
    labels, pressure, friction = zip(*bars)
    ax.bar(labels, pressure, color="tab:blue", label="pressure")
    ax.bar(labels, friction, bottom=pressure, color="tab:orange", label="friction")
    ax.axhspan(2.00, 2.05, color="k", alpha=0.35, lw=0, label="Published total, unlimited stream")
    ax.set(ylabel="drag coefficient", title="Re = 20", ylim=(0, 3))
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="upper right", ncol=3)
    fig.savefig(HERE / "drag.png", dpi=130)


def wall_test():
    """Effect of the tank on the drag, and drag against wake length for each wall and formulation, at Re = 20."""
    data = [r for r in rows(HERE / "results/summary.csv") if r["reynolds"] == "20" and r["n"] == "20"]
    dual = [r for r in rows(HERE / "results/dualsphysics_forces.csv") if r["reynolds"] == "20"]
    pick = lambda **want: [r for r in data if all(r[key] == value for key, value in want.items())]
    corrected = pick(solver="wcsph", boundary="SalihBC", conservative_pressure="true")
    mirrored = pick(solver="isph", boundary="UpdatedMDBC")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    for label, part, color, marker in (("WCSPH, SalihBC", corrected, "tab:red", "o"), ("ISPH, UpdatedMDBC", mirrored, "tab:orange", "s"),
                                       ("DualSPHysics, mDBC no-slip", dual, "tab:blue", "x")):
        axes[0].plot([float(r["tank"]) for r in part], [float(r["cd"]) for r in part], "-", marker=marker, ms=9, color=color, label=label)
        axes[1].plot([float(r["wake_length"]) for r in part if float(r["tank"]) == 1], [float(r["cd"]) for r in part if float(r["tank"]) == 1], marker, ms=10, color=color, label=label)
    for label, part, color, marker in (("WCSPH, UpdatedMDBC", pick(solver="wcsph", boundary="UpdatedMDBC", conservative_pressure="true"), "tab:green", "D"),
                                       ("WCSPH, UpdatedMDBC, no pressure correction", pick(boundary="UpdatedMDBC", solver="wcsph", conservative_pressure="false"), "tab:green", "x"),
                                       ("WCSPH, SalihBC, no pressure correction", pick(boundary="SalihBC", conservative_pressure="false"), "tab:red", "x"),
                                       ("ISPH, plain wall", pick(boundary="NoMDBC"), "tab:purple", "s")):
        axes[1].plot([float(r["wake_length"]) for r in part], [float(r["cd"]) for r in part], marker, ms=10, color=color, label=label)
    axes[0].axhspan(2.00, 2.05, color="k", alpha=0.3, lw=0, label="Published, no side walls")
    axes[0].set(title="Moving the side walls away must lower the drag towards the published value", xlabel="tank size", ylabel="drag coefficient", xticks=[1, 2], xticklabels=["20 D wide", "40 D wide"], xlim=(0.8, 2.2), ylim=(1.9, 2.35))
    axes[1].axvspan(0.92, 0.94, color="k", alpha=0.3, lw=0, label="Published wake length")
    axes[1].set(title="A drag that looks right with the wrong wake (tank 20 D wide)", xlabel="wake length / D", ylabel="drag coefficient", xlim=(0.6, 1.9), ylim=(1.9, 2.35))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(HERE / "wall_test.png", dpi=130)


if RUNS.exists():
    field()
    forces()
drag()
wall_test()
