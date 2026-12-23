"""Run DualSPHysics examples/mdbc/02_Poiseuille unchanged and compare it with the exact solution.

    python dualsphysics_benchmark.py C:/DualSPHysics_v6.0 [work folder]

Writes results/dualsphysics_summary.csv and results/dualsphysics_profiles.csv. Needs numpy and an NVIDIA GPU (Windows).
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CASES = [("mDBC no-slip", 0.04, "CasePoiseuille_NS_LR_Def"), ("mDBC no-slip", 0.01, "CasePoiseuille_NS_HR_Def"),
         ("DBC", 0.04, "CasePoiseuilleLR_Def"), ("DBC", 0.01, "CasePoiseuilleHR_Def")]
VISCOSITY = 0.1
SNAPSHOTS = (0.01, 0.05, 0.1, 0.2, 0.5)


def exact_poiseuille(eta, t):
    n = np.arange(1, 800, 2)[:, None]
    return 4 * eta * (1 - eta) - 32 / np.pi**3 * np.sum(np.sin(n * np.pi * eta) * np.exp(-(n * np.pi) ** 2 * t) / n**3, axis=0)


def main():
    root = Path(sys.argv[1])
    work = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="dualsphysics_"))
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    tools, source = root / "bin/windows", root / "examples/mdbc/02_Poiseuille"
    summary, profiles = [], []
    for boundary, dp, name in CASES:
        out = work / name
        if not (out / "csv").is_dir():
            subprocess.run([tools / "GenCase_win64.exe", source / name, out / name, "-save:all"], check=True)
            subprocess.run([tools / "DualSPHysics6.0_win64.exe", "-gpu", out / name, out], check=True)
            subprocess.run([tools / "PartVTK_win64.exe", "-dirdata", out / "data", "-savecsv", out / "csv/f",
                            "-onlytype:-all,+fluid", "-vars:-all,+vel"], check=True)
        errors, waiting = [], list(SNAPSHOTS)
        for path in sorted((out / "csv").glob("f_*.csv")):
            with open(path) as file:
                file.readline()
                t = VISCOSITY * float(file.readline().split(";")[0])
            if t < 0.0025:
                continue
            data = np.genfromtxt(path, delimiter=";", skip_header=4, usecols=(2, 3))
            eta, u = data[:, 0] + 0.5, data[:, 1]
            exact = exact_poiseuille(np.clip(eta, 0, 1), t)
            errors.append(np.sqrt(np.mean((u - exact) ** 2)))
            if waiting and t >= waiting[0] - 1e-6:
                waiting.pop(0)
                for row in np.unique(np.round(eta / dp - 0.5)):
                    inside = np.round(eta / dp - 0.5) == row
                    profiles.append((boundary, dp, t, eta[inside].mean(), u[inside].mean(), exact[inside].mean()))
        summary.append((boundary, dp, np.sqrt(np.mean(np.square(errors))), errors[-1]))
        print(*summary[-1])
    for name, header, rows in (("summary", "boundary,dx,velocity_rms,velocity_rms_final", summary),
                               ("profiles", "boundary,dx,t,eta,u,exact", profiles)):
        with open(results / f"dualsphysics_{name}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header.split(","))
            writer.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in rows])


if __name__ == "__main__":
    main()
