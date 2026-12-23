"""Run the DualSPHysics cylinder (examples/mdbc/05_FlowCylinder, no-slip mDBC) in the tank of CylinderFlow.jl.

    python dualsphysics_benchmark.py C:/DualSPHysics_v6.0 [work folder] [reynolds:particles_per_diameter[:tank] ...]

Only the tank size, particle spacing, viscosity, duration and output interval of the distributed case change.
Forces come from the DualSPHysics tool ComputeForces. Writes results/dualsphysics.csv. Needs numpy (Windows, NVIDIA GPU).
"""
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

D = 0.2


def replace(text, pattern, new):
    text, count = re.subn(pattern, new, text)
    if count == 0:
        raise ValueError(f"The DualSPHysics case does not contain {pattern}")
    return text


def main():
    root = Path(sys.argv[1])
    work = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="dualsphysics_"))
    cases = [tuple(int(v) for v in (a + ":1").split(":")[:3]) for a in sys.argv[3:]] or [(20, 20, 1), (100, 20, 1)]
    tools = root / "bin/windows"
    work.mkdir(parents=True, exist_ok=True)
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    rows = []
    for reynolds, n, tank in cases:
        dp, diameters = D / n, 30 if reynolds < 47 else 120
        text = (root / "examples/mdbc/05_FlowCylinder/CaseFlowFrCylinder_Re200_NS_Def.xml").read_text(encoding="utf-8")
        for pattern, new in ((r'definition dp="[\d.]+"', f'definition dp="{dp:g}"'),
                             (r'<pointmin [^>]*/>', f'<pointmin x="{-3 * tank}" y="0" z="{-4 * tank}" />'), (r'<pointmax [^>]*/>', f'<pointmax x="{5 * tank}" y="0" z="{4 * tank}" />'),
                             (r'xini="-0.510" xsize="2.520" zsize="2.000"', f'xini="{-8 * D * tank:g}" xsize="{25 * D * tank:g}" zsize="{20 * D * tank:g}"'),
                             (r'xoversize="0.090"', f'xoversize="{18 * dp:g}"'),
                             (r'key="Visco" value="[^"]*"', f'key="Visco" value="{D / reynolds:g}"'),
                             (r'key="TimeMax" value="[^"]*"', f'key="TimeMax" value="{diameters * D:g}"'),
                             (r'key="TimeOut" value="[^"]*"', f'key="TimeOut" value="{0.5 * D:g}"')):
            text = replace(text, pattern, new)
        name = f"Re{reynolds}_n{n}" + (f"_tank{tank}" if tank != 1 else "")
        out = work / name
        if not (out / "Run.out").exists():
            shutil.rmtree(out, ignore_errors=True)
            (work / f"{name}_Def.xml").write_text(text, encoding="utf-8")
            subprocess.run([tools / "GenCase_win64.exe", work / f"{name}_Def", out / name, "-save:all"], check=True)
            subprocess.run([tools / "DualSPHysics6.0_win64.exe", "-gpu", out / name, out], check=True)
        log = (out / "Run.out").read_text(errors="ignore")
        number = lambda label: float(re.search(label + r"\.*: *([\d.,]+)", log)[1].replace(",", ""))
        subprocess.run([tools / "ComputeForces_win64.exe", "-dirdata", out / "data", "-onlymk:10", f"-viscolam:{D / reynolds:g}",
                        "-savecsv", out / "force"], check=True)
        path = next(out.glob("force*.csv"))
        lines = path.read_text().splitlines()
        head = next(i for i, line in enumerate(lines) if "ForceFluid.x" in line)
        names = [re.sub(r"\s*\[.*", "", part).strip() for part in lines[head].split(";")]
        data = np.array([[float(v) for v in line.split(";")[:len(names)] if v.strip()] for line in lines[head + 1:] if line.count(";") > 3])
        time = data[:, next(i for i, a in enumerate(names) if a.lower().startswith("time"))] / D
        scale = 2 / (1000 * D)
        drag, lift = scale * data[:, names.index("ForceFluid.x")], scale * data[:, names.index("ForceFluid.z")]
        np.savetxt(out / "history.csv", np.c_[time, drag, lift], delimiter=",", header="time,cd,cl", comments="")
        late = time > 2 * diameters / 3
        t, d, l = time[late], drag[late], lift[late] - lift[late].mean()
        up = [t[i] - l[i] * (t[i + 1] - t[i]) / (l[i + 1] - l[i]) for i in range(len(l) - 1) if l[i] < 0 <= l[i + 1]]
        shedding = reynolds > 47 and len(up) > 2
        rows.append(dict(boundary="mDBC no-slip", reynolds=reynolds, n=n, tank=tank, particles=int(number("Particles of simulation \\(initial\\)")),
                         steps=int(number("Steps of simulation")), seconds=number("Total Runtime"), cd=d.mean(), lift_rms=l.std(),
                         strouhal=(len(up) - 1) / (up[-1] - up[0]) if shedding else "NaN"))
        print(rows[-1], flush=True)
        with open(results / "dualsphysics.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
