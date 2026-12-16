"""Read the two solver logs and sample their exported particle fields for ParaView."""

import csv
import math
import re
from dataclasses import dataclass

import h5py
import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOLegacy import vtkPolyDataReader


@dataclass(frozen=True)
class WaveCase:
    periods: int
    layers: int
    particles: int
    fluid: int
    period: float = 7.6
    dt: float = 0.19

    @property
    def dp(self):
        return 40.0 / self.layers

    @property
    def frames(self):
        return self.periods * 40 + 1

    @property
    def end(self):
        return self.periods * self.period

    @property
    def window(self):
        # Exclude travel time and the two-period piston ramp.
        return 10 if self.periods == 25 else 2


FULL = WaveCase(25, 133, 151083, 142576)
QUICK = WaveCase(8, 67, 40495, 36180)


def field(log, pattern, cast=float):
    match = re.search(pattern, log, re.MULTILINE)
    if not match:
        raise ValueError(f"Missing log field matching {pattern}")
    return cast(match[1].replace(",", "")) if cast != str else match[1]


def solver_metrics(case, out, ref):
    sph = (out / "SimulationOutput.log").read_text(encoding="utf-8")
    dual = (ref / "Run.out").read_text(errors="replace")
    if "Finished execution (code=0)" not in dual or "GPU live-buffer memory (final," not in sph:
        raise ValueError("Both simulations must finish before plotting")
    checks = [
        (field(sph, r"Total number of particles: (\d+)"), case.particles),
        (field(sph, r"Type Fluid\s*:\s*(\d+)"), case.fluid),
        (field(sph, r"dx: Float32 ([\d.]+)"), case.dp),
        (field(sph, rf"^Part_{case.frames-1:04d}\s+([\d.]+)"), case.end),
        (field(dual, r"^CaseNp=([\d,]+)"), case.particles),
        (field(dual, r"^CaseNfluid=([\d,]+)"), case.fluid),
        (field(dual, r"^Dp=([\d.]+)"), case.dp),
        (field(dual, r"^TimeMax=([\d.]+)"), case.end),
        (field(dual, r"^TimePart=([\d.]+)"), case.dt),
        (field(dual, r"^Excluded particles\.+:\s*([\d,]+)"), 0),
    ]
    for actual, expected in checks:
        tolerance = 0.001 if expected == case.end else 1e-6
        if not math.isclose(actual, expected, abs_tol=tolerance):
            raise ValueError(f"Mismatched benchmark logs: {actual} vs expected {expected}")
    final = sph.split("GPU live-buffer memory (final,")[-1]
    result = {
        "particles": case.particles,
        "fluid_particles": case.fluid,
        "dp_m": case.dp,
        "duration_s": case.end,
        "frames": case.frames,
        "sph_gpu": field(sph, r"^GPU: ([^,]+)", str),
        "dual_gpu": field(dual, r'^Device (?:selected|default): \d+ "([^"]+)"', str),
        "sph_runtime_s": field(sph, r"Simulation took ([\d.]+)"),
        "dual_runtime_s": field(dual, r"^Simulation Runtime\.+:\s*([\d.]+)"),
        "sph_steps": field(sph, r"Solver throughput: .*\((\d+) steps\)", int),
        "dual_steps": field(dual, r"^Steps of simulation\.+:\s*([\d,]+)", int),
        "sph_final_live_bytes": field(final, r"GPU accounted buffers total: (\d+)", int),
        "dual_reported_gpu_bytes": field(dual, r"^GPU Memory\.+:\s*([\d,]+)", int),
    }
    if result["sph_gpu"] != result["dual_gpu"]:
        raise ValueError("The GPU models do not match")
    result["dual_minus_sph_s"] = result["dual_runtime_s"] - result["sph_runtime_s"]
    result["dual_over_sph_runtime"] = result["dual_runtime_s"] / result["sph_runtime_s"]
    return result


def rmse(a, b):
    return float(np.sqrt(np.mean(np.square(a - b))))


def gauge_metrics(case, sph, dual, theory):
    for rows, spacing in [(sph, case.dt), (dual, case.dt), (theory, 2 * case.dt)]:
        expected = np.arange(round(case.end / spacing) + 1) * spacing
        if len(rows) != len(expected) or not np.allclose(np.array(rows)[:, 0], expected, atol=0.001, rtol=0):
            raise ValueError(f"Expected {len(expected)} gauge samples at {spacing} s intervals")
    a, b, target = (np.array(rows).T for rows in (sph, dual, theory))
    # Sample both solvers on the theory timestamps, avoiding interpolation of the crests.
    t, eta = target[:, -case.window * 20 - 1:]
    sa = np.interp(t, *a)
    sb = np.interp(t, *b)
    common = np.arange(case.frames) * case.dt
    diff = np.interp(common, *a) - np.interp(common, *b)
    return {
        "gauge_pair_rmse_m": rmse(diff, 0),
        "gauge_pair_max_abs_m": float(np.max(np.abs(diff))),
        "theory_window_start_s": float(t[0]),
        "sph_stokes_rmse_m": rmse(sa, eta),
        "dual_stokes_rmse_m": rmse(sb, eta),
    }, list(zip(common, diff))


def field_sample(case, points, velocity, pressure, density, vertical):
    """Fluid kinetic energy per metre of flume and normalized pressure at (0, -6)."""
    if len(points) != case.fluid:
        raise ValueError(f"Expected {case.fluid} fluid particles, found {len(points)}")
    mass = 1000 * case.dp**2
    energy = 0.5 * mass * np.einsum("ij,ij->", velocity, velocity, dtype=np.float64)
    h = 1.3 * math.sqrt(2) * case.dp
    near = (np.abs(points[:, 0]) < 2 * h) & (np.abs(points[:, vertical] + 6) < 2 * h)
    q = np.hypot(points[near, 0], points[near, vertical] + 6) / h
    weights = np.maximum(1 - q / 2, 0)**4 * (1 + 2*q) / density[near]
    if not np.any(weights > 0):
        raise ValueError("No fluid support at the pressure probe")
    probe = np.average(pressure[near], weights=weights)
    if not np.isfinite(energy) or not np.isfinite(probe):
        raise ValueError("Invalid pressure or kinetic energy")
    return float(probe) / 1000, float(energy) / 1e6


def local_residual(points, velocity, pressure):
    """Particle RMS after removing an affine flow and pressure in each 2 m square."""
    x, z = points[:, 0], points[:, 1]
    keep = (x >= -140) & (x < 0) & (z >= -35) & (z < -5)
    x, z = x[keep].astype(float) + 140, z[keep].astype(float) + 35
    cells = (x // 2 * 15 + z // 2).astype(int)
    basis = np.array([np.ones_like(x), x % 2 - 1, z % 2 - 1])
    values = np.column_stack((velocity[keep, :2], pressure[keep] / 1000)).astype(float)

    def sums(v):
        return np.bincount(cells, v, minlength=70 * 15)

    # Solve one three-parameter fit per cell for each of u, w and p.
    gram = np.array([[sums(a*b) for b in basis] for a in basis]).transpose(2, 0, 1)
    rhs = np.array([[sums(a*b) for b in values.T] for a in basis]).transpose(2, 0, 1)
    fit = np.linalg.solve(gram, rhs)
    residual = values - np.einsum("ij,jik->jk", basis, fit[cells])
    mse = np.mean(residual**2, axis=0)
    return np.sqrt(mse[0] + mse[1]), np.sqrt(mse[2])


def residual_history(case, path):
    with h5py.File(path, "r") as f:
        root = f["VTKHDF/Particles"]
        offsets = root["Steps/PointOffsets"][:].ravel()
        counts = root["NumberOfPoints"][:].ravel()
        times = root["Steps/Values"][:].ravel()
        if (len(times) != case.frames or not np.all(counts == case.particles)
                or not np.allclose(times, np.arange(case.frames) * case.dt, atol=0.001, rtol=0)):
            raise ValueError(f"Incompatible output in {path}")
        fields = root["PointData"]
        rows = []
        for i in range(0, case.frames, 5):
            sl = slice(int(offsets[i]), int(offsets[i]) + case.particles)
            fluid = fields["Type"][sl] == 1
            v, p = local_residual(root["Points"][sl][fluid], fields["Velocity"][sl][fluid],
                                  fields["Pressure"][sl][fluid])
            rows.append((times[i], v, p))
        return np.array(rows).T


def diagnostics(case, path, files):
    # Process one frame at a time. VTKHDF uses XY, PartVTK uses XZ.
    reader = vtkPolyDataReader()
    reader.ReadAllScalarsOn()
    reader.ReadAllVectorsOn()
    samples = []
    with h5py.File(path, "r") as f:
        root = f["VTKHDF/Particles"]
        offsets = root["Steps/PointOffsets"][:].ravel()
        counts = root["NumberOfPoints"][:].ravel()
        fields = root["PointData"]
        if len(offsets) != case.frames or not np.all(counts == case.particles):
            raise ValueError("Incomplete particle output")
        for i, file in enumerate(files):
            sl = slice(int(offsets[i]), int(offsets[i] + counts[i]))
            fluid = fields["Type"][sl] == 1
            points, velocity = root["Points"][sl][fluid], fields["Velocity"][sl][fluid]
            sph = field_sample(case, points, velocity, fields["Pressure"][sl][fluid], fields["Density"][sl][fluid], 1)
            sph_floor = floor_speed_rms(points, velocity, 1)
            reader.SetFileName(str(file))
            reader.Update()
            data = reader.GetOutput()
            arrays = data.GetPointData()
            points, velocity = vtk_to_numpy(data.GetPoints().GetData()), vtk_to_numpy(arrays.GetArray("Vel"))
            dual = field_sample(case, points, velocity, vtk_to_numpy(arrays.GetArray("Press")),
                                vtk_to_numpy(arrays.GetArray("Rhop")), 2)
            samples.append((*sph, *dual, sph_floor, floor_speed_rms(points, velocity, 2)))
    return np.array(samples).T


def floor_speed_rms(points, velocity, vertical):
    """RMS speed in the bottom 3 m between x = -140 m and the gauge."""
    x, z = points[:, 0], points[:, vertical]
    strip = velocity[(x >= -140) & (x < 0) & (z >= -40) & (z < -37)]
    if not len(strip):
        raise ValueError("No fluid in the floor sampling region")
    return float(np.sqrt(np.einsum("ij,ij->", strip, strip, dtype=np.float64) / len(strip)))


def write_summary(out, metrics):
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
