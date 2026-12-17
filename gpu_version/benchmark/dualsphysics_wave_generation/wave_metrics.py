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
GRAVITY = 9.81
DEPTH = 40.0
WAVE_HEIGHT = 3.0


def solve_wavelength(g=GRAVITY, depth=DEPTH, period=7.6):
    omega = 2.0 * math.pi / period
    target = omega * omega * depth / g
    q = max(target, math.sqrt(target))
    for _ in range(30):
        t = math.tanh(q)
        sech = 1.0 / math.cosh(q)
        delta = (q * t - target) / (t + q * sech * sech)
        q -= delta
        if abs(delta) <= 1e-13:
            break
    return 2.0 * math.pi * depth / q


def piston_distance(case, g=GRAVITY, depth=DEPTH):
    wavelength = solve_wavelength(g, depth, case.period)
    domain_beach = 1.6 * wavelength
    piston_x = domain_beach - math.floor((domain_beach + 2.0 * wavelength) / case.dp + 0.5) * case.dp
    return -piston_x


def wave_ramp(t, ramp_time):
    if t < ramp_time:
        u = t / ramp_time
        return (3.0 * u * u - 8.0 * u + 6.0) * u * u
    return 1.0


def stokes2_elevation(case, times=None, x_from_piston=None, g=GRAVITY, depth=DEPTH, height=WAVE_HEIGHT, ramp_periods=2):
    """Exact analytical 2nd-order Stokes elevation matching DualSPHysics JWaveRegular."""
    if times is None:
        times = np.arange(round(case.end / (2 * case.dt)) + 1) * (2 * case.dt)
    if x_from_piston is None:
        x_from_piston = piston_distance(case, g, depth)
    wavelength = solve_wavelength(g, depth, case.period)
    k = 2.0 * math.pi / wavelength
    omega = 2.0 * math.pi / case.period
    kh = k * depth
    coth_kh = math.cosh(kh) / math.sinh(kh)
    cte2 = (k * height * height) / 16.0 * (3.0 * coth_kh**3 - coth_kh)
    tramp = ramp_periods * case.period
    rows = []
    for t in times:
        ph = omega * t - k * x_from_piston
        eta = (0.5 * height * math.cos(ph) + cte2 * math.cos(2.0 * ph)) * wave_ramp(t, tramp)
        rows.append((float(t), float(eta)))
    return rows


def _fenton5_coeffs(k, height, depth):
    kd = k * depth
    s = 1.0 / math.cosh(2.0 * kd)
    coth = 1.0 / math.tanh(kd)
    eps = 0.5 * k * height
    c0 = math.sqrt(math.tanh(kd))
    c2 = c0 * (2.0 + 7.0 * s * s) / (4.0 * (1.0 - s)**2)
    c4 = c0 * (4.0 + 32.0 * s - 116.0 * s**2 - 400.0 * s**3 - 71.0 * s**4 + 146.0 * s**5) / (32.0 * (1.0 - s)**5)
    d2 = -math.sqrt(coth) / (2.0 * kd)
    d4 = math.sqrt(coth) * (2.0 + 4.0 * s + s**2 + 2.0 * s**3) / (8.0 * kd * (1.0 - s)**3)
    b22 = coth * (1.0 + 2.0 * s) / (2.0 * (1.0 - s))
    b31 = -3.0 * (1.0 + 3.0 * s + 3.0 * s**2 + 2.0 * s**3) / (8.0 * (1.0 - s)**3)
    b42 = coth * (6.0 - 26.0 * s - 182.0 * s**2 - 204.0 * s**3 - 25.0 * s**4 + 26.0 * s**5) / (6.0 * (3.0 + 2.0 * s) * (1.0 - s)**4)
    b44 = coth * (24.0 + 92.0 * s + 122.0 * s**2 + 66.0 * s**3 + 67.0 * s**4 + 34.0 * s**5) / (24.0 * (3.0 + 2.0 * s) * (1.0 - s)**4)
    b53 = 9.0 * (132.0 + 17.0 * s - 2216.0 * s**2 - 5897.0 * s**3 - 6292.0 * s**4 - 2687.0 * s**5 + 194.0 * s**6 + 467.0 * s**7 + 82.0 * s**8) / (128.0 * (3.0 + 2.0 * s) * (4.0 + s) * (1.0 - s)**6)
    b55 = 5.0 * (300.0 + 1579.0 * s + 3176.0 * s**2 + 2949.0 * s**3 + 1188.0 * s**4 + 675.0 * s**5 + 1326.0 * s**6 + 827.0 * s**7 + 130.0 * s**8) / (384.0 * (3.0 + 2.0 * s) * (4.0 + s) * (1.0 - s)**6)
    return eps, c0, c2, c4, d2, d4, b22, b31, b42, b44, b53, b55


def fenton5_wavenumber(period=7.6, height=WAVE_HEIGHT, depth=DEPTH, g=GRAVITY, closed_tank=True):
    """Fenton (1985) 5th-order Stokes wavenumber at fixed period (Q=0 closed tank or u_bar=0 open tank)."""
    omega = 2.0 * math.pi / period
    k = 2.0 * math.pi / solve_wavelength(g, depth, period)

    def residual(kn):
        eps, c0, c2, c4, d2, d4, *_ = _fenton5_coeffs(kn, height, depth)
        disp = c0 + eps**2 * (c2 + (d2 if closed_tank else 0.0)) + eps**4 * (c4 + (d4 if closed_tank else 0.0))
        return kn * math.sqrt(g / kn) * disp - omega

    for _ in range(40):
        f = residual(k)
        if abs(f) < 1e-13:
            break
        dk = 1e-8 * k
        k -= f / ((residual(k + dk) - f) / dk)
    return k


def fenton5_elevation(case, times=None, x_from_piston=None, closed_tank=True, g=GRAVITY, depth=DEPTH, height=WAVE_HEIGHT, ramp_periods=2):
    """Fenton (1985) 5th-order Stokes elevation with nonlinear dispersion."""
    if times is None:
        times = np.arange(round(case.end / (2 * case.dt)) + 1) * (2 * case.dt)
    if x_from_piston is None:
        x_from_piston = piston_distance(case, g, depth)
    k = fenton5_wavenumber(case.period, height, depth, g, closed_tank=closed_tank)
    omega = 2.0 * math.pi / case.period
    eps, _, _, _, _, _, b22, b31, b42, b44, b53, b55 = _fenton5_coeffs(k, height, depth)
    tramp = ramp_periods * case.period
    rows = []
    for t in times:
        th = omega * t - k * x_from_piston
        k_eta = (
            eps * math.cos(th)
            + eps**2 * b22 * math.cos(2.0 * th)
            + eps**3 * b31 * (math.cos(th) - math.cos(3.0 * th))
            + eps**4 * (b42 * math.cos(2.0 * th) + b44 * math.cos(4.0 * th))
            + eps**5 * (-(b53 + b55) * math.cos(th) + b53 * math.cos(3.0 * th) + b55 * math.cos(5.0 * th))
        )
        rows.append((float(t), float((k_eta / k) * wave_ramp(t, tramp))))
    return rows


def phase_metrics(case, sph, theory):
    """Raw RMSE, optimal time shift (negative = SPH arrives earlier), and phase-aligned RMSE on theory window."""
    a, target = np.array(sph).T, np.array(theory).T
    t, eta = target[:, -case.window * 20 - 1:]
    sa = np.interp(t, *a)
    raw = rmse(sa, eta)
    shifts = np.linspace(-0.5, 0.5, 2001)
    rmses = [rmse(np.interp(t + s, *a), eta) for s in shifts]
    best = int(np.argmin(rmses))
    return {
        "raw_rmse_m": raw,
        "aligned_rmse_m": rmses[best],
        "best_shift_s": float(shifts[best]),
        "theory_window_start_s": float(t[0]),
        "crest_m": float(np.max(sa)),
        "trough_m": float(np.min(sa)),
        "wave_height_m": float(np.max(sa) - np.min(sa)),
        "mean_elevation_m": float(np.mean(sa)),
    }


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


def sph_only_metrics(case, out):
    """Read SPHExampleGPU SimulationOutput.log without requiring DualSPHysics reference files."""
    sph = (out / "SimulationOutput.log").read_text(encoding="utf-8")
    if "GPU live-buffer memory (final," not in sph:
        raise ValueError("SPHExampleGPU simulation must finish before plotting")
    checks = [
        (field(sph, r"Total number of particles: (\d+)"), case.particles),
        (field(sph, r"Type Fluid\s*:\s*(\d+)"), case.fluid),
        (field(sph, r"dx: Float32 ([\d.]+)"), case.dp),
        (field(sph, rf"^Part_{case.frames-1:04d}\s+([\d.]+)"), case.end),
    ]
    for actual, expected in checks:
        tolerance = 0.001 if expected == case.end else 1e-6
        if not math.isclose(actual, expected, abs_tol=tolerance):
            raise ValueError(f"Mismatched simulation log: {actual} vs expected {expected}")
    final = sph.split("GPU live-buffer memory (final,")[-1]
    return {
        "particles": case.particles,
        "fluid_particles": case.fluid,
        "dp_m": case.dp,
        "duration_s": case.end,
        "frames": case.frames,
        "sph_gpu": field(sph, r"^GPU: ([^,]+)", str),
        "sph_runtime_s": field(sph, r"Simulation took ([\d.]+)"),
        "sph_steps": field(sph, r"Solver throughput: .*\((\d+) steps\)", int),
        "sph_final_live_bytes": field(final, r"GPU accounted buffers total: (\d+)", int),
    }


def sph_only_diagnostics(case, path):
    """Compute probe pressure, fluid KE, floor RMS speed, and global peak fluid speed from VTKHDF alone."""
    samples = []
    max_speed = 0.0
    with h5py.File(path, "r") as f:
        root = f["VTKHDF/Particles"]
        offsets = root["Steps/PointOffsets"][:].ravel()
        counts = root["NumberOfPoints"][:].ravel()
        fields = root["PointData"]
        if len(offsets) != case.frames or not np.all(counts == case.particles):
            raise ValueError("Incomplete particle output")
        for i in range(case.frames):
            sl = slice(int(offsets[i]), int(offsets[i] + counts[i]))
            fluid = fields["Type"][sl] == 1
            points, velocity = root["Points"][sl][fluid], fields["Velocity"][sl][fluid]
            probe, energy = field_sample(case, points, velocity, fields["Pressure"][sl][fluid], fields["Density"][sl][fluid], 1)
            floor_rms = floor_speed_rms(points, velocity, 1)
            frame_max = float(np.sqrt(np.max(np.einsum("ij,ij->i", velocity, velocity))))
            if frame_max > max_speed:
                max_speed = frame_max
            samples.append((probe, energy, floor_rms))
    return np.array(samples).T, max_speed


def write_summary(out, metrics):
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
