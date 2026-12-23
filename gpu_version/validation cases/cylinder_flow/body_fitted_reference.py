"""Body-fitted reference for the cylinder in an unlimited stream, with the pressure and friction parts of the drag.

    python body_fitted_reference.py [reynolds ...]        writes results/body_fitted.csv; needs numpy

Vorticity and stream function on a grid of rings (logarithmic in radius, Fourier modes in angle) out to 200 diameters.
No-slip is imposed exactly for every mode. At Re = 100 the drag settles 4 % below the published values, so only use it for steady flow. Lengths are in radii and velocities in U inside the solver.
"""
import csv
import sys
from pathlib import Path

import numpy as np


def tridiagonal(lower, diagonal, upper):
    """LU factors for one tridiagonal matrix per column; returns a solver."""
    n = len(diagonal)
    c, d = np.zeros_like(diagonal), diagonal.copy()
    for i in range(1, n):
        c[i] = lower[i] / d[i - 1]
        d[i] = diagonal[i] - c[i] * upper[i - 1]

    def solve(rhs):
        x = rhs.copy()
        for i in range(1, n):
            x[i] -= c[i] * x[i - 1]
        x[-1] /= d[-1]
        for i in range(n - 2, -1, -1):
            x[i] = (x[i] - upper[i] * x[i + 1]) / d[i]
        return x
    return solve


def run(reynolds, rings=300, angles=128, dt=0.01, duration=None):
    """Duration in D/U. Returns the history of (time, cd_pressure, cd_friction, lift) and the steady wake length."""
    duration = duration or (60 if reynolds < 47 else 200)
    nu, dt = 2 / reynolds, dt
    xi = np.linspace(0, np.log(400), rings)
    h = xi[1]
    r, theta = np.exp(xi)[:, None], 2 * np.pi * np.arange(angles) / angles
    k = np.arange(angles // 2 + 1)[None, :].astype(float)
    ones = np.ones((rings, k.shape[1]))
    base = (r - 1 / r) * np.sin(theta)

    # Poisson equation for the disturbance: zero on the surface, decaying outside.
    lo, di, up = ones / h**2, -2 * ones / h**2 - k**2, ones / h**2
    di[0], up[0] = 1, 0
    lo[-1], di[-1] = -1 / h, 1 / h + k
    di[-1, 0] = 1 / h
    poisson = tridiagonal(lo, di, up)
    # Implicit diffusion of vorticity: value given on the surface, zero outside.
    lo, di, up = -nu * ones / h**2, r**2 / dt + 2 * nu * ones / h**2 + nu * k**2, -nu * ones / h**2
    di[0], up[0], lo[-1], di[-1] = 1, 0, 0, 1
    di[0, 0], up[0, 0] = 1, -1  # Mean mode: no net vorticity flux, so that the surface pressure is single-valued
    diffusion = tridiagonal(lo, di, up)

    def stream(w):
        rhs = -r**2 * w
        rhs[0] = rhs[-1] = 0
        return poisson(rhs)

    slip = lambda p: (-3 * p[0] + 4 * p[1] - p[2]) / (2 * h)
    unit = np.zeros_like(ones, dtype=complex)
    unit[0] = 1
    unit_w = diffusion(unit)
    unit_p = stream(unit_w)
    unit_slip = slip(unit_p)
    base_slip = np.fft.rfft(2 * np.sin(theta))

    w, p, old = np.zeros_like(unit), np.zeros_like(unit), None
    history = []
    for step in range(int(2 * duration / dt)):
        real = lambda a: np.fft.irfft(a, angles, axis=1)
        psi, omega = real(p) + base, real(w)
        psi_x, omega_x = np.gradient(psi, h, axis=0), np.gradient(omega, h, axis=0)
        psi_t = real(1j * k * p) + (r - 1 / r) * np.cos(theta)
        advection = np.fft.rfft(psi_t * omega_x - psi_x * real(1j * k * w), axis=1)
        if reynolds > 47 and 20 < step * dt < 24:  # Short push that starts the shedding
            advection += np.fft.rfft(-0.2 * r**2 * np.exp(-((r * np.cos(theta) - 3) ** 2 + (r * np.sin(theta)) ** 2)), axis=1)
        advection[:, angles // 3:] = 0
        rhs = r**2 / dt * w - (1.5 * advection - 0.5 * (advection if old is None else old))
        rhs[0] = rhs[-1] = 0
        old = advection
        w = diffusion(rhs)
        p = stream(w)
        amount = np.zeros(k.shape[1], dtype=complex)
        amount[1:] = -(slip(p) + base_slip)[1:] / unit_slip[1:]
        w, p = w + amount * unit_w, p + amount * unit_p
        if step % 10 == 0:
            omega = real(w)
            flux = slip(omega)
            weight = nu * 2 * np.pi / angles
            history.append((step * dt / 2, weight * np.sum(flux * np.sin(theta)), -weight * np.sum(omega[0] * np.sin(theta)),
                            weight * np.sum(omega[0] * np.cos(theta)) - weight * np.sum(flux * np.cos(theta))))
    # Speed along the axis behind the cylinder is (d psi / d theta) / r at theta = 0.
    u = (np.fft.irfft(1j * k * p, angles, axis=1)[:, 0] + (r - 1 / r)[:, 0]) / r[:, 0]
    i = next((i for i in range(3, rings) if u[i - 1] < 0 <= u[i]), None)
    wake = np.nan if i is None else (r[i - 1, 0] - u[i - 1] * (r[i, 0] - r[i - 1, 0]) / (u[i] - u[i - 1]) - 1) / 2
    return np.array(history), wake


def main():
    rows = []
    for reynolds in [float(a) for a in sys.argv[1:]] or [20.0]:
        for rings, angles, dt in ((200, 96, 0.01), (300, 128, 0.01)):
            history, wake = run(reynolds, rings, angles, dt)
            late = history[history[:, 0] > 0.75 * history[-1, 0]]
            lift = late[:, 3] - late[:, 3].mean()
            up = [late[i, 0] - lift[i] * (late[i + 1, 0] - late[i, 0]) / (lift[i + 1] - lift[i]) for i in range(len(lift) - 1) if lift[i] < 0 <= lift[i + 1]]
            steady = reynolds < 47
            row = dict(reynolds=reynolds, rings=rings, angles=angles, cd=late[:, 1:3].sum(1).mean(), cd_pressure=late[:, 1].mean(),
                       cd_viscous=late[:, 2].mean(), lift_peak=0 if steady else np.abs(lift).max(),
                       strouhal=np.nan if steady or len(up) < 3 else (len(up) - 1) / (up[-1] - up[0]), wake_length=wake if steady else np.nan)
            rows.append({key: float(f"{value:.5g}") for key, value in row.items()})
            print(rows[-1], flush=True)
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    with open(results / "body_fitted.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
