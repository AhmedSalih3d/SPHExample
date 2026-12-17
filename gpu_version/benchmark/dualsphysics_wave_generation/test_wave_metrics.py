"""Run with pvpython --disable-registry test_wave_metrics.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wave_metrics import (
    FULL, QUICK, WaveCase, fenton5_elevation, fenton5_wavenumber, field_sample,
    floor_speed_rms, gauge_metrics, local_residual, phase_metrics, stokes2_elevation,
)


class WaveMetricsTests(unittest.TestCase):
    def test_floor_speed_uses_only_the_physical_strip(self):
        velocity = np.array([[3., 4., 0.], [0., 0., 0.], [10., 0., 0.], [10., 0., 0.]])
        points = np.column_stack(([-100., -50., 1., -50.], [-40., -39., -39., -37.], np.zeros(4)))
        self.assertAlmostEqual(floor_speed_rms(points, velocity, 1), 5 / np.sqrt(2))
        self.assertAlmostEqual(floor_speed_rms(points[:, [0, 2, 1]], velocity, 2), 5 / np.sqrt(2))

    def test_local_residual_removes_affine_fields(self):
        x, z = np.meshgrid(np.arange(-139.5, 0), np.arange(-34.5, -5))
        x, z = x.ravel(), z.ravel()
        points = np.column_stack((x, z))
        velocity = np.column_stack((2*x - z, 3*z + 1))
        pressure = 1000 * (x + 2*z)
        np.testing.assert_allclose(local_residual(points, velocity, pressure), (0, 0), atol=1e-10)
        # A checkerboard is orthogonal to the constant and both slopes in every square.
        alternating = (-1.)**(x + z)
        velocity[:, 0] += 0.125 * alternating
        pressure += 250 * alternating
        np.testing.assert_allclose(local_residual(points, velocity, pressure), (0.125, 0.25))

    def test_windows_and_time_alignment(self):
        for case, start in ((FULL, 114.0), (QUICK, 45.6)):
            times = np.arange(case.frames) * case.dt
            shifted = times.copy()
            shifted[1:] += 0.0002
            # A linear ramp is exactly interpolated on both sampling schedules.
            sph = list(zip(shifted, shifted + 0.1))
            dual = list(zip(times, times))
            theory = [(t, t if t >= start else 1000) for t in times[::2]]
            metrics, difference = gauge_metrics(case, sph, dual, theory)
            self.assertAlmostEqual(metrics["theory_window_start_s"], start)
            self.assertAlmostEqual(metrics["sph_stokes_rmse_m"], 0.1)
            self.assertAlmostEqual(metrics["dual_stokes_rmse_m"], 0.0)
            self.assertAlmostEqual(metrics["gauge_pair_rmse_m"], 0.1)
            self.assertEqual(len(difference), case.frames)
            self.assertAlmostEqual(difference[-1][1], 0.1)
            with self.assertRaises(ValueError):
                gauge_metrics(case, sph[:-1], dual, theory)
            with self.assertRaises(ValueError):
                gauge_metrics(case, sph, dual, theory[1:])

    def test_pressure_and_energy_units(self):
        case = WaveCase(25, 100, 2, 2)
        velocity = np.array([[3, 4, 0], [0, 0, 0]], dtype=float)
        pressure = np.array([60000, 90000])
        density = np.array([1000, 1000])
        for vertical in [1, 2]:
            points = np.zeros((2, 3))
            points[:, vertical] = -6
            points[1, 0] = 5  # outside pressure support
            probe, energy = field_sample(case, points, velocity, pressure, density, vertical)
            self.assertAlmostEqual(probe, 60)
            self.assertAlmostEqual(energy, 0.002)
            points[0, 0] = 5
            with self.assertRaises(ValueError):
                field_sample(case, points, velocity, pressure, density, vertical)

    def test_analytical_wave_theories_and_phase_shift(self):
        # Stokes II and Fenton 5th-order preserve exact wave height H = 3.0 m
        # over a steady cycle, and closed-tank Q=0 slows dispersion relative to open-tank.
        t_cycle = np.linspace(45.6, 53.2, 401)
        s2 = np.array(stokes2_elevation(QUICK, times=t_cycle))[:, 1]
        f5_closed = np.array(fenton5_elevation(QUICK, times=t_cycle, closed_tank=True))[:, 1]
        f5_open = np.array(fenton5_elevation(QUICK, times=t_cycle, closed_tank=False))[:, 1]
        self.assertAlmostEqual(float(s2.max() - s2.min()), 3.0, places=3)
        self.assertAlmostEqual(float(f5_closed.max() - f5_closed.min()), 3.0, places=4)
        self.assertAlmostEqual(float(f5_open.max() - f5_open.min()), 3.0, places=4)
        k_open = fenton5_wavenumber(closed_tank=False)
        k_closed = fenton5_wavenumber(closed_tank=True)
        self.assertLess(k_open, k_closed)
        # Synthetic arrival lead of 0.125 s must be recovered accurately by phase_metrics.
        theory = stokes2_elevation(QUICK)
        t_sph = np.arange(QUICK.frames) * QUICK.dt
        shifted_vals = np.array(stokes2_elevation(QUICK, times=t_sph + 0.125))[:, 1]
        sph_shifted = list(zip(t_sph.tolist(), shifted_vals.tolist()))
        pm = phase_metrics(QUICK, sph_shifted, theory)
        self.assertAlmostEqual(pm["best_shift_s"], -0.125, delta=0.002)
        self.assertLess(pm["aligned_rmse_m"], 0.006)


if __name__ == "__main__":
    unittest.main()
