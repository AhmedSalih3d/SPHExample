"""Run with pvpython --disable-registry test_wave_metrics.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wave_metrics import FULL, QUICK, WaveCase, field_sample, gauge_metrics


class WaveMetricsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
