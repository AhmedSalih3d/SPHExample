import os
import glob
import csv
import math
import struct
import h5py
import numpy as np
from paraview.simple import *

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CASE_DIR, "output")
DSPH_DIR = r"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\03_WaveGeneration\WaveGen_dp06_out"

VTKHDF_PATH = os.path.join(OUT_DIR, "WaveGeneration2D.vtkhdf")
DSPH_FLUID_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFluid_*.vtk")
DSPH_BOUND_PATTERN = os.path.join(DSPH_DIR, "particles", "PartBound_*.vtk")
PADDLE_CSV = os.path.join(DSPH_DIR, "WavePaddle_mkb0010.csv")

DT_OUT = 7.60 / 40.0  # 0.19 s
TARGET_TIME = 45.60   # 6 periods (well-developed regular wave train)


def extract_sph_elevation_csv(out_csv, x_probe=0.0, half_width=0.90):
    with h5py.File(VTKHDF_PATH, "r") as f:
        root = f["VTKHDF"]["Particles"] if "Particles" in f["VTKHDF"] else f["VTKHDF"]
        step_values = root["Steps"]["Values"][:]
        point_offsets = root["Steps"]["PointOffsets"][:]
        n_pts = root["NumberOfPoints"][:]
        pts = root["Points"][:]
        types = root["PointData"]["Type"][:]

    rows = []
    for s in range(len(step_values)):
        i0 = int(point_offsets[s])
        i1 = i0 + int(n_pts[s])
        p = pts[i0:i1]
        t = types[i0:i1]
        mask = (t == 1) & (np.abs(p[:, 0] - x_probe) <= half_width)
        zmax = float(np.max(p[mask, 1])) + 0.5 * 0.597014925 if np.any(mask) else 0.0
        rows.append((float(step_values[s]), zmax))

    with open(out_csv, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["time", "elevation_m"])
        w.writerows(rows)
    return rows


def extract_analytical_csv(out_csv):
    rows = []
    with open(PADDLE_CSV, "r") as fp:
        header_found = False
        for line in fp:
            if line.startswith("Time [s];"):
                header_found = True
                continue
            if not header_found:
                continue
            parts = line.strip().split(";")
            if len(parts) < 4:
                continue
            t = float(parts[0])
            if t > 60.85:
                break
            eta_o2 = float(parts[3])
            rows.append((t, eta_o2))
    with open(out_csv, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["time", "elevation_m"])
        w.writerows(rows)
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sph_csv = os.path.join(OUT_DIR, "sph_elevation_x0.csv")
    ana_csv = os.path.join(OUT_DIR, "analytical_stokes2_x0.csv")
    sph_rows = extract_sph_elevation_csv(sph_csv)
    ana_rows = extract_analytical_csv(ana_csv)
    print(f"Extracted SPH elevation: {len(sph_rows)} frames, max={max(r[1] for r in sph_rows):.3f} m, min={min(r[1] for r in sph_rows):.3f} m")
    print(f"Extracted Stokes-2 analytical: {len(ana_rows)} samples, max={max(r[1] for r in ana_rows):.3f} m, min={min(r[1] for r in ana_rows):.3f} m")

    dsph_fluid_files = sorted(glob.glob(DSPH_FLUID_PATTERN))
    dsph_bound_files = sorted(glob.glob(DSPH_BOUND_PATTERN))
    if not dsph_bound_files:
        static_bound = os.path.join(DSPH_DIR, "WaveGen_Bound.vtk")
        if os.path.exists(static_bound):
            dsph_bound_files = [static_bound]
    assert dsph_fluid_files, f"No DualSPHysics fluid VTKs found at {DSPH_FLUID_PATTERN}"

    # 1. SPHExampleGPU source (2D in XY plane -> rotate/keep XY)
    sph_reader = VTKHDFReader(registrationName="SPHExampleGPU", FileName=[VTKHDF_PATH])
    sph_particles = ExtractBlock(registrationName="SPH_Particles", Input=sph_reader)
    sph_particles.Selectors = ["/Root/Particles"]
    sph_pc = ConvertToPointCloud(registrationName="SPH_PointCloud", Input=sph_particles)
    sph_fluid = Threshold(registrationName="SPH_Fluid", Input=sph_pc)
    sph_fluid.Scalars = ["POINTS", "Type"]
    sph_fluid.LowerThreshold = 0.5
    sph_fluid.UpperThreshold = 1.5
    sph_bound = Threshold(registrationName="SPH_Boundary", Input=sph_pc)
    sph_bound.Scalars = ["POINTS", "Type"]
    sph_bound.LowerThreshold = -0.5
    sph_bound.UpperThreshold = 0.5

    # 2. DualSPHysics v6.0 source (2D in XZ plane -> Transform to XY plane for identical camera)
    dsph_fluid_raw = LegacyVTKReader(registrationName="DSPH_Fluid_Raw", FileNames=dsph_fluid_files)
    dsph_fluid_ts = TemporalShiftScale(registrationName="DSPH_Fluid_Synced", Input=dsph_fluid_raw)
    dsph_fluid_ts.Scale = DT_OUT
    dsph_fluid = Transform(registrationName="DSPH_Fluid", Input=dsph_fluid_ts)
    dsph_fluid.Transform = "Transform"
    dsph_fluid.Transform.Rotate = [-90.0, 0.0, 0.0]

    dsph_bound_raw = LegacyVTKReader(registrationName="DSPH_Bound_Raw", FileNames=dsph_bound_files)
    dsph_bound_ts = TemporalShiftScale(registrationName="DSPH_Bound_Synced", Input=dsph_bound_raw)
    dsph_bound_ts.Scale = DT_OUT
    dsph_bound = Transform(registrationName="DSPH_Bound", Input=dsph_bound_ts)
    dsph_bound.Transform = "Transform"
    dsph_bound.Transform.Rotate = [-90.0, 0.0, 0.0]

    # Layout: 3 rows (Top: SPHExampleGPU, Middle: DualSPHysics, Bottom: Elevation plot)
    view_sph = GetActiveViewOrCreate("RenderView")
    layout = GetLayout()
    view_dsph = CreateView("RenderView")
    view_chart = CreateView("XYChartView")

    layout.SplitVertical(0, 0.34)
    layout.SplitVertical(2, 0.50)
    layout.AssignView(1, view_sph)
    layout.AssignView(5, view_dsph)
    layout.AssignView(6, view_chart)

    # Display SPHExampleGPU
    d_sph_f = Show(sph_fluid, view_sph)
    ColorBy(d_sph_f, ("POINTS", "Velocity", "Magnitude"))
    d_sph_f.PointSize = 3.0
    vel_lut = GetColorTransferFunction("Velocity")
    vel_lut.ApplyPreset("Cool to Warm", True)
    vel_lut.RescaleTransferFunction(0.0, 2.0)

    d_sph_b = Show(sph_bound, view_sph)
    d_sph_b.DiffuseColor = [0.35, 0.35, 0.35]
    d_sph_b.PointSize = 2.0

    t1 = Text(registrationName="Title_SPH")
    t1.Text = "SPHExampleGPU (dp=0.60m, 121.4 s, 3.1x faster)"
    td1 = Show(t1, view_sph)
    td1.WindowLocation = "Upper Left Corner"
    td1.FontSize = 10

    at1 = AnnotateTime(registrationName="Time_SPH")
    at1.Format = "t = {time:.2f} s"
    atd1 = Show(at1, view_sph)
    atd1.WindowLocation = "Upper Right Corner"
    atd1.FontSize = 10

    # Display DualSPHysics
    d_dsph_f = Show(dsph_fluid, view_dsph)
    ColorBy(d_dsph_f, ("POINTS", "Vel", "Magnitude"))
    d_dsph_f.PointSize = 3.0
    vel_lut_d = GetColorTransferFunction("Vel")
    vel_lut_d.ApplyPreset("Cool to Warm", True)
    vel_lut_d.RescaleTransferFunction(0.0, 2.0)

    d_dsph_b = Show(dsph_bound, view_dsph)
    d_dsph_b.DiffuseColor = [0.35, 0.35, 0.35]
    d_dsph_b.PointSize = 2.0

    t2 = Text(registrationName="Title_DSPH")
    t2.Text = "DualSPHysics v6.0 (dp=0.60m, 374.0 s)"
    td2 = Show(t2, view_dsph)
    td2.WindowLocation = "Upper Left Corner"
    td2.FontSize = 10

    at2 = AnnotateTime(registrationName="Time_DSPH")
    at2.Format = "t = {time:.2f} s"
    atd2 = Show(at2, view_dsph)
    atd2.WindowLocation = "Upper Right Corner"
    atd2.FontSize = 10

    # Identical 2D camera showing the entire wave flume (-185 to +145, z = -42 to +10)
    for v in (view_sph, view_dsph):
        v.InteractionMode = "2D"
        v.CameraPosition = [-20.0, -16.0, 450.0]
        v.CameraFocalPoint = [-20.0, -16.0, 0.0]
        v.CameraViewUp = [0.0, 1.0, 0.0]
        v.CameraParallelProjection = 1
        v.CameraParallelScale = 36.0
        v.OrientationAxesVisibility = 0

    # Chart: SPHExampleGPU vs Stokes 2nd-order analytical elevation at x = 0.0
    r_sph_csv = CSVReader(registrationName="SPH_Elevation_CSV", FileName=[sph_csv])
    r_ana_csv = CSVReader(registrationName="Stokes2_Analytical_CSV", FileName=[ana_csv])

    d_c_sph = Show(r_sph_csv, view_chart)
    d_c_sph.UseIndexForXAxis = 0
    d_c_sph.XArrayName = "time"
    d_c_sph.SeriesVisibility = ["elevation_m"]
    d_c_sph.SeriesLabel = ["elevation_m", "SPHExampleGPU (x=0)"]
    d_c_sph.SeriesColor = ["elevation_m", "0.12", "0.47", "0.71"]
    d_c_sph.SeriesLineThickness = ["elevation_m", "2"]

    d_c_ana = Show(r_ana_csv, view_chart)
    d_c_ana.UseIndexForXAxis = 0
    d_c_ana.XArrayName = "time"
    d_c_ana.SeriesVisibility = ["elevation_m"]
    d_c_ana.SeriesLabel = ["elevation_m", "2nd-order Stokes Theory (x=0)"]
    d_c_ana.SeriesColor = ["elevation_m", "0.85", "0.15", "0.15"]
    d_c_ana.SeriesLineStyle = ["elevation_m", "2"]
    d_c_ana.SeriesLineThickness = ["elevation_m", "2"]

    view_chart.ChartTitle = "Free-Surface Elevation at x = 0 m"
    view_chart.ChartTitleFontSize = 12
    view_chart.BottomAxisTitle = "Time [s]"
    view_chart.BottomAxisTitleFontSize = 10
    view_chart.BottomAxisLabelFontSize = 9
    view_chart.LeftAxisTitle = "Elevation [m]"
    view_chart.LeftAxisTitleFontSize = 10
    view_chart.LeftAxisLabelFontSize = 9
    view_chart.LeftAxisUseCustomRange = 1
    view_chart.LeftAxisRangeMinimum = -2.0
    view_chart.LeftAxisRangeMaximum = 2.0
    view_chart.LegendLocation = "TopLeft"
    view_chart.LegendFontSize = 9

    # Advance to TARGET_TIME
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = TARGET_TIME
    RenderAllViews()

    pvsm_path = os.path.join(OUT_DIR, "WaveGenerationComparison.pvsm")
    png_path = os.path.join(OUT_DIR, "WaveGenerationComparison.png")
    SaveState(pvsm_path)
    SaveScreenshot(png_path, layout, ImageResolution=[1600, 1100])
    print(f"Saved {pvsm_path} and {png_path}")


if __name__ == "__main__":
    main()
