import os
import glob
import csv
from paraview.simple import *

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CASE_DIR, "output")
DSPH_DIR = r"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\04_WaveRunup\WaveRunup_nY12_out"

VTKHDF_PATH = os.path.join(OUT_DIR, "WaveRunup3D.vtkhdf")
SPH_WG2_CSV = os.path.join(OUT_DIR, "sph_wg2_elevation.csv")
DSPH_FLUID_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFluid_*.vtk")
DSPH_BOUND_VTK = os.path.join(DSPH_DIR, "WaveRunup_Bound.vtk")
DSPH_WG2_RAW = os.path.join(DSPH_DIR, "data", "GaugeSwl_WG2.csv")

DT_OUT = 0.05
TARGET_TIME = 7.50


def convert_dsph_wg2(out_csv):
    if not os.path.exists(DSPH_WG2_RAW):
        return False
    rows = []
    with open(DSPH_WG2_RAW, "r") as fp:
        for line in fp:
            parts = line.strip().split(";")
            if len(parts) < 5:
                continue
            try:
                t = float(parts[0])
                z = float(parts[4])
                rows.append((t, z))
            except ValueError:
                continue
    if not rows:
        return False
    with open(out_csv, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["time", "elevation_m"])
        w.writerows(rows)
    return True


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dsph_wg2_csv = os.path.join(OUT_DIR, "dsph_wg2_elevation.csv")
    has_dsph_wg2 = convert_dsph_wg2(dsph_wg2_csv)

    dsph_fluid_files = sorted(glob.glob(DSPH_FLUID_PATTERN))
    assert dsph_fluid_files, f"No DualSPHysics fluid VTKs found at {DSPH_FLUID_PATTERN}"

    # 1. SPHExampleGPU source
    sph_reader = VTKHDFReader(registrationName="SPHExampleGPU", FileName=[VTKHDF_PATH])
    sph_pc = ConvertToPointCloud(registrationName="SPH_PointCloud", Input=sph_reader)
    sph_fluid = Threshold(registrationName="SPH_Fluid", Input=sph_pc)
    sph_fluid.Scalars = ["POINTS", "Type"]
    sph_fluid.LowerThreshold = 0.5
    sph_fluid.UpperThreshold = 1.5
    sph_bound = Threshold(registrationName="SPH_Boundary", Input=sph_pc)
    sph_bound.Scalars = ["POINTS", "Type"]
    sph_bound.LowerThreshold = -0.5
    sph_bound.UpperThreshold = 0.5

    # 2. DualSPHysics v6.0 source
    dsph_fluid_raw = LegacyVTKReader(registrationName="DSPH_Fluid_Raw", FileNames=dsph_fluid_files)
    dsph_fluid = TemporalShiftScale(registrationName="DSPH_Fluid", Input=dsph_fluid_raw)
    dsph_fluid.Scale = DT_OUT
    dsph_bound = LegacyVTKReader(registrationName="DSPH_Bound", FileNames=[DSPH_BOUND_VTK])

    # Layout: Top = SPHExampleGPU, Middle = DualSPHysics, Bottom = WG2 elevation chart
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
    vel_lut.RescaleTransferFunction(0.0, 1.0)

    d_sph_b = Show(sph_bound, view_sph)
    d_sph_b.DiffuseColor = [0.45, 0.45, 0.45]
    d_sph_b.PointSize = 2.0

    t1 = Text(registrationName="Title_SPH")
    t1.Text = "SPHExampleGPU (3D Periodic, nY=12, 204.8 s, 1.28x faster)"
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
    vel_lut_d.RescaleTransferFunction(0.0, 1.0)

    d_dsph_b = Show(dsph_bound, view_dsph)
    d_dsph_b.DiffuseColor = [0.45, 0.45, 0.45]
    d_dsph_b.PointSize = 2.0

    t2 = Text(registrationName="Title_DSPH")
    t2.Text = "DualSPHysics v6.0 (3D Periodic, nY=12, 261.8 s)"
    td2 = Show(t2, view_dsph)
    td2.WindowLocation = "Upper Left Corner"
    td2.FontSize = 10

    at2 = AnnotateTime(registrationName="Time_DSPH")
    at2.Format = "t = {time:.2f} s"
    atd2 = Show(at2, view_dsph)
    atd2.WindowLocation = "Upper Right Corner"
    atd2.FontSize = 10

    # Camera focused on wave run-up onto the 28-deg armoured slope (x = -3.0 to +1.3)
    for v in (view_sph, view_dsph):
        v.CameraPosition = [-0.8, -5.2, 0.35]
        v.CameraFocalPoint = [-0.8, 0.0, 0.0]
        v.CameraViewUp = [0.0, 0.0, 1.0]
        v.CameraParallelProjection = 1
        v.CameraParallelScale = 0.65
        v.OrientationAxesVisibility = 0

    # Chart: WG2 free-surface elevation at x = -2.75 m
    r_sph = CSVReader(registrationName="SPH_WG2", FileName=[SPH_WG2_CSV])
    d_c_sph = Show(r_sph, view_chart)
    d_c_sph.UseIndexForXAxis = 0
    d_c_sph.XArrayName = "time"
    d_c_sph.SeriesVisibility = ["elevation_m"]
    d_c_sph.SeriesLabel = ["elevation_m", "SPHExampleGPU (WG2)"]
    d_c_sph.SeriesColor = ["elevation_m", "0.12", "0.47", "0.71"]
    d_c_sph.SeriesLineThickness = ["elevation_m", "2"]

    if has_dsph_wg2:
        r_dsph = CSVReader(registrationName="DSPH_WG2", FileName=[dsph_wg2_csv])
        d_c_dsph = Show(r_dsph, view_chart)
        d_c_dsph.UseIndexForXAxis = 0
        d_c_dsph.XArrayName = "time"
        d_c_dsph.SeriesVisibility = ["elevation_m"]
        d_c_dsph.SeriesLabel = ["elevation_m", "DualSPHysics v6.0 (WG2)"]
        d_c_dsph.SeriesColor = ["elevation_m", "0.85", "0.15", "0.15"]
        d_c_dsph.SeriesLineStyle = ["elevation_m", "2"]
        d_c_dsph.SeriesLineThickness = ["elevation_m", "2"]

    view_chart.ChartTitle = "Wave Gauge WG2 Free-Surface Elevation (x = -2.75 m)"
    view_chart.ChartTitleFontSize = 12
    view_chart.BottomAxisTitle = "Time [s]"
    view_chart.BottomAxisTitleFontSize = 10
    view_chart.BottomAxisLabelFontSize = 9
    view_chart.LeftAxisTitle = "Elevation [m]"
    view_chart.LeftAxisTitleFontSize = 10
    view_chart.LeftAxisLabelFontSize = 9
    view_chart.LegendLocation = "TopLeft"
    view_chart.LegendFontSize = 9

    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = TARGET_TIME
    RenderAllViews()

    pvsm_path = os.path.join(OUT_DIR, "WaveRunupComparison.pvsm")
    png_path = os.path.join(OUT_DIR, "WaveRunupComparison.png")
    SaveState(pvsm_path)
    SaveScreenshot(png_path, layout, ImageResolution=[1600, 1100])
    print(f"Saved {pvsm_path} and {png_path}")


if __name__ == "__main__":
    main()
