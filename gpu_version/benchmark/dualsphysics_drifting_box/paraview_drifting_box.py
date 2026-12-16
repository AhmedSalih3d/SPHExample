import os
import glob
import csv
from paraview.simple import *

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CASE_DIR, "output")
DSPH_DIR = r"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\05_DriftingBox\DriftingBox_dp01_out"

VTKHDF_PATH = os.path.join(OUT_DIR, "DriftingBox2D.vtkhdf")
SPH_BOX_CSV = os.path.join(OUT_DIR, "sph_box_motion.csv")
DSPH_FLUID_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFluid_*.vtk")
DSPH_FLOAT_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFloat_*.vtk")
DSPH_BOUND_VTK = os.path.join(DSPH_DIR, "DriftingBox_Bound.vtk")

DT_OUT = 1.20 / 20.0  # 0.06 s
TARGET_TIME = 12.00


def convert_dsph_floating_csv(out_csv):
    matches = sorted(glob.glob(os.path.join(DSPH_DIR, "FloatingMotion*.csv")))
    if not matches:
        return False
    rows = []
    with open(matches[0], "r") as fp:
        for line in fp:
            parts = line.strip().split(";")
            if len(parts) < 5:
                continue
            try:
                t = float(parts[1])
                cx = float(parts[2])
                cz = float(parts[4])
                rows.append((t, cx, cz))
            except ValueError:
                continue
    if not rows:
        return False
    with open(out_csv, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["time", "center_x", "center_z"])
        w.writerows(rows)
    return True


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dsph_box_csv = os.path.join(OUT_DIR, "dsph_box_motion.csv")
    has_dsph_box = convert_dsph_floating_csv(dsph_box_csv)

    dsph_fluid_files = sorted(glob.glob(DSPH_FLUID_PATTERN))
    dsph_float_files = sorted(glob.glob(DSPH_FLOAT_PATTERN))
    assert dsph_fluid_files, f"No DualSPHysics fluid VTKs found at {DSPH_FLUID_PATTERN}"

    # 1. SPHExampleGPU source
    sph_reader = VTKHDFReader(registrationName="SPHExampleGPU", FileName=[VTKHDF_PATH])
    sph_particles = ExtractBlock(registrationName="SPH_Particles", Input=sph_reader)
    sph_particles.Selectors = ["/Root/Particles"]
    sph_pc = ConvertToPointCloud(registrationName="SPH_PointCloud", Input=sph_particles)
    sph_fluid = Threshold(registrationName="SPH_Fluid", Input=sph_pc)
    sph_fluid.Scalars = ["POINTS", "GroupMarker"]
    sph_fluid.LowerThreshold = 3.5
    sph_fluid.UpperThreshold = 4.5
    sph_box = Threshold(registrationName="SPH_Box", Input=sph_pc)
    sph_box.Scalars = ["POINTS", "GroupMarker"]
    sph_box.LowerThreshold = 2.5
    sph_box.UpperThreshold = 3.5
    sph_bound = Threshold(registrationName="SPH_Boundary", Input=sph_pc)
    sph_bound.Scalars = ["POINTS", "GroupMarker"]
    sph_bound.LowerThreshold = 0.5
    sph_bound.UpperThreshold = 2.5

    # 2. DualSPHysics v6.0 source (XZ -> XY via Rotate [-90, 0, 0])
    dsph_fluid_raw = LegacyVTKReader(registrationName="DSPH_Fluid_Raw", FileNames=dsph_fluid_files)
    dsph_fluid_ts = TemporalShiftScale(registrationName="DSPH_Fluid_Synced", Input=dsph_fluid_raw)
    dsph_fluid_ts.Scale = DT_OUT
    dsph_fluid = Transform(registrationName="DSPH_Fluid", Input=dsph_fluid_ts)
    dsph_fluid.Transform = "Transform"
    dsph_fluid.Transform.Rotate = [-90.0, 0.0, 0.0]

    dsph_float_raw = LegacyVTKReader(registrationName="DSPH_Float_Raw", FileNames=dsph_float_files)
    dsph_float_ts = TemporalShiftScale(registrationName="DSPH_Float_Synced", Input=dsph_float_raw)
    dsph_float_ts.Scale = DT_OUT
    dsph_float = Transform(registrationName="DSPH_Float", Input=dsph_float_ts)
    dsph_float.Transform = "Transform"
    dsph_float.Transform.Rotate = [-90.0, 0.0, 0.0]

    # Layout: Top = SPHExampleGPU, Middle = DualSPHysics, Bottom = Box Surge x(t)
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
    vel_lut.RescaleTransferFunction(0.0, 0.6)

    d_sph_box = Show(sph_box, view_sph)
    d_sph_box.DiffuseColor = [0.95, 0.65, 0.15]
    d_sph_box.PointSize = 4.0

    d_sph_b = Show(sph_bound, view_sph)
    d_sph_b.DiffuseColor = [0.35, 0.35, 0.35]
    d_sph_b.PointSize = 2.0

    t1 = Text(registrationName="Title_SPH")
    t1.Text = "SPHExampleGPU (dp=0.01m, 111.5 s, 3.0x faster)"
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
    vel_lut_d.RescaleTransferFunction(0.0, 0.6)

    d_dsph_box = Show(dsph_float, view_dsph)
    d_dsph_box.DiffuseColor = [0.95, 0.65, 0.15]
    d_dsph_box.PointSize = 4.0

    t2 = Text(registrationName="Title_DSPH")
    t2.Text = "DualSPHysics v6.0 (dp=0.01m, 331.2 s)"
    td2 = Show(t2, view_dsph)
    td2.WindowLocation = "Upper Left Corner"
    td2.FontSize = 10

    at2 = AnnotateTime(registrationName="Time_DSPH")
    at2.Format = "t = {time:.2f} s"
    atd2 = Show(at2, view_dsph)
    atd2.WindowLocation = "Upper Right Corner"
    atd2.FontSize = 10

    # Identical 2D camera focused on the drifting box region (x = 0.2 to 5.5)
    for v in (view_sph, view_dsph):
        v.InteractionMode = "2D"
        v.CameraPosition = [2.6, -0.10, 10.0]
        v.CameraFocalPoint = [2.6, -0.10, 0.0]
        v.CameraViewUp = [0.0, 1.0, 0.0]
        v.CameraParallelProjection = 1
        v.CameraParallelScale = 0.50
        v.OrientationAxesVisibility = 0

    # Chart: Box Surge x(t)
    r_sph = CSVReader(registrationName="SPH_Box_Motion", FileName=[SPH_BOX_CSV])
    d_c_sph = Show(r_sph, view_chart)
    d_c_sph.UseIndexForXAxis = 0
    d_c_sph.XArrayName = "time"
    d_c_sph.SeriesVisibility = ["center_x"]
    d_c_sph.SeriesLabel = ["center_x", "SPHExampleGPU (Box x)"]
    d_c_sph.SeriesColor = ["center_x", "0.12", "0.47", "0.71"]
    d_c_sph.SeriesLineThickness = ["center_x", "2"]

    if has_dsph_box:
        r_dsph = CSVReader(registrationName="DSPH_Box_Motion", FileName=[dsph_box_csv])
        d_c_dsph = Show(r_dsph, view_chart)
        d_c_dsph.UseIndexForXAxis = 0
        d_c_dsph.XArrayName = "time"
        d_c_dsph.SeriesVisibility = ["center_x"]
        d_c_dsph.SeriesLabel = ["center_x", "DualSPHysics v6.0 (Box x)"]
        d_c_dsph.SeriesColor = ["center_x", "0.85", "0.15", "0.15"]
        d_c_dsph.SeriesLineStyle = ["center_x", "2"]
        d_c_dsph.SeriesLineThickness = ["center_x", "2"]

    view_chart.ChartTitle = "Floating Box Horizontal Drift x(t)"
    view_chart.ChartTitleFontSize = 12
    view_chart.BottomAxisTitle = "Time [s]"
    view_chart.BottomAxisTitleFontSize = 10
    view_chart.BottomAxisLabelFontSize = 9
    view_chart.LeftAxisTitle = "Box Center x [m]"
    view_chart.LeftAxisTitleFontSize = 10
    view_chart.LeftAxisLabelFontSize = 9
    view_chart.LegendLocation = "TopLeft"
    view_chart.LegendFontSize = 9

    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = TARGET_TIME
    RenderAllViews()

    pvsm_path = os.path.join(OUT_DIR, "DriftingBoxComparison.pvsm")
    png_path = os.path.join(OUT_DIR, "DriftingBoxComparison.png")
    SaveState(pvsm_path)
    SaveScreenshot(png_path, layout, ImageResolution=[1600, 1100])
    print(f"Saved {pvsm_path} and {png_path}")


if __name__ == "__main__":
    main()
