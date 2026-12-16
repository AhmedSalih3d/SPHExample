import os
import glob
from paraview.simple import *

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CASE_DIR, "output")
DSPH_DIR = r"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\06_MooredBox\MooredBox_dp06_out"

VTKHDF_PATH = os.path.join(OUT_DIR, "MooredBox3D.vtkhdf")
SPH_BOX_CSV = os.path.join(OUT_DIR, "sph_moored_box_motion.csv")
DSPH_FLUID_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFluid_*.vtk")
DSPH_FLOAT_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFloat_*.vtk")

DT_OUT = 1.60 / 20.0  # 0.08 s
TARGET_TIME = 6.40


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dsph_fluid_files = sorted(glob.glob(DSPH_FLUID_PATTERN))
    dsph_float_files = sorted(glob.glob(DSPH_FLOAT_PATTERN))
    assert dsph_fluid_files, f"No DualSPHysics fluid VTKs found at {DSPH_FLUID_PATTERN}"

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

    dsph_fluid_raw = LegacyVTKReader(registrationName="DSPH_Fluid_Raw", FileNames=dsph_fluid_files)
    dsph_fluid = TemporalShiftScale(registrationName="DSPH_Fluid", Input=dsph_fluid_raw)
    dsph_fluid.Scale = DT_OUT
    dsph_float_raw = LegacyVTKReader(registrationName="DSPH_Float_Raw", FileNames=dsph_float_files)
    dsph_float = TemporalShiftScale(registrationName="DSPH_Float", Input=dsph_float_raw)
    dsph_float.Scale = DT_OUT

    view_sph = GetActiveViewOrCreate("RenderView")
    layout = GetLayout()
    view_dsph = CreateView("RenderView")
    view_chart = CreateView("XYChartView")

    layout.SplitVertical(0, 0.34)
    layout.SplitVertical(2, 0.50)
    layout.AssignView(1, view_sph)
    layout.AssignView(5, view_dsph)
    layout.AssignView(6, view_chart)

    d_sph_f = Show(sph_fluid, view_sph)
    ColorBy(d_sph_f, ("POINTS", "Velocity", "Magnitude"))
    d_sph_f.PointSize = 3.5
    vel_lut = GetColorTransferFunction("Velocity")
    vel_lut.ApplyPreset("Cool to Warm", True)
    vel_lut.RescaleTransferFunction(0.0, 0.8)

    d_sph_box = Show(sph_box, view_sph)
    d_sph_box.DiffuseColor = [0.95, 0.65, 0.15]
    d_sph_box.PointSize = 6.0

    t1 = Text(registrationName="Title_SPH")
    t1.Text = "SPHExampleGPU (3D Moored Box, dp=0.0625m, 85.2 s, 2.4x faster)"
    td1 = Show(t1, view_sph)
    td1.WindowLocation = "Upper Left Corner"
    td1.FontSize = 10

    at1 = AnnotateTime(registrationName="Time_SPH")
    at1.Format = "t = {time:.2f} s"
    atd1 = Show(at1, view_sph)
    atd1.WindowLocation = "Upper Right Corner"
    atd1.FontSize = 10

    d_dsph_f = Show(dsph_fluid, view_dsph)
    ColorBy(d_dsph_f, ("POINTS", "Vel", "Magnitude"))
    d_dsph_f.PointSize = 3.5
    vel_lut_d = GetColorTransferFunction("Vel")
    vel_lut_d.ApplyPreset("Cool to Warm", True)
    vel_lut_d.RescaleTransferFunction(0.0, 0.8)

    d_dsph_box = Show(dsph_float, view_dsph)
    d_dsph_box.DiffuseColor = [0.95, 0.65, 0.15]
    d_dsph_box.PointSize = 6.0

    t2 = Text(registrationName="Title_DSPH")
    t2.Text = "DualSPHysics v6.0 (3D Moored Box, dp=0.0625m, 204.6 s)"
    td2 = Show(t2, view_dsph)
    td2.WindowLocation = "Upper Left Corner"
    td2.FontSize = 10

    at2 = AnnotateTime(registrationName="Time_DSPH")
    at2.Format = "t = {time:.2f} s"
    atd2 = Show(at2, view_dsph)
    atd2.WindowLocation = "Upper Right Corner"
    atd2.FontSize = 10

    for v in (view_sph, view_dsph):
        v.CameraPosition = [0.0, -4.5, 1.2]
        v.CameraFocalPoint = [0.0, 0.0, -0.15]
        v.CameraViewUp = [0.0, 0.0, 1.0]
        v.CameraParallelProjection = 1
        v.CameraParallelScale = 0.85
        v.OrientationAxesVisibility = 0

    r_sph = CSVReader(registrationName="SPH_Moored_Motion", FileName=[SPH_BOX_CSV])
    d_c_sph = Show(r_sph, view_chart)
    d_c_sph.UseIndexForXAxis = 0
    d_c_sph.XArrayName = "time"
    d_c_sph.SeriesVisibility = ["center_x", "center_z"]
    d_c_sph.SeriesLabel = ["center_x", "Surge x(t) [m]", "center_z", "Heave z(t) [m]"]
    d_c_sph.SeriesColor = ["center_x", "0.12", "0.47", "0.71", "center_z", "0.85", "0.15", "0.15"]
    d_c_sph.SeriesLineThickness = ["center_x", "2", "center_z", "2"]

    view_chart.ChartTitle = "3D Moored Box Surge x(t) and Heave z(t)"
    view_chart.ChartTitleFontSize = 12
    view_chart.BottomAxisTitle = "Time [s]"
    view_chart.BottomAxisTitleFontSize = 10
    view_chart.BottomAxisLabelFontSize = 9
    view_chart.LeftAxisTitle = "Position [m]"
    view_chart.LeftAxisTitleFontSize = 10
    view_chart.LeftAxisLabelFontSize = 9
    view_chart.LegendLocation = "TopLeft"
    view_chart.LegendFontSize = 9

    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = TARGET_TIME
    RenderAllViews()

    pvsm_path = os.path.join(OUT_DIR, "MooredBoxComparison.pvsm")
    png_path = os.path.join(OUT_DIR, "MooredBoxComparison.png")
    SaveState(pvsm_path)
    SaveScreenshot(png_path, layout, ImageResolution=[1600, 1100])
    print(f"Saved {pvsm_path} and {png_path}")


if __name__ == "__main__":
    main()
