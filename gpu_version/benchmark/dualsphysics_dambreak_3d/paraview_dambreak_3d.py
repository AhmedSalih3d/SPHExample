"""Generate a synchronized ParaView state (.pvsm) and screenshot (.png) for the
DualSPHysics 02_Dambreak (3D Kleefsman / SPHERIC Test 2) benchmark.

Usage:
    pvpython --force-offscreen-rendering paraview_dambreak_3d.py <run_dir> [dualsphysics_dir]
"""

import glob
import os
import sys
from paraview.simple import *


def main():
    if len(sys.argv) < 2:
        sys.exit(1)

    run_dir = os.path.abspath(sys.argv[1])
    dsph_dir = os.path.abspath(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] else ""

    vtkhdf_path = os.path.join(run_dir, "Dambreak3D.vtkhdf")
    sph_csv = os.path.join(run_dir, "pressure_p1_sph.csv")
    dsph_csv = os.path.join(run_dir, "pressure_p1_dualsphysics.csv")

    dsph_fluid_files = sorted(glob.glob(os.path.join(dsph_dir, "particles", "PartFluid_*.vtk"))) if dsph_dir else []
    has_dsph_3d = len(dsph_fluid_files) > 0

    paraview.simple._DisableFirstRenderCameraReset()

    layout = CreateLayout("Dambreak3DComparison")
    layout.SplitVertical(0, 0.58)
    if has_dsph_3d:
        layout.SplitHorizontal(1, 0.5)

    # Shared geometry outlines
    tank = Box(registrationName="Tank")
    tank.XLength, tank.YLength, tank.ZLength = 3.22, 1.00, 1.00
    tank.Center = [1.61, 0.0, 0.50]

    obstacle = Box(registrationName="Obstacle")
    obstacle.XLength, obstacle.YLength, obstacle.ZLength = 0.161, 0.403, 0.161
    obstacle.Center = [2.476, 0.0, 0.0805]

    # --- Top-Left: SPHExampleGPU ---
    view_sph = CreateView("RenderView")
    view_sph.ViewSize = [900, 520]
    view_sph.Background = [0.95, 0.96, 0.98]
    view_sph.OrientationAxesVisibility = 0
    AssignViewToLayout(view=view_sph, layout=layout, hint=3 if has_dsph_3d else 1)

    sph_src = OpenDataFile(vtkhdf_path)
    sph_src.UpdatePipeline()
    sph_pts = ConvertToPointCloud(registrationName="SPH_Points", Input=sph_src)
    sph_fluid = Threshold(registrationName="SPH_Fluid", Input=sph_pts)
    sph_fluid.Scalars = ["POINTS", "GroupMarker"]
    sph_fluid.ThresholdMethod = "Between"
    sph_fluid.LowerThreshold = 1.5
    sph_fluid.UpperThreshold = 2.5

    sph_disp = Show(sph_fluid, view_sph)
    sph_disp.Representation = "Point Gaussian"
    sph_disp.GaussianRadius = 0.016
    sph_disp.ShaderPreset = "Sphere"
    ColorBy(sph_disp, ("POINTS", "Velocity", "Magnitude"))
    vel_lut = GetColorTransferFunction("Velocity")
    vel_lut.ApplyPreset("Cool to Warm", True)
    vel_lut.RescaleTransferFunction(0.0, 3.5)

    t_disp = Show(tank, view_sph)
    t_disp.Representation = "Wireframe"
    t_disp.DiffuseColor = [0.25, 0.25, 0.25]

    o_disp = Show(obstacle, view_sph)
    o_disp.DiffuseColor = [0.75, 0.25, 0.20]

    title_sph = Text(registrationName="Title_SPH")
    title_sph.Text = "SPHExampleGPU (3D WCSPH + UpdatedMDBCNoPenetration)"
    ts = Show(title_sph, view_sph)
    ts.WindowLocation = "Upper Left Corner"
    ts.FontSize = 14
    ts.Color = [0.1, 0.1, 0.1]

    time_sph = AnnotateTime(registrationName="Time_SPH")
    time_sph.Format = "t = {time:.2f} s"
    tm = Show(time_sph, view_sph)
    tm.WindowLocation = "Upper Right Corner"
    tm.FontSize = 14
    tm.Color = [0.1, 0.1, 0.1]

    view_sph.CameraPosition = [1.61, -3.6, 1.8]
    view_sph.CameraFocalPoint = [1.61, 0.0, 0.35]
    view_sph.CameraViewUp = [0.0, 0.0, 1.0]

    # --- Top-Right: DualSPHysics v6.0 ---
    if has_dsph_3d:
        view_dsph = CreateView("RenderView")
        view_dsph.ViewSize = [900, 520]
        view_dsph.Background = [0.95, 0.96, 0.98]
        view_dsph.OrientationAxesVisibility = 0
        AssignViewToLayout(view=view_dsph, layout=layout, hint=4)

        dsph_raw = LegacyVTKReader(registrationName="DualSPHysics_Raw", FileNames=dsph_fluid_files)
        dsph_sync = TemporalShiftScale(registrationName="DualSPHysics_Synced", Input=dsph_raw)
        dsph_sync.Scale = 0.01

        dsph_disp = Show(dsph_sync, view_dsph)
        dsph_disp.Representation = "Point Gaussian"
        dsph_disp.GaussianRadius = 0.016
        dsph_disp.ShaderPreset = "Sphere"
        ColorBy(dsph_disp, ("POINTS", "Vel", "Magnitude"))
        dsph_lut = GetColorTransferFunction("Vel")
        dsph_lut.ApplyPreset("Cool to Warm", True)
        dsph_lut.RescaleTransferFunction(0.0, 3.5)

        t_disp2 = Show(tank, view_dsph)
        t_disp2.Representation = "Wireframe"
        t_disp2.DiffuseColor = [0.25, 0.25, 0.25]

        o_disp2 = Show(obstacle, view_dsph)
        o_disp2.DiffuseColor = [0.75, 0.25, 0.20]

        title_dsph = Text(registrationName="Title_DSPH")
        title_dsph.Text = "DualSPHysics v6.0 (3D WCSPH + mDBC NoPenetration)"
        td = Show(title_dsph, view_dsph)
        td.WindowLocation = "Upper Left Corner"
        td.FontSize = 14
        td.Color = [0.1, 0.1, 0.1]

        time_dsph = AnnotateTime(registrationName="Time_DSPH")
        time_dsph.Format = "t = {time:.2f} s"
        tmd = Show(time_dsph, view_dsph)
        tmd.WindowLocation = "Upper Right Corner"
        tmd.FontSize = 14
        tmd.Color = [0.1, 0.1, 0.1]

        view_dsph.CameraPosition = [1.61, -3.6, 1.8]
        view_dsph.CameraFocalPoint = [1.61, 0.0, 0.35]
        view_dsph.CameraViewUp = [0.0, 0.0, 1.0]

    # --- Bottom: Pressure P1 XY Chart ---
    chart = CreateView("XYChartView")
    chart.ViewSize = [1800, 380]
    chart.ChartTitle = "Obstacle Front-Face Pressure P1 at (2.3955, -0.0255, 0.0264) m — SPHERIC Test 2"
    chart.BottomAxisTitle = "Time [s]"
    chart.LeftAxisTitle = "Pressure [Pa]"
    AssignViewToLayout(view=chart, layout=layout, hint=2)

    if os.path.isfile(dsph_csv):
        dsph_p_src = CSVReader(registrationName="DualSPHysics_P1", FileName=[dsph_csv])
        d_disp = Show(dsph_p_src, chart)
        d_disp.UseIndexForXAxis = 0
        d_disp.XArrayName = "time"
        d_disp.SeriesVisibility = ["pressure_pa"]
        d_disp.SeriesLabel = ["pressure_pa", "DualSPHysics v6.0"]
        d_disp.SeriesColor = ["pressure_pa", "0.85", "0.25", "0.10"]
        d_disp.SeriesLineThickness = ["pressure_pa", "2.0"]

    if os.path.isfile(sph_csv):
        sph_p_src = CSVReader(registrationName="SPHExampleGPU_P1", FileName=[sph_csv])
        s_disp = Show(sph_p_src, chart)
        s_disp.UseIndexForXAxis = 0
        s_disp.XArrayName = "time"
        s_disp.SeriesVisibility = ["pressure_pa"]
        s_disp.SeriesLabel = ["pressure_pa", "SPHExampleGPU"]
        s_disp.SeriesColor = ["pressure_pa", "0.10", "0.45", "0.85"]
        s_disp.SeriesLineThickness = ["pressure_pa", "2.0"]

    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = 0.55
    RenderAllViews()

    pvsm_path = os.path.join(run_dir, "Dambreak3DComparison.pvsm")
    png_path = os.path.join(run_dir, "Dambreak3DComparison.png")
    SaveState(pvsm_path)
    SaveScreenshot(png_path, layout, ImageResolution=[1800, 900])
    print(f"Saved ParaView state: {pvsm_path}")
    print(f"Saved ParaView screenshot: {png_path}")


if __name__ == "__main__":
    main()
