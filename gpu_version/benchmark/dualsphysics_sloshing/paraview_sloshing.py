"""Generate a synchronized ParaView state (.pvsm) and screenshot (.png) for the
DualSPHysics 01_Sloshing (SPHERIC Test 10) 3D benchmark.

Usage:
    pvpython --force-offscreen-rendering paraview_sloshing.py <run_dir> [dualsphysics_dir]
"""

import glob
import os
import sys
from paraview.simple import *


def main():
    if len(sys.argv) < 2:
        print("Usage: pvpython paraview_sloshing.py <run_dir> [dualsphysics_dir]")
        sys.exit(1)

    run_dir = os.path.abspath(sys.argv[1])
    dsph_dir = os.path.abspath(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] else ""

    vtkhdf_path = os.path.join(run_dir, "Sloshing.vtkhdf")
    sph_csv = os.path.join(run_dir, "pressure_sph.csv")
    exp_csv = os.path.join(run_dir, "pressure_exp.csv")
    dsph_csv = os.path.join(run_dir, "pressure_dualsphysics.csv")

    dsph_fluid_files = sorted(glob.glob(os.path.join(dsph_dir, "particles", "PartFluid_*.vtk"))) if dsph_dir else []
    dsph_bound_file = os.path.join(dsph_dir, "particles", "PartBound_0000.vtk") if dsph_dir else ""
    has_dsph_3d = len(dsph_fluid_files) > 0

    paraview.simple._DisableFirstRenderCameraReset()

    # Layout: top row = 3D views (SPHExampleGPU | DualSPHysics v6.0), bottom = Sensor 1 Pressure XY chart
    layout = CreateLayout("SloshingComparison")
    layout.SplitVertical(0, 0.58)
    if has_dsph_3d:
        layout.SplitHorizontal(1, 0.5)

    # --- Top-Left: SPHExampleGPU 3D View ---
    view_sph = CreateView("RenderView")
    view_sph.ViewSize = [900, 520]
    if hasattr(view_sph, "UseColorPaletteForBackground"):
        view_sph.UseColorPaletteForBackground = 0
    view_sph.Background = [0.96, 0.96, 0.98]
    view_sph.OrientationAxesVisibility = 0
    AssignViewToLayout(view=view_sph, layout=layout, hint=3 if has_dsph_3d else 1)

    sph_src = OpenDataFile(vtkhdf_path)
    sph_src.UpdatePipeline()
    sph_pts = ConvertToPointCloud(registrationName="SPH_PointCloud", Input=sph_src)
    sph_fluid = Threshold(registrationName="SPH_Fluid", Input=sph_pts)
    sph_fluid.Scalars = ["POINTS", "GroupMarker"]
    sph_fluid.ThresholdMethod = "Between"
    sph_fluid.LowerThreshold = 1.5
    sph_fluid.UpperThreshold = 2.5
    sph_fluid.UpdatePipeline()

    sph_disp = Show(sph_fluid, view_sph)
    sph_disp.Representation = "Point Gaussian"
    sph_disp.GaussianRadius = 0.005
    sph_disp.ShaderPreset = "Sphere"
    ColorBy(sph_disp, ("POINTS", "Velocity", "Magnitude"))
    vel_lut = GetColorTransferFunction("Velocity")
    vel_lut.ApplyPreset("Cool to Warm", True)
    vel_lut.RescaleTransferFunction(0.0, 2.0)

    # Tank wireframe box
    tank_box = Box(registrationName="TankOutline")
    tank_box.XLength = 0.900
    tank_box.YLength = 0.062
    tank_box.ZLength = 0.508
    tank_box.Center = [0.0, 0.0, 0.254]
    tank_disp = Show(tank_box, view_sph)
    tank_disp.Representation = "Wireframe"
    tank_disp.AmbientColor = [0.25, 0.25, 0.25]
    tank_disp.DiffuseColor = [0.25, 0.25, 0.25]
    tank_disp.LineWidth = 1.5

    # Sensor 1 marker at (-0.450, 0.0, 0.093)
    sensor_sphere = Sphere(registrationName="Sensor1")
    sensor_sphere.Center = [-0.450, 0.0, 0.093]
    sensor_sphere.Radius = 0.012
    sensor_disp = Show(sensor_sphere, view_sph)
    sensor_disp.AmbientColor = [0.9, 0.1, 0.1]
    sensor_disp.DiffuseColor = [0.9, 0.1, 0.1]

    title_sph = Text(registrationName="Title_SPH")
    run_name = os.path.basename(os.path.normpath(run_dir))
    cp_label = " + ConservativePressure" if ("_cp" in run_name) else ""
    title_sph.Text = f"SPHExampleGPU (3D WCSPH + UpdatedMDBCNoPenetration{cp_label})"
    title_sph_disp = Show(title_sph, view_sph)
    title_sph_disp.WindowLocation = "Upper Left Corner"
    title_sph_disp.FontSize = 14
    title_sph_disp.Color = [0.1, 0.1, 0.1]

    time_sph = AnnotateTime(registrationName="Time_SPH")
    time_sph.Format = "t = {time:.2f} s"
    time_sph_disp = Show(time_sph, view_sph)
    time_sph_disp.WindowLocation = "Upper Right Corner"
    time_sph_disp.FontSize = 14
    time_sph_disp.Color = [0.1, 0.1, 0.1]

    # Front elevation camera (looking along +Y at the X-Z plane)
    view_sph.CameraPosition = [0.0, -1.35, 0.24]
    view_sph.CameraFocalPoint = [0.0, 0.0, 0.24]
    view_sph.CameraViewUp = [0.0, 0.0, 1.0]
    view_sph.CameraParallelScale = 0.35

    # --- Top-Right: DualSPHysics v6.0 3D View (synchronized via TemporalShiftScale) ---
    if has_dsph_3d:
        view_dsph = CreateView("RenderView")
        view_dsph.ViewSize = [900, 520]
        if hasattr(view_dsph, "UseColorPaletteForBackground"):
            view_dsph.UseColorPaletteForBackground = 0
        view_dsph.Background = [0.96, 0.96, 0.98]
        view_dsph.OrientationAxesVisibility = 0
        AssignViewToLayout(view=view_dsph, layout=layout, hint=4)

        dsph_raw = LegacyVTKReader(registrationName="DualSPHysics_Raw", FileNames=dsph_fluid_files)
        dsph_sync = TemporalShiftScale(registrationName="DualSPHysics_Synced", Input=dsph_raw)
        dsph_sync.Scale = 0.01

        dsph_disp = Show(dsph_sync, view_dsph)
        dsph_disp.Representation = "Point Gaussian"
        dsph_disp.GaussianRadius = 0.005
        dsph_disp.ShaderPreset = "Sphere"
        ColorBy(dsph_disp, ("POINTS", "Vel", "Magnitude"))
        dsph_lut = GetColorTransferFunction("Vel")
        dsph_lut.ApplyPreset("Cool to Warm", True)
        dsph_lut.RescaleTransferFunction(0.0, 2.0)

        tank_disp2 = Show(tank_box, view_dsph)
        tank_disp2.Representation = "Wireframe"
        tank_disp2.AmbientColor = [0.25, 0.25, 0.25]
        tank_disp2.DiffuseColor = [0.25, 0.25, 0.25]
        tank_disp2.LineWidth = 1.5

        sensor_disp2 = Show(sensor_sphere, view_dsph)
        sensor_disp2.AmbientColor = [0.9, 0.1, 0.1]
        sensor_disp2.DiffuseColor = [0.9, 0.1, 0.1]

        title_dsph = Text(registrationName="Title_DSPH")
        title_dsph.Text = "DualSPHysics v6.0 (3D WCSPH + mDBC NoPenetration)"
        title_dsph_disp = Show(title_dsph, view_dsph)
        title_dsph_disp.WindowLocation = "Upper Left Corner"
        title_dsph_disp.FontSize = 14
        title_dsph_disp.Color = [0.1, 0.1, 0.1]

        time_dsph = AnnotateTime(registrationName="Time_DSPH")
        time_dsph.Format = "t = {time:.2f} s"
        time_dsph_disp = Show(time_dsph, view_dsph)
        time_dsph_disp.WindowLocation = "Upper Right Corner"
        time_dsph_disp.FontSize = 14
        time_dsph_disp.Color = [0.1, 0.1, 0.1]

        view_dsph.CameraPosition = [0.0, -1.35, 0.24]
        view_dsph.CameraFocalPoint = [0.0, 0.0, 0.24]
        view_dsph.CameraViewUp = [0.0, 0.0, 1.0]
        view_dsph.CameraParallelScale = 0.35

    # --- Bottom: Sensor 1 Pressure Comparison XY Chart ---
    chart = CreateView("XYChartView")
    chart.ViewSize = [1800, 380]
    chart.ChartTitle = "Sensor 1 Impact Pressure at (-0.450, 0.0, 0.093) m — SPHERIC Test 10"
    chart.BottomAxisTitle = "Time [s]"
    chart.LeftAxisTitle = "Pressure [Pa]"
    AssignViewToLayout(view=chart, layout=layout, hint=2)

    if os.path.isfile(exp_csv):
        exp_src = CSVReader(registrationName="SPHERIC_Experiment", FileName=[exp_csv])
        exp_disp = Show(exp_src, chart)
        exp_disp.UseIndexForXAxis = 0
        exp_disp.XArrayName = "time"
        exp_disp.SeriesVisibility = ["pressure_pa"]
        exp_disp.SeriesLabel = ["pressure_pa", "SPHERIC Test 10 Experiment"]
        exp_disp.SeriesColor = ["pressure_pa", "0.15", "0.15", "0.15"]
        exp_disp.SeriesLineThickness = ["pressure_pa", "1.5"]

    if os.path.isfile(dsph_csv):
        dsph_p_src = CSVReader(registrationName="DualSPHysics_Pressure", FileName=[dsph_csv])
        dsph_p_disp = Show(dsph_p_src, chart)
        dsph_p_disp.UseIndexForXAxis = 0
        dsph_p_disp.XArrayName = "time"
        dsph_p_disp.SeriesVisibility = ["pressure_pa"]
        dsph_p_disp.SeriesLabel = ["pressure_pa", "DualSPHysics v6.0"]
        dsph_p_disp.SeriesColor = ["pressure_pa", "0.85", "0.25", "0.10"]
        dsph_p_disp.SeriesLineThickness = ["pressure_pa", "2.0"]

    if os.path.isfile(sph_csv):
        sph_p_src = CSVReader(registrationName="SPHExampleGPU_Pressure", FileName=[sph_csv])
        sph_p_disp = Show(sph_p_src, chart)
        sph_p_disp.UseIndexForXAxis = 0
        sph_p_disp.XArrayName = "time"
        sph_p_disp.SeriesVisibility = ["pressure_pa"]
        sph_p_disp.SeriesLabel = ["pressure_pa", "SPHExampleGPU"]
        sph_p_disp.SeriesColor = ["pressure_pa", "0.10", "0.45", "0.85"]
        sph_p_disp.SeriesLineThickness = ["pressure_pa", "2.0"]

    # Jump to first major lateral impact (t = 2.40 s), clamped to available timesteps
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    timesteps = list(scene.TimeKeeper.TimestepValues) if scene.TimeKeeper.TimestepValues else []
    scene.AnimationTime = min(2.40, timesteps[-1]) if timesteps else 0.0
    RenderAllViews()

    pvsm_path = os.path.join(run_dir, "SloshingComparison.pvsm")
    png_path = os.path.join(run_dir, "SloshingComparison.png")
    SaveState(pvsm_path)
    SaveScreenshot(png_path, layout, ImageResolution=[1800, 900])
    print(f"Saved ParaView state: {pvsm_path}")
    print(f"Saved ParaView screenshot: {png_path}")


if __name__ == "__main__":
    main()
