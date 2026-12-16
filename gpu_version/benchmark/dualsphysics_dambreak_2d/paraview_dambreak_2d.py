"""Create a configurable ParaView state (*.pvsm) and screenshot for the DualSPHysics 2D Dam Break benchmark.

Top panel: animated 2D particle view of the 4.0 m x 3.0 m tank with the horizontal
SWL gauge line at z = 0.03 m.
Bottom panel: XYChartView comparing front position from the left wall against
Koshizuka & Oka (1996) experimental data and (when available) DualSPHysics.
"""
import runpy
import sys
from pathlib import Path

from paraview.simple import (
    AnnotateTime,
    AssignViewToLayout,
    CSVReader,
    ColorBy,
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetColorTransferFunction,
    GetLayout,
    GetViews,
    LegacyVTKReader,
    Line,
    Render,
    RenderAllViews,
    SaveScreenshot,
    SaveState,
    SetActiveView,
    Show,
    TemporalShiftScale,
    Text,
)


def make_dambreak_2d_comparison(args):
    results = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    sim_state = Path(args.simulation_state)
    ds_particles_arg = getattr(args, "dualsphysics_particles_dir", "")
    ds_particles_dir = Path(ds_particles_arg) if ds_particles_arg else None
    z_gauge = float(getattr(args, "z_gauge", 0.03))
    tank_length = float(getattr(args, "tank_length", 4.0))
    tank_height = float(getattr(args, "tank_height", 3.0))
    t_max_chart = float(getattr(args, "chart_t_max", 0.80))
    anim_time = float(getattr(args, "animation_time", 0.50))

    particle_view = None
    if sim_state.is_file():
        runpy.run_path(str(sim_state.resolve()))
        render_views = [v for v in GetViews() if v.GetXMLName() == "RenderView"]
        if len(render_views) != 1:
            raise ValueError("Expected exactly one RenderView in the simulation state")
        particle_view = render_views[0]
        layout = GetLayout(particle_view)
        particle_view.InteractionMode = "2D"
        particle_view.CameraPosition = [0.5 * tank_length, 0.5 * tank_height, 8.0]
        particle_view.CameraFocalPoint = [0.5 * tank_length, 0.5 * tank_height, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.60 * tank_height

        # Show the horizontal SWL gauge line at z = 0.03 m
        gauge_line = Line(registrationName="SWL Gauge (z = 0.03 m)")
        gauge_line.Point1 = [-0.05, z_gauge, 0.02]
        gauge_line.Point2 = [tank_length + 0.05, z_gauge, 0.02]
        gauge_line.Resolution = 1
        disp_line = Show(gauge_line, particle_view, "GeometryRepresentation")
        disp_line.ColorArrayName = ["POINTS", ""]
        disp_line.DiffuseColor = [1.0, 0.90, 0.15]
        disp_line.AmbientColor = [1.0, 0.90, 0.15]
        disp_line.Ambient = 1.0
        disp_line.LineWidth = 2.5

        sph_time = AnnotateTime(registrationName="SPHExampleGPU Time")
        sph_time.Format = "t = %.2f s"
        disp_sph_time = Show(sph_time, particle_view, "TextSourceRepresentation")
        disp_sph_time.WindowLocation = "Upper Right Corner"

        chart_hint = layout.SplitViewVertical(particle_view, 0.54)

        # Add side-by-side DualSPHysics v6.0 particle RenderView if VTK files exist
        if ds_particles_dir is not None and ds_particles_dir.is_dir():
            fluid_vtks = sorted(ds_particles_dir.glob("PartFluid_*.vtk"))
            bound_vtk = ds_particles_dir / "PartBound_0000.vtk"
            if fluid_vtks:
                ds_hint = layout.SplitViewHorizontal(particle_view, 0.5)
                ds_view = CreateView("RenderView")
                AssignViewToLayout(view=ds_view, layout=layout, hint=ds_hint)
                ds_view.InteractionMode = "2D"
                # DualSPHysics 2D lies in the X-Z plane (y = 0)
                ds_view.CameraPosition = [0.5 * tank_length, -8.0, 0.5 * tank_height]
                ds_view.CameraFocalPoint = [0.5 * tank_length, 0.0, 0.5 * tank_height]
                ds_view.CameraViewUp = [0.0, 0.0, 1.0]
                ds_view.CameraParallelScale = 0.60 * tank_height

                ds_fluid_raw = LegacyVTKReader(
                    registrationName="DualSPHysics v6.0 Fluid Raw",
                    FileNames=[str(p.resolve()) for p in fluid_vtks],
                )
                # DualSPHysics legacy VTK series uses integer frame indices 0..N (TimeOut = 0.01 s);
                # scale by 0.01 so playback aligns 1-to-1 with SPHExampleGPU VTKHDF timestamps.
                ds_fluid = TemporalShiftScale(
                    registrationName="DualSPHysics v6.0 Fluid",
                    Input=ds_fluid_raw,
                )
                ds_fluid.Scale = 0.01
                ds_fluid.UpdatePipeline()
                disp_f = Show(ds_fluid, ds_view, "GeometryRepresentation")
                disp_f.Representation = "Points"
                disp_f.PointSize = 3.0
                ColorBy(disp_f, ("POINTS", "Vel", "Magnitude"))
                vel_lut = GetColorTransferFunction("Vel")
                vel_lut.RescaleTransferFunction(0.0, 6.0)
                disp_f.SetScalarBarVisibility(ds_view, True)

                if bound_vtk.is_file():
                    ds_bound = LegacyVTKReader(
                        registrationName="DualSPHysics v6.0 Bound",
                        FileNames=[str(bound_vtk.resolve())],
                    )
                    ds_bound.UpdatePipeline()
                    disp_b = Show(ds_bound, ds_view, "GeometryRepresentation")
                    disp_b.Representation = "Points"
                    disp_b.PointSize = 3.0
                    disp_b.ColorArrayName = ["POINTS", ""]
                    disp_b.DiffuseColor = [0.35, 0.35, 0.35]

                ds_gauge = Line(registrationName="DSPH SWL Gauge (z = 0.03 m)")
                ds_gauge.Point1 = [-0.05, -0.02, z_gauge]
                ds_gauge.Point2 = [tank_length + 0.05, -0.02, z_gauge]
                ds_gauge.Resolution = 1
                disp_dg = Show(ds_gauge, ds_view, "GeometryRepresentation")
                disp_dg.ColorArrayName = ["POINTS", ""]
                disp_dg.DiffuseColor = [1.0, 0.90, 0.15]
                disp_dg.AmbientColor = [1.0, 0.90, 0.15]
                disp_dg.Ambient = 1.0
                disp_dg.LineWidth = 2.5

                ds_label = Text(registrationName="DualSPHysics Label")
                ds_label.Text = "DualSPHysics v6.0 | mDBC No-slip | dp = 0.01 m"
                disp_lbl = Show(ds_label, ds_view, "TextSourceRepresentation")
                disp_lbl.WindowLocation = "Upper Left Corner"

                ds_time = AnnotateTime(registrationName="DualSPHysics Time")
                ds_time.Format = "t = %.2f s"
                disp_ds_time = Show(ds_time, ds_view, "TextSourceRepresentation")
                disp_ds_time.WindowLocation = "Upper Right Corner"
    else:
        layout = CreateLayout(name="DualSPHysics 2D Dam Break")
        chart_hint = 0

    chart = CreateView("XYChartView")
    AssignViewToLayout(view=chart, layout=layout, hint=chart_hint)
    chart.ChartTitle = "2D Dam Break Front Position (SWL Gauge z = 0.03 m)"
    chart.BottomAxisTitle = "Time (s)"
    chart.LeftAxisTitle = "Front Position from Left Wall (m)"
    chart.BottomAxisUseCustomRange = 1
    chart.BottomAxisRangeMinimum = 0.0
    chart.BottomAxisRangeMaximum = t_max_chart
    chart.LeftAxisUseCustomRange = 1
    chart.LeftAxisRangeMinimum = 0.8
    chart.LeftAxisRangeMaximum = 4.2
    chart.ShowBottomAxisGrid = 1
    chart.ShowLeftAxisGrid = 1
    chart.ShowLegend = 1

    series_specs = (
        ("front_sph.csv", "SPHExampleGPU", (0.12, 0.47, 0.71), "1", "0"),
        ("front_dualsphysics.csv", "DualSPHysics", (0.84, 0.15, 0.16), "2", "0"),
        ("front_exp.csv", "Exp. (Koshizuka & Oka 1996)", (0.10, 0.10, 0.10), "0", "4"),
    )
    for fname, label, color, lstyle, mstyle in series_specs:
        csv_path = results / fname
        if not csv_path.is_file():
            continue
        reader = CSVReader(registrationName=label, FileName=[str(csv_path.resolve())])
        reader.UpdatePipeline()
        disp = Show(reader, chart, "XYChartRepresentation")
        disp.UseIndexForXAxis = 0
        disp.XArrayName = "time_s"
        Render(chart)
        disp.SeriesVisibility = ["x_front_m"]
        disp.SeriesLabel = ["x_front_m", label]
        disp.SeriesColor = ["x_front_m", *(str(c) for c in color)]
        disp.SeriesLineStyle = ["x_front_m", lstyle]
        disp.SeriesLineThickness = ["x_front_m", "2"]
        disp.SeriesMarkerStyle = ["x_front_m", mstyle]
        if mstyle != "0":
            disp.SeriesMarkerSize = ["x_front_m", "7"]
        Render(chart)

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1600, 1100)

    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = anim_time
    if sim_state.is_file():
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / "Dambreak2DComparison.pvsm"
    png_path = output / "Dambreak2DComparison.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1600, 1100])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
