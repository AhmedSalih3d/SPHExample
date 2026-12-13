"""Create a ParaView state and screenshot for SPHERIC Test 22 (Taylor-Green vortex).

Top panel: animated 2D bi-periodic vortex field colored by velocity magnitude.
Bottom left: average kinetic energy per unit mass vs Antuono & Marrone (2024).
Bottom right: dimensionless pressure at domain center (0.5L, 0.5L) vs analytical.
"""
import csv
import runpy
import sys
from pathlib import Path

from paraview.simple import (
    AssignViewToLayout,
    CSVReader,
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetDisplayProperties,
    GetLayout,
    GetSources,
    GetViews,
    Render,
    RenderAllViews,
    SaveScreenshot,
    SaveState,
    SetActiveView,
    Show,
)


def _ensure_two_col_csvs(results: Path, pressure_time):
    """Split legacy combined taylor_green_comparison.csv into 2-column CSVs if needed."""
    combined = results / "taylor_green_comparison.csv"
    specs = (
        ("ke_sim.csv", "time_s", "time", "ke_sim"),
        ("ke_exact.csv", "time_s", "time", "ke_exact"),
        ("p_center_sim.csv", *pressure_time, "p_center_sim"),
        ("p_center_exact.csv", *pressure_time, "p_center_exact"),
    )
    if not combined.is_file():
        return
    needs_write = False
    for fname, _, _, y_col in specs:
        p = results / fname
        if not p.is_file():
            needs_write = True
            break
        first_line = p.read_text(encoding="utf-8").splitlines()[0] if p.stat().st_size > 0 else ""
        if y_col not in first_line:
            needs_write = True
            break
    if not needs_write:
        return
    with combined.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for fname, x_out, x_in, y_col in specs:
        with (results / fname).open("w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow((x_out, y_col))
            for r in rows:
                w.writerow((r[x_in], r[y_col]))


def make_tg_plot(args):
    results = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    isph = getattr(args, "isph", False)
    pressure_time = ("time_s", "time") if isph else ("acoustic_time", "acoustic_time")
    reference = "Analytical (incompressible)" if isph else "Analytical (Antuono & Marrone, 2024)"
    _ensure_two_col_csvs(results, pressure_time)

    sim_state = Path(args.simulation_state)
    particle_view = None
    if sim_state.is_file():
        runpy.run_path(str(sim_state.resolve()))
        render_views = [v for v in GetViews() if v.GetXMLName() == "RenderView"]
        if len(render_views) != 1:
            raise ValueError("Expected exactly one RenderView in the simulation state")
        particle_view = render_views[0]
        layout = GetLayout(particle_view)
        particle_view.InteractionMode = "2D"
        particle_view.CameraParallelProjection = 1
        particle_view.CameraPosition = [0.5, 0.5, 2.5]
        particle_view.CameraFocalPoint = [0.5, 0.5, 0.0]
        particle_view.CameraViewUp = [0.0, 1.0, 0.0]
        particle_view.CameraParallelScale = 0.56
        dx = float(getattr(args, "dx", 0.01))
        for src in GetSources().values():
            try:
                d = GetDisplayProperties(src, view=particle_view)
                if getattr(d, "Representation", None) == "Point Gaussian":
                    d.GaussianRadius = 0.65 * dx
                    d.ShaderPreset = "Plain circle"
            except Exception:
                pass
        chart_root = layout.SplitViewVertical(particle_view, 0.52)
    else:
        layout = CreateLayout(name="SPHERIC Test 22")
        chart_root = 0

    # Finalize ALL layout splits before adding any XYChartRepresentation so Qt
    # never re-initializes SeriesVisibility on an already-populated chart.
    ke_chart = CreateView("XYChartView")
    AssignViewToLayout(view=ke_chart, layout=layout, hint=chart_root)
    p_hint = layout.SplitViewHorizontal(ke_chart, 0.5)
    p_chart = CreateView("XYChartView")
    AssignViewToLayout(view=p_chart, layout=layout, hint=p_hint)

    def add_curve(chart, filename, reg_name, x_col, y_col, label, color, lstyle):
        csv_path = results / filename
        if not csv_path.is_file():
            return
        reader = CSVReader(registrationName=reg_name, FileName=[str(csv_path.resolve())])
        reader.UpdatePipeline()
        disp = Show(reader, chart, "XYChartRepresentation")
        disp.UseIndexForXAxis = 0
        disp.XArrayName = x_col
        Render(chart)
        disp.SeriesVisibility = [y_col]
        disp.SeriesLabel = [y_col, label]
        disp.SeriesColor = [y_col, *(str(c) for c in color)]
        disp.SeriesLineStyle = [y_col, lstyle]
        disp.SeriesLineThickness = [y_col, "2"]
        disp.SeriesMarkerStyle = [y_col, "0"]
        Render(chart)

    ke_chart.ChartTitle = f"{args.title} — Kinetic energy"
    ke_chart.BottomAxisTitle = "Time t (s)"
    ke_chart.LeftAxisTitle = "Average KE per unit mass (m²/s²)"
    ke_chart.ShowBottomAxisGrid = 1
    ke_chart.ShowLeftAxisGrid = 1
    ke_chart.ShowLegend = 1
    add_curve(ke_chart, "ke_sim.csv", "ke_sim", "time_s", "ke_sim", "SPHExampleGPU", (0.12, 0.47, 0.71), "1")
    add_curve(ke_chart, "ke_exact.csv", "ke_exact", "time_s", "ke_exact", reference, (0.10, 0.10, 0.10), "2")

    p_chart.ChartTitle = "Center pressure p(0.5L, 0.5L) / (ρ₀ U₀²)"
    p_chart.BottomAxisTitle = "Time t (s)" if isph else "Acoustic time t c₀ / L"
    p_chart.LeftAxisTitle = "Dimensionless pressure p*"
    p_chart.ShowBottomAxisGrid = 1
    p_chart.ShowLeftAxisGrid = 1
    p_chart.ShowLegend = 1
    add_curve(p_chart, "p_center_sim.csv", "p_center_sim", pressure_time[0], "p_center_sim", "SPHExampleGPU", (0.12, 0.47, 0.71), "1")
    add_curve(p_chart, "p_center_exact.csv", "p_center_exact", pressure_time[0], "p_center_exact", reference, (0.10, 0.10, 0.10), "2")

    is_headless = "pvpython" in Path(sys.executable).name.lower()
    if is_headless:
        layout.SetSize(1600, 1100)
    GetAnimationScene().UpdateAnimationUsingDataTimeSteps()
    if particle_view is not None:
        SetActiveView(particle_view)
    RenderAllViews()

    state_path = output / "TaylorGreenComparison.pvsm"
    png_path = output / "TaylorGreenComparison.png"
    SaveState(str(state_path.resolve()))
    if is_headless:
        SaveScreenshot(str(png_path.resolve()), layout, ImageResolution=[1600, 1100])
    else:
        SaveScreenshot(str(png_path.resolve()), layout)
    print(f"Saved ParaView state: {state_path}")
    print(f"Saved ParaView screenshot: {png_path}")
