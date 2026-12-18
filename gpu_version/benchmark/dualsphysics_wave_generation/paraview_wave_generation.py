import csv
import math
import sys
from pathlib import Path

from paraview.simple import *

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from wave_metrics import (
    FULL, QUICK, diagnostics, fenton5_elevation, gauge_metrics, phase_metrics,
    residual_history, rmse, solver_metrics, sph_only_diagnostics, sph_only_metrics,
    stokes2_elevation, write_summary,
)

CASE = QUICK if "--quick" in sys.argv else FULL
RUN = ROOT if CASE == QUICK else ROOT / "full"
SYMMETRIC = "--symmetric-pressure" in sys.argv
CONSERVATIVE = "--conservative-pressure" in sys.argv
if sum(bool(flag) for flag in (SYMMETRIC, CONSERVATIVE, "--corrected-pressure" in sys.argv)) > 1:
    raise ValueError("Pass at most one of --symmetric-pressure, --conservative-pressure, or --corrected-pressure")
CORRECTED = not SYMMETRIC and not CONSERVATIVE
TRIM_BOTH = "--trim-both" in sys.argv
TRIM_PISTON = TRIM_BOTH or "--trim-harmonic" in sys.argv
if TRIM_BOTH and "--trim-harmonic" in sys.argv:
    raise ValueError("Select a single piston trim")
if TRIM_PISTON and (CASE == QUICK or "--theory-only" in sys.argv or not CORRECTED):
    raise ValueError("Piston trims require the full corrected-pressure case with the recorded piston")
TARGET_STOKES = TRIM_PISTON or "--target-stokes-gauge" in sys.argv
TARGET_FOLDER = "harmonic_and_gain" if TRIM_BOTH else "harmonic_only" if TRIM_PISTON else "target_stokes"
OUTPUT_ROOT = RUN / TARGET_FOLDER if TARGET_STOKES else RUN
OUT = OUTPUT_ROOT / ("output_symmetric" if SYMMETRIC else ("output_conservative" if CONSERVATIVE else "output"))
REF = RUN / "reference"
# The original DualSPHysics run has a different piston command in targeting mode.
THEORY_ONLY = TARGET_STOKES or "--theory-only" in sys.argv or not (REF / "Run.out").is_file()
HDF = OUT / "WaveGeneration2D.vtkhdf"
BLUE = [0.02, 0.43, 0.78]
ORANGE = [0.89, 0.32, 0.08]
GREEN = [0.09, 0.58, 0.41]
INK = [0.12, 0.19, 0.29]


def trace(path, column, dual=False):
    with path.open(encoding="utf-8-sig") as file:
        if dual:
            header = next(line for line in file if "Time [s]" in line)
            reader = csv.DictReader(file, fieldnames=header.strip().split(";"), delimiter=";")
            column = next(name for name in reader.fieldnames if column in name)
        else:
            reader = csv.DictReader(file)
        rows = [(float(row["Time [s]" if dual else "time"]), float(row[column])) for row in reader]
    if len(rows) < 2 or not all(math.isfinite(t) and math.isfinite(y) for t, y in rows):
        raise ValueError(f"Invalid elevation samples in {path}")
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Times must increase in {path}")
    samples = [(t, y) for t, y in rows if 0 <= t <= CASE.end + 0.001]
    if len(samples) < 2:
        raise ValueError(f"No usable trace in the simulation interval in {path}")
    return samples


def series(view, name, rows, color, dashed=False, field="Elevation"):
    path = OUT / (name + " " + field + ".csv")
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", field])
        writer.writerows(rows)
    source = CSVReader(registrationName=path.stem, FileName=[str(path)])
    display = Show(source, view)
    display.UseIndexForXAxis = 0
    display.XArrayName = "time"
    display.SeriesVisibility = [field]
    display.SeriesLabel = [field, name]
    display.SeriesColor = [field] + [str(c) for c in color]
    display.SeriesLineThickness = [field, "2" if dashed else "3"]
    if dashed:
        display.SeriesLineStyle = [field, "2"]


def format_chart(view, title, unit):
    view.ChartTitle = title
    view.ChartTitleColor = INK
    view.ChartTitleFontSize = 14
    view.BottomAxisTitle = "Time (s)"
    view.LeftAxisTitle = unit
    view.BottomAxisUseCustomRange = 1
    view.BottomAxisRangeMinimum = 0
    view.BottomAxisRangeMaximum = CASE.end
    for axis in ("Bottom", "Left"):
        for prop, value in (("TitleFontSize", 11), ("LabelFontSize", 10), ("GridColor", [0.88, 0.91, 0.94]),
                            ("TitleColor", INK), ("LabelColor", INK)):
            setattr(view, axis + "Axis" + prop, value)
    view.LegendLocation = "TopLeft"
    view.LegendFontSize = 12
    view.HideTimeMarker = 0


def chart(view, metrics):
    sph = trace(OUT / "sph_elevation_x0.csv", "elevation_m")
    gauge = next((REF / "measure").glob("WaveGauge*Elevation*.csv"))
    dual = trace(gauge, "Elevation", True)
    dual = [(t, y - dual[0][1]) for t, y in dual]
    theory = trace(REF / "WavePaddle_mkb0010.csv", "Elevation_o2", True)
    errors, difference = gauge_metrics(CASE, sph, dual, theory)
    metrics.update(errors)
    series(view, "SPHExampleGPU", sph, BLUE)
    series(view, "DualSPHysics 6.0", dual, ORANGE)
    series(view, "Stokes II", theory, [0.36, 0.4, 0.49], True)
    experiment = ROOT / "experiment.csv"
    if experiment.exists():
        series(view, "Experiment", trace(experiment, "elevation_m"), [0.09, 0.58, 0.41])
    format_chart(view, f"Surface elevation at x = 0 m     /     Solver RMSE   {errors['gauge_pair_rmse_m']:.3f} m", "Elevation (m)")
    return sph, dual, difference


def diagnostic_layout(metrics, files, sph, dual, difference):
    layout = CreateLayout(name="Wave diagnostics")
    layout.SplitVertical(0, 0.5)
    layout.SplitHorizontal(1, 0.5)
    layout.SplitHorizontal(2, 0.5)
    views = [CreateView("XYChartView") for _ in range(4)]
    for slot, view in zip((3, 4, 5, 6), views):
        layout.AssignView(slot, view)
    layout.SetSize(1800, 1120)
    pa, ea, pb, eb, floor_a, floor_b = diagnostics(CASE, HDF, files)
    metrics["pressure_pair_rmse_kpa"] = rmse(pa, pb)
    metrics["energy_pair_rmse_mj_per_m"] = rmse(ea, eb)
    start = round(metrics["theory_window_start_s"] / CASE.dt)
    metrics["sph_floor_rms_m_s"] = rmse(floor_a[start:], 0)
    metrics["dual_floor_rms_m_s"] = rmse(floor_b[start:], 0)
    series(views[0], "SPH minus Dual", difference, [0.34, 0.25, 0.64], field="Difference")
    format_chart(views[0], "Elevation difference    /    SPHExampleGPU minus DualSPHysics", "Difference (m)")
    views[0].ShowLegend = 0
    for view, title, unit, a, b, field in (
        (views[1], "Pressure at x = 0 m, z = -6 m", "kPa", pa, pb, "Pressure"),
        (views[2], "Fluid kinetic energy per unit width", "MJ/m", ea, eb, "Energy"),
    ):
        series(view, "SPHExampleGPU", zip((p[0] for p in sph), a), BLUE, field=field)
        series(view, "DualSPHysics 6.0", zip((p[0] for p in dual), b), ORANGE, field=field)
        format_chart(view, f"{title}    /    RMSE   {rmse(a, b):.3f} {unit}", f"{field} ({unit})")
    series(views[3], "SPHExampleGPU", zip((p[0] for p in sph), floor_a), BLUE, field="FloorSpeed")
    series(views[3], "DualSPHysics 6.0", zip((p[0] for p in dual), floor_b), ORANGE, field="FloorSpeed")
    format_chart(views[3], "Floor-layer speed   /   bottom 3 m", "RMS speed (m/s)")
    views[3].LegendLocation = "TopRight"
    return layout


def pressure_layout(metrics, current, dual):
    candidates = [
        ("symmetric", "Symmetric", [0.42, 0.35, 0.63], RUN / "output_symmetric"),
        ("corrected", "Corrected", BLUE, RUN / "output"),
        ("conservative", "Conservative", GREEN, RUN / "output_conservative"),
    ]
    present = []
    for key, name, color, folder in candidates:
        path = folder / HDF.name
        csv_path = folder / "sph_elevation_x0.csv"
        if path.exists() and csv_path.exists():
            rows = current if folder == OUT else trace(csv_path, "elevation_m")
            present.append((key, name, color, path, rows))
    if len(present) < 2:
        return None
    layout = CreateLayout(name="Pressure comparison")
    layout.SplitVertical(0, 1 / 3)
    layout.SplitVertical(2, 0.5)
    gauge, speed, pressure = [CreateView("XYChartView") for _ in range(3)]
    for slot, view in zip((1, 5, 6), (gauge, speed, pressure)):
        layout.AssignView(slot, view)
    layout.SetSize(1800, 1120)
    format_chart(gauge, "Surface elevation at x = 0 m    /    final two periods", "Elevation (m)")
    gauge.BottomAxisRangeMinimum = CASE.end - 2 * CASE.period
    format_chart(speed, "Local velocity fluctuations    /    flume interior", "RMS (m/s)")
    format_chart(pressure, "Local pressure fluctuations    /    flume interior", "RMS (kPa)")
    gauge.LegendLocation = "BottomLeft"
    speed.LegendLocation = "TopRight"
    pressure.LegendLocation = "TopRight"
    series(gauge, "DualSPHysics 6.0", dual, ORANGE, field="Reference")
    for key, name, color, path, rows in present:
        times, v, p = residual_history(CASE, path)
        series(gauge, name, rows, color)
        series(speed, name, zip(times, v), color, field="VelocityResidual")
        series(pressure, name, zip(times, p), color, field="PressureResidual")
        window = times >= metrics["theory_window_start_s"] - 0.001
        metrics[key + "_velocity_residual_m_s"] = rmse(v[window], 0)
        metrics[key + "_pressure_residual_kpa"] = rmse(p[window], 0)
    return layout


def particle_files(kind):
    files = [REF / "particles" / f"Part{kind}_{i:04d}.vtk" for i in range(CASE.frames)]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
    return files


def dual_particles(kind, files):
    raw = LegacyVTKReader(registrationName=f"Dual {kind}", FileNames=list(map(str, files)))
    timed = TemporalShiftScale(Input=raw)
    timed.Scale = CASE.dt
    xy = Transform(registrationName=f"Dual {kind} XY", Input=timed)
    xy.Transform.Rotate = [-90, 0, 0]
    return xy


def panel(view, fluid, walls, velocity, title, detail, footer, accent):
    view.UseColorPaletteForBackground = 0
    view.Background = [0.95, 0.97, 0.99]
    view.InteractionMode = "2D"
    view.CameraPosition = [-22, -15, 450]
    view.CameraFocalPoint = [-22, -15, 0]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = 34
    view.OrientationAxesVisibility = 0
    for source in (walls, fluid):
        display = Show(source, view)
        display.ColorArrayName = ["POINTS", ""]
        display.Representation = "Points"
        display.PointSize = 4 if CASE == QUICK else 2
        display.DiffuseColor = INK
        display.AmbientColor = INK
    ColorBy(display, ("POINTS", velocity, "Magnitude"))
    lut = GetColorTransferFunction(velocity)
    lut.RGBPoints = [0, 0.05, 0.19, 0.39, 0.5, 0.02, 0.53, 0.75,
                     1, 0.09, 0.81, 0.75, 1.5, 1, 0.79, 0.32]
    lut.ColorSpace = "RGB"
    lut.AutomaticRescaleRangeMode = "Never"
    if velocity == "Velocity":
        bar = GetScalarBar(lut, view)
        bar.WindowLocation = "Any Location"
        bar.Orientation = "Horizontal"
        bar.Position = [0.37, 0.83]
        bar.ScalarBarLength = 0.26
        bar.ScalarBarThickness = 7
        bar.Title = "Speed (m/s)"
        bar.ComponentTitle = ""
        bar.TitleColor = bar.LabelColor = INK
        bar.TitleFontSize = bar.LabelFontSize = 10
        bar.UseCustomLabels = 1
        bar.CustomLabels = [0, 0.5, 1, 1.5]
        bar.AddRangeLabels = 0
        display.SetScalarBarVisibility(view, True)
    line = Line(registrationName="Gauge", Point1=[0, -6, 1], Point2=[0, 6, 1])
    marker = Show(line, view)
    marker.DiffuseColor = ORANGE
    marker.LineWidth = 2
    for label, location, color in [(title, "Upper Left Corner", accent), (detail, "Upper Right Corner", INK)]:
        text = Text(Text=label)
        caption = Show(text, view)
        caption.WindowLocation = location
        caption.Color = color
        caption.FontSize = 13
        caption.Bold = 1
    note = Show(Text(Text=footer), view)
    note.WindowLocation = "Lower Left Corner"
    note.Color = INK
    note.FontSize = 11
    clock = AnnotateTime(Format="t = {time:.2f} s")
    stamp = Show(clock, view)
    stamp.WindowLocation = "Lower Right Corner"
    stamp.Color = INK
    stamp.FontSize = 10

def main_theory_only():
    import numpy as np
    metrics = sph_only_metrics(CASE, OUT)
    if TARGET_STOKES:
        metrics["piston_target"] = "Stokes II at x=0 m (delayed piston)"
        metrics["piston_mode"] = TARGET_FOLDER
    layout = CreateLayout(name="Symmetric pressure" if SYMMETRIC else ("Conservative pressure (theory)" if CONSERVATIVE else "Regular waves (theory)"))
    layout.SplitVertical(0, 0.42)
    top, plot = CreateView("RenderView"), CreateView("XYChartView")
    for slot, view in [(1, top), (2, plot)]:
        layout.AssignView(slot, view)
    layout.SetSize(1800, 1120)
    reader = VTKHDFReader(registrationName="Wave tank", FileName=[str(HDF)])
    particles = ExtractBlock(Input=reader, Selectors=["/Root/Particles"])
    cloud = ConvertToPointCloud(Input=particles)
    fluid = Threshold(Input=cloud, Scalars=["POINTS", "Type"], LowerThreshold=1, UpperThreshold=1)
    walls = Threshold(Input=cloud, Scalars=["POINTS", "Type"], LowerThreshold=2, UpperThreshold=3)

    sph = trace(OUT / "sph_elevation_x0.csv", "elevation_m")
    stokes2 = stokes2_elevation(CASE)
    fenton5_closed = fenton5_elevation(CASE, closed_tank=True)
    fenton5_open = fenton5_elevation(CASE, closed_tank=False)

    m_s2 = phase_metrics(CASE, sph, stokes2)
    m_f5c = phase_metrics(CASE, sph, fenton5_closed)
    m_f5o = phase_metrics(CASE, sph, fenton5_open)
    metrics.update({
        "theory_window_start_s": m_s2["theory_window_start_s"],
        "sph_stokes_rmse_m": m_s2["raw_rmse_m"],
        "sph_stokes_aligned_rmse_m": m_s2["aligned_rmse_m"],
        "sph_stokes_shift_s": m_s2["best_shift_s"],
        "sph_fenton5_closed_rmse_m": m_f5c["raw_rmse_m"],
        "sph_fenton5_closed_aligned_rmse_m": m_f5c["aligned_rmse_m"],
        "sph_fenton5_closed_shift_s": m_f5c["best_shift_s"],
        "sph_fenton5_open_rmse_m": m_f5o["raw_rmse_m"],
        "sph_fenton5_open_shift_s": m_f5o["best_shift_s"],
        "sph_crest_m": m_s2["crest_m"],
        "sph_trough_m": m_s2["trough_m"],
        "sph_wave_height_m": m_s2["wave_height_m"],
        "sph_mean_elevation_m": m_s2["mean_elevation_m"],
    })

    sph_label = "SPHExampleGPU (delayed piston)" if TARGET_STOKES else "SPHExampleGPU"
    if TRIM_PISTON:
        sph_label = "SPHExampleGPU (both harmonics)" if TRIM_BOTH else "SPHExampleGPU (second harmonic)"
    fenton_label = "Fenton 5th (undelayed)" if TARGET_STOKES else "Fenton 5th (Q=0)"
    series(plot, sph_label, sph, BLUE)
    series(plot, fenton_label, fenton5_closed, GREEN)
    series(plot, "Stokes II (linear k)", stokes2, [0.36, 0.4, 0.49], True)
    experiment = ROOT / "experiment.csv"
    if experiment.exists():
        series(plot, "Experiment", trace(experiment, "elevation_m"), ORANGE)
    format_chart(
        plot,
        f"Surface elevation at x = 0 m   /   Stokes II RMSE {m_s2['raw_rmse_m']:.3f} m (shift {m_s2['best_shift_s']:+.3f} s)"
        f"   /   Fenton 5th (Q=0) RMSE {m_f5c['raw_rmse_m']:.3f} m (shift {m_f5c['best_shift_s']:+.3f} s)",
        "Elevation (m)",
    )

    extra = CreateLayout(name="Wave diagnostics")
    extra.SplitVertical(0, 0.5)
    extra.SplitHorizontal(1, 0.5)
    extra.SplitHorizontal(2, 0.5)
    views = [CreateView("XYChartView") for _ in range(4)]
    for slot, view in zip((3, 4, 5, 6), views):
        extra.AssignView(slot, view)
    extra.SetSize(1800, 1120)

    (pa, ea, floor_a), max_speed = sph_only_diagnostics(CASE, HDF)
    res_t, res_v, res_p = residual_history(CASE, HDF)
    start = round(metrics["theory_window_start_s"] / CASE.dt)
    res_win = res_t >= metrics["theory_window_start_s"] - 0.001
    metrics["sph_floor_rms_m_s"] = rmse(floor_a[start:], 0)
    metrics["sph_max_speed_m_s"] = max_speed
    metrics["sph_velocity_residual_m_s"] = rmse(res_v[res_win], 0)
    metrics["sph_pressure_residual_kpa"] = rmse(res_p[res_win], 0)

    # Panel 1: Zoomed last 2 periods elevation vs Stokes II and Fenton 5th-order (Q=0)
    series(views[0], sph_label, sph, BLUE, field="ZoomElevation")
    series(views[0], fenton_label, fenton5_closed, GREEN, field="ZoomElevation")
    series(views[0], "Stokes II", stokes2, [0.36, 0.4, 0.49], True, field="ZoomElevation")
    format_chart(views[0], f"Final two periods at x = 0 m   /   H = {m_s2['wave_height_m']:.3f} m", "Elevation (m)")
    views[0].BottomAxisRangeMinimum = CASE.end - 2 * CASE.period
    views[0].LegendLocation = "BottomLeft"

    # Panel 2: Probe pressure & KE
    t_sph = [p[0] for p in sph]
    series(views[1], "SPHExampleGPU", zip(t_sph, pa), BLUE, field="Pressure")
    format_chart(views[1], "Pressure at x = 0 m, z = -6 m", "Pressure (kPa)")
    views[1].ShowLegend = 0

    series(views[2], "SPHExampleGPU", zip(t_sph, ea), BLUE, field="Energy")
    format_chart(views[2], "Fluid kinetic energy per unit width", "Energy (MJ/m)")
    views[2].ShowLegend = 0

    series(views[3], "Floor RMS (bottom 3 m)", zip(t_sph, floor_a), BLUE, field="FloorSpeed")
    series(views[3], "Interior vel residual", zip(res_t, res_v), GREEN, field="FloorSpeed")
    format_chart(
        views[3],
        f"Floor RMS {metrics['sph_floor_rms_m_s']:.4f} m/s   /   Interior vel {metrics['sph_velocity_residual_m_s']:.5f} m/s   /   max |v| {max_speed:.2f} m/s",
        "Speed (m/s)",
    )
    views[3].LegendLocation = "TopRight"

    label = "SPHExampleGPU (symmetric)" if SYMMETRIC else ("SPHExampleGPU (conservative)" if CONSERVATIVE else "SPHExampleGPU")
    panel(
        top, fluid, walls, "Velocity",
        f"{label}    /    {metrics['sph_runtime_s']:,.2f} s    /    {metrics['sph_final_live_bytes']/2**20:.2f} MiB live",
        f"Stokes II RMSE {m_s2['raw_rmse_m']:.3f} m   /   Fenton 5th (Q=0) {m_f5c['raw_rmse_m']:.3f} m   (last {CASE.window} periods)",
        f"{CASE.particles:,} particles    /    dp = {CASE.dp:.6f} m    /    {CASE.end:g} s simulated    /    max |v| = {max_speed:.2f} m/s",
        GREEN if CONSERVATIVE else BLUE,
    )
    scene = GetAnimationScene()
    keeper = GetTimeKeeper()
    keeper.SuppressedTimeSources = [s for s in keeper.TimeSources if s != reader]
    scene.UpdateAnimationUsingDataTimeSteps()
    if len(keeper.TimestepValues) != CASE.frames:
        raise ValueError("Expected the Julia output timeline")
    scene.AnimationTime = reader.TimestepValues[CASE.frames - 81]
    SetActiveView(top)
    SetActiveSource(fluid)
    RenderAllViews()
    write_summary(OUT, metrics)
    SaveState(str(OUT / "WaveGenerationComparison.pvsm"))
    SaveScreenshot(str(OUT / "WaveGenerationComparison.png"), layout, ImageResolution=[1800, 1120])
    SaveScreenshot(str(OUT / "WaveDiagnostics.png"), extra, ImageResolution=[1800, 1120])


def main():
    if THEORY_ONLY:
        main_theory_only()
        return
    metrics = solver_metrics(CASE, OUT, REF)
    files = particle_files("Fluid")
    layout = CreateLayout(name="Symmetric pressure" if SYMMETRIC else ("Conservative pressure" if CONSERVATIVE else "Regular waves"))
    layout.SplitVertical(0, 0.30)
    layout.SplitVertical(2, 3 / 7)
    top, bottom, plot = CreateView("RenderView"), CreateView("RenderView"), CreateView("XYChartView")
    for slot, view in [(1, top), (5, bottom), (6, plot)]:
        layout.AssignView(slot, view)
    layout.SetSize(1800, 1120)
    reader = VTKHDFReader(registrationName="Wave tank", FileName=[str(HDF)])
    particles = ExtractBlock(Input=reader, Selectors=["/Root/Particles"])
    cloud = ConvertToPointCloud(Input=particles)
    fluid = Threshold(Input=cloud, Scalars=["POINTS", "Type"], LowerThreshold=1, UpperThreshold=1)
    walls = Threshold(Input=cloud, Scalars=["POINTS", "Type"], LowerThreshold=2, UpperThreshold=3)
    dual_fluid = dual_particles("Fluid", files)
    dual_walls = dual_particles("Bound", particle_files("Bound"))
    sph, dual, difference = chart(plot, metrics)
    extra = diagnostic_layout(metrics, files, sph, dual, difference)
    comparison = pressure_layout(metrics, sph, dual)
    delta = metrics["dual_minus_sph_s"]
    faster = "SPHExampleGPU" if delta > 0 else "DualSPHysics"
    window = f"Stokes II RMSE   /   last {CASE.window} periods"
    label = "SPHExampleGPU (symmetric)" if SYMMETRIC else ("SPHExampleGPU (conservative)" if CONSERVATIVE else "SPHExampleGPU")
    panel(top, fluid, walls, "Velocity",
          f"{label}    /    {metrics['sph_runtime_s']:,.2f} s    /    {metrics['sph_final_live_bytes']/2**20:.2f} MiB live",
          f"{window}    {metrics['sph_stokes_rmse_m']:.3f} m",
          f"{CASE.particles:,} particles    /    dp = {CASE.dp:.6f} m    /    {CASE.end:g} s simulated", GREEN if CONSERVATIVE else BLUE)
    panel(bottom, dual_fluid, dual_walls, "Vel",
          f"DualSPHysics 6.0    /    {metrics['dual_runtime_s']:,.2f} s    /    {metrics['dual_reported_gpu_bytes']/2**20:.2f} MiB allocated",
          f"{window}    {metrics['dual_stokes_rmse_m']:.3f} m",
          f"{faster} used {abs(delta):,.2f} s less    /    Dual-to-Julia time ratio   {metrics['dual_over_sph_runtime']:.2f}", ORANGE)
    AddCameraLink(top, bottom, "Wave tank cameras")
    scene = GetAnimationScene()
    keeper = GetTimeKeeper()
    keeper.SuppressedTimeSources = [s for s in keeper.TimeSources if s != reader]
    scene.UpdateAnimationUsingDataTimeSteps()
    if len(keeper.TimestepValues) != CASE.frames:
        raise ValueError("Expected the Julia output timeline")
    # Open two periods before the end, with a developed wave at the gauge.
    scene.AnimationTime = reader.TimestepValues[CASE.frames - 81]
    SetActiveView(top)
    SetActiveSource(fluid)
    RenderAllViews()
    write_summary(OUT, metrics)
    SaveState(str(OUT / "WaveGenerationComparison.pvsm"))
    SaveScreenshot(str(OUT / "WaveGenerationComparison.png"), layout, ImageResolution=[1800, 1120])
    SaveScreenshot(str(OUT / "WaveDiagnostics.png"), extra, ImageResolution=[1800, 1120])
    if comparison is not None:
        SaveScreenshot(str(OUT / "PressureComparison.png"), comparison, ImageResolution=[1800, 1120])


if __name__ == "__main__":
    main()
