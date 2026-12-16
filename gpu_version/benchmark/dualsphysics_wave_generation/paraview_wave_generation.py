import csv
import math
import re
from pathlib import Path

from paraview.simple import *

CASE = Path(__file__).resolve().parent
OUT = CASE / "output"
REF = CASE / "reference"
BLUE = [0.02, 0.43, 0.78]
ORANGE = [0.89, 0.32, 0.08]
INK = [0.12, 0.19, 0.29]
DT = 0.19
END = 60.8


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
    samples = [(t, y) for t, y in rows if 0 <= t <= END + 0.001]
    if len(samples) < 2:
        raise ValueError(f"No usable trace in the simulation interval in {path}")
    return samples


def series(view, name, rows, color, dashed=False):
    path = OUT / (name + ".csv")
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "eta"])
        writer.writerows(rows)
    source = CSVReader(registrationName=name, FileName=[str(path)])
    display = Show(source, view)
    display.UseIndexForXAxis = 0
    display.XArrayName = "time"
    display.SeriesVisibility = ["eta"]
    display.SeriesLabel = ["eta", name]
    display.SeriesColor = ["eta"] + [str(c) for c in color]
    display.SeriesLineThickness = ["eta", "2" if dashed else "3"]
    if dashed:
        display.SeriesLineStyle = ["eta", "2"]


def chart(view):
    sph = trace(OUT / "sph_elevation_x0.csv", "elevation_m")
    gauge = next((REF / "measure").glob("WaveGauge*Elevation*.csv"))
    dual = trace(gauge, "Elevation", True)
    theory = trace(REF / "WavePaddle_mkb0010.csv", "Elevation_o2", True)
    for rows in (sph, dual):
        if len(rows) != 321 or any(abs(t - i * DT) > 0.001 for i, (t, _) in enumerate(rows)):
            raise ValueError("Expected 321 gauge frames at 0.19 s intervals")
    series(view, "SPHExampleGPU", sph, BLUE)
    series(view, "DualSPHysics 6.0", [(t, y - dual[0][1]) for t, y in dual], ORANGE)
    series(view, "Stokes II", theory, [0.36, 0.4, 0.49], True)
    experiment = CASE / "experiment.csv"
    if experiment.exists():
        series(view, "Experiment", trace(experiment, "elevation_m"), [0.09, 0.58, 0.41])
    view.ChartTitle = "Surface elevation   /   x = 0 m"
    view.ChartTitleColor = INK
    view.ChartTitleFontSize = 14
    view.BottomAxisTitle = "Time (s)"
    view.LeftAxisTitle = "Elevation (m)"
    view.BottomAxisUseCustomRange = 1
    view.BottomAxisRangeMinimum = 0
    view.BottomAxisRangeMaximum = END
    for axis in ("Bottom", "Left"):
        for prop, value in (("TitleFontSize", 11), ("LabelFontSize", 10), ("GridColor", [0.88, 0.91, 0.94]),
                            ("TitleColor", INK), ("LabelColor", INK)):
            setattr(view, axis + "Axis" + prop, value)
    view.LegendLocation = "TopLeft"
    view.LegendFontSize = 12
    view.HideTimeMarker = 0


def dual_particles(kind):
    files = sorted((REF / "particles").glob(f"Part{kind}_*.vtk"))
    if len(files) != 321:
        raise ValueError(f"Expected 321 {kind} files, found {len(files)}")
    raw = LegacyVTKReader(registrationName=f"Dual {kind}", FileNames=list(map(str, files)))
    timed = TemporalShiftScale(Input=raw)
    timed.Scale = DT
    xy = Transform(registrationName=f"Dual {kind} XY", Input=timed)
    xy.Transform.Rotate = [-90, 0, 0]
    return xy


def panel(view, fluid, walls, velocity, title, detail, accent):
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
        display.PointSize = 3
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
    clock = AnnotateTime(Format="t = {time:.2f} s")
    stamp = Show(clock, view)
    stamp.WindowLocation = "Lower Right Corner"
    stamp.Color = INK
    stamp.FontSize = 10

def main():
    layout = CreateLayout(name="Regular waves")
    layout.SplitVertical(0, 0.30)
    layout.SplitVertical(2, 3 / 7)
    top, bottom, plot = CreateView("RenderView"), CreateView("RenderView"), CreateView("XYChartView")
    for slot, view in [(1, top), (5, bottom), (6, plot)]:
        layout.AssignView(slot, view)
    layout.SetSize(1600, 1000)
    reader = VTKHDFReader(registrationName="Wave tank", FileName=[str(OUT / "WaveGeneration2D.vtkhdf")])
    particles = ExtractBlock(Input=reader, Selectors=["/Root/Particles"])
    cloud = ConvertToPointCloud(Input=particles)
    fluid = Threshold(Input=cloud, Scalars=["POINTS", "Type"], LowerThreshold=1, UpperThreshold=1)
    walls = Threshold(Input=cloud, Scalars=["POINTS", "Type"], LowerThreshold=2, UpperThreshold=3)
    dual_fluid = dual_particles("Fluid")
    dual_walls = dual_particles("Bound")
    chart(plot)
    sph_log = (OUT / "SimulationOutput.log").read_text(encoding="utf-8")
    dual_log = (REF / "Run.out").read_text(errors="replace")
    sph = float(re.findall(r"Simulation took ([\d.]+)", sph_log)[-1])
    dual = float(re.search(r"Simulation Runtime\.+:\s*([\d.]+)", dual_log)[1])
    for token in ("Total number of particles: 40495", "Part_0320"):
        if token not in sph_log:
            raise ValueError(f"Unexpected Julia run, missing {token}")
    for token in ("CaseNp=40,495", "Dp=0.597015", "TimeMax=60.8", "TimePart=0.19", "Finished execution (code=0)"):
        if token not in dual_log:
            raise ValueError(f"Unexpected reference run, missing {token}")
    faster = "SPHExampleGPU" if sph < dual else "DualSPHysics"
    difference = f"{faster}   /   {abs(dual-sph):.2f} s less"
    panel(top, fluid, walls, "Velocity", f"SPHExampleGPU    /    {sph:.2f} s", "40,495 particles    /    60.8 s simulated", BLUE)
    panel(bottom, dual_fluid, dual_walls, "Vel", f"DualSPHysics 6.0    /    {dual:.2f} s", difference, ORANGE)
    scene = GetAnimationScene()
    keeper = GetTimeKeeper()
    keeper.SuppressedTimeSources = [s for s in keeper.TimeSources if s != reader]
    scene.UpdateAnimationUsingDataTimeSteps()
    if len(keeper.TimestepValues) != 321:
        raise ValueError("Expected the Julia output timeline")
    scene.AnimationTime = reader.TimestepValues[240]
    RenderAllViews()
    SaveState(str(OUT / "WaveGenerationComparison.pvsm"))
    SaveScreenshot(str(OUT / "WaveGenerationComparison.png"), layout, ImageResolution=[1600, 1000])


if __name__ == "__main__":
    main()
