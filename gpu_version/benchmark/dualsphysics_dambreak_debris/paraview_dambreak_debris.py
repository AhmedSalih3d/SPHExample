import os
import glob
from paraview.simple import *

paraview.simple._DisableFirstRenderCameraReset()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SPH_VTKHDF = os.path.join(SCRIPT_DIR, "DambreakDebris_Results", "DambreakDebris.vtkhdf")
DSPH_DIR = os.environ.get(
    "DSPH_DAMBREAK_DEBRIS_DIR",
    r"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\08_DambreakDebris\DambreakDebris_dp015_out",
)
DSPH_FLUID_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFluid_*.vtk")
DSPH_FLOAT_PATTERN = os.path.join(DSPH_DIR, "particles", "PartFloat_*.vtk")
PVSM_OUT = os.path.join(SCRIPT_DIR, "DambreakDebrisComparison.pvsm")
PNG_OUT = os.path.join(SCRIPT_DIR, "DambreakDebrisComparison.png")

fluid_files = sorted(glob.glob(DSPH_FLUID_PATTERN))
float_files = sorted(glob.glob(DSPH_FLOAT_PATTERN))
if not fluid_files:
    raise FileNotFoundError(f"No DualSPHysics PartFluid VTKs found at {DSPH_FLUID_PATTERN}")
if not os.path.exists(SPH_VTKHDF):
    raise FileNotFoundError(f"SPHExampleGPU VTKHDF not found at {SPH_VTKHDF}")

view_sph = GetActiveViewOrCreate("RenderView")
view_sph.ViewSize = [1600, 480]
view_sph.Background = [0.95, 0.96, 0.98]

view_dsph = CreateView("RenderView")
view_dsph.ViewSize = [1600, 480]
view_dsph.Background = [0.95, 0.96, 0.98]

layout = GetLayout(view_sph)
layout.SplitVertical(0, 0.5)
AssignViewToLayout(view=view_sph, layout=layout, hint=1)
AssignViewToLayout(view=view_dsph, layout=layout, hint=2)

# --- Top panel: SPHExampleGPU ---
sph_reader = VTKHDFReader(registrationName="SPHExampleGPU", FileName=[SPH_VTKHDF])
sph_pts = ConvertToPointCloud(registrationName="SPH_Points", Input=sph_reader)
sph_fluid = Threshold(registrationName="SPH_Fluid", Input=sph_pts)
sph_fluid.Scalars = ["POINTS", "GroupMarker"]
sph_fluid.LowerThreshold = 6.0
sph_fluid.UpperThreshold = 6.0

sph_float = Threshold(registrationName="SPH_Float", Input=sph_pts)
sph_float.Scalars = ["POINTS", "GroupMarker"]
sph_float.LowerThreshold = 3.0
sph_float.UpperThreshold = 5.0

sph_fluid_disp = Show(sph_fluid, view_sph)
sph_fluid_disp.Representation = "Point Gaussian"
sph_fluid_disp.GaussianRadius = 0.008
sph_fluid_disp.ShaderPreset = "Sphere"
ColorBy(sph_fluid_disp, ("POINTS", "Velocity", "Magnitude"))
vel_lut = GetColorTransferFunction("Velocity")
vel_lut.ApplyPreset("Cool to Warm", True)
vel_lut.RescaleTransferFunction(0.0, 1.5)
sph_fluid_disp.SetScalarBarVisibility(view_sph, True)

sph_float_disp = Show(sph_float, view_sph)
sph_float_disp.Representation = "Point Gaussian"
sph_float_disp.GaussianRadius = 0.011
sph_float_disp.ShaderPreset = "Sphere"
sph_float_disp.DiffuseColor = [0.85, 0.25, 0.15]

txt_sph = Text(registrationName="Label_SPH")
txt_sph.Text = "SPHExampleGPU (3D Dam-Break Debris, dp=0.015m)"
txt_sph_disp = Show(txt_sph, view_sph)
txt_sph_disp.WindowLocation = "Upper Left Corner"
txt_sph_disp.Color = [0.1, 0.1, 0.1]
txt_sph_disp.FontSize = 14

# --- Bottom panel: DualSPHysics v6.0 ---
dsph_fluid = LegacyVTKReader(registrationName="DSPH_Fluid", FileNames=fluid_files)
dsph_fluid_disp = Show(dsph_fluid, view_dsph)
dsph_fluid_disp.Representation = "Point Gaussian"
dsph_fluid_disp.GaussianRadius = 0.008
dsph_fluid_disp.ShaderPreset = "Sphere"
ColorBy(dsph_fluid_disp, ("POINTS", "Vel", "Magnitude"))
dsph_lut = GetColorTransferFunction("Vel")
dsph_lut.ApplyPreset("Cool to Warm", True)
dsph_lut.RescaleTransferFunction(0.0, 1.5)
dsph_fluid_disp.SetScalarBarVisibility(view_dsph, True)

if float_files:
    dsph_float = LegacyVTKReader(registrationName="DSPH_Float", FileNames=float_files)
    dsph_float_disp = Show(dsph_float, view_dsph)
    dsph_float_disp.Representation = "Point Gaussian"
    dsph_float_disp.GaussianRadius = 0.011
    dsph_float_disp.ShaderPreset = "Sphere"
    dsph_float_disp.DiffuseColor = [0.85, 0.25, 0.15]

txt_dsph = Text(registrationName="Label_DSPH")
txt_dsph.Text = "DualSPHysics v6.0 (3D Dam-Break Debris, dp=0.015m)"
txt_dsph_disp = Show(txt_dsph, view_dsph)
txt_dsph_disp.WindowLocation = "Upper Left Corner"
txt_dsph_disp.Color = [0.1, 0.1, 0.1]
txt_dsph_disp.FontSize = 14

for v in (view_sph, view_dsph):
    v.CameraPosition = [1.4, -2.2, 0.9]
    v.CameraFocalPoint = [1.4, 0.25, 0.08]
    v.CameraViewUp = [0.0, 0.0, 1.0]
    v.CameraParallelProjection = 0
    v.CameraViewAngle = 30.0

AddCameraLink(view_sph, view_dsph, "CameraLink_DambreakDebris")

tk = GetTimeKeeper()
ts = list(tk.TimestepValues)
if ts:
    target_t = 1.0
    best_t = min(ts, key=lambda t: abs(t - target_t))
    tk.Time = best_t
    UpdatePipeline(time=best_t)

SaveState(PVSM_OUT)
SaveScreenshot(PNG_OUT, layout, ImageResolution=[1600, 960])
print(f"Saved {PVSM_OUT} and {PNG_OUT}")
