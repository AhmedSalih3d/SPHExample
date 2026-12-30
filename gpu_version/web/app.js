// SPHExampleGPU Live WebGPU Application
// Zero-parse binary frame upload, on-demand WebGPU rendering, 3D sphere impostors,
// 2D anti-aliased discs, wireframe overlays, physical SPH kernel probe,
// interactive measurement graphs, .vtkhdf VCR playback, live sparklines & metadata inspector.

import { KernelProbeController, screenToWorldRay, pickWorldPoint3D } from "./kernel_probe.js";
import { LineProbeController, snapWorldPointToAngle } from "./line_probe.js";
import { MeasurementsPanel } from "./measurements_panel.js";
import { ForceDiagramPanel } from "./force_diagram.js";
import { VtkhdfPlayer } from "./vtkhdf_player.js";
import { initTunerModal } from "./tuner_modal.js";
import { renderPreference, saveRenderPreference } from "./render_gpu.js";
import { CompareController } from "./compare_controller.js";
import { createCapture, saveSnap, exportReplay } from "./simulation_export.js";
import { extractWallSdfMesh, interpolateWallSdfFields, WALL_SDF_VERTEX_STRIDE_F32 } from "./wall_sdf.js";

const SPHV_MAGIC = 0x53504856;
if (location.hash === "#builder-draft") {
  document.getElementById("builderReturn").href = "/builder.html?restore=draft";
}
const SPHV_HEADER_BYTES = 96;
const PARTICLE_STRIDE = 32;
const GRID_CELL_STRIDE = 16;
const UNIFORM_BYTES = 336;
const FIELD_CLONED_WALL_P = 32;
const FIELD_ACCELERATION = 64;
const FIELD_DIRECT_PRESSURE = 128;
const FIELD_FREE_SURFACE = 256;
const MAX_RING_BYTES = 160 * 1024 * 1024; // Cap browser frame ring buffer to 160 MiB
const MAX_RING_FRAMES = 90;

const FIELD_META = [
  { name: "Speed ‖v‖", unit: "m/s", short: "Speed ‖v‖ (m/s)" },
  { name: "Pressure P", unit: "Pa", short: "Pressure P (Pa)" },
  { name: "Density ρ", unit: "kg/m³", short: "Density ρ (kg/m³)" },
  { name: "Velocity X", unit: "m/s", short: "Vel X (m/s)" },
  { name: "Velocity Y", unit: "m/s", short: "Vel Y (m/s)" },
  { name: "Velocity Z", unit: "m/s", short: "Vel Z (m/s)" },
  { name: "Elevation", unit: "m", short: "Elevation (m)" },
  { name: "Particle Type", unit: "", short: "Particle Type", categorical: true },
  { name: "Group Marker", unit: "", short: "Group Marker", categorical: true },
  { name: "Acceleration ‖a‖", unit: "m/s²", short: "Accel ‖a‖ (m/s²)" },
  { name: "Free Surface (ISPH)", unit: "", short: "Free Surface (ISPH)", categorical: true },
];

// -----------------------------------------------------------------------------
// Column-major 4x4 matrix math (WebGPU NDC Z in [0, 1])
// -----------------------------------------------------------------------------
function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    // Fallback up vector when looking straight down/up
    xx = 1; xy = 0; xz = 0;
  } else {
    xx /= len; xy /= len; xz /= len;
  }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[4] = xy; out[8]  = xz; out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[1] = yx; out[5] = yy; out[9]  = yz; out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[2] = zx; out[6] = zy; out[10] = zz; out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[3] = 0;  out[7] = 0;  out[11] = 0;  out[15] = 1;
  return out;
}

function mat4PerspectiveZO(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / Math.max(aspect, 1e-4);
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1.0;
  out[14] = far * near * nf;
  return out;
}

function mat4OrthoZO(left, right, bottom, top, near, far) {
  const lr = 1.0 / (left - right);
  const bt = 1.0 / (bottom - top);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = -2.0 * lr;
  out[5] = -2.0 * bt;
  out[10] = nf;
  out[12] = (left + right) * lr;
  out[13] = (top + bottom) * bt;
  out[14] = near * nf;
  out[15] = 1.0;
  return out;
}

// -----------------------------------------------------------------------------
// Colormap sampler in JS (matches shaders.wgsl for exact colorbar legend)
// -----------------------------------------------------------------------------
function mix3(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function sampleColormapJS(id, tIn) {
  const t = Math.max(0, Math.min(1, tIn));
  if (id === 0) {
    const r = Math.max(0, Math.min(1, 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))));
    const g = Math.max(0, Math.min(1, 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))));
    const b = Math.max(0, Math.min(1, 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))));
    return [r, g, b];
  }
  const stops = {
    1: [[0.03, 0.12, 0.30], [0.04, 0.34, 0.58], [0.08, 0.64, 0.78], [0.55, 0.89, 0.96], [0.96, 0.99, 1.00]],
    2: [[0.267, 0.005, 0.329], [0.254, 0.265, 0.530], [0.164, 0.471, 0.558], [0.135, 0.659, 0.518], [0.478, 0.821, 0.318], [0.993, 0.906, 0.144]],
    3: [[0.050, 0.030, 0.528], [0.417, 0.001, 0.658], [0.693, 0.165, 0.565], [0.881, 0.392, 0.383], [0.988, 0.653, 0.211], [0.940, 0.975, 0.131]],
    4: [[0.230, 0.299, 0.754], [0.553, 0.690, 0.996], [0.865, 0.865, 0.865], [0.957, 0.604, 0.482], [0.706, 0.016, 0.150]],
    5: [[0.001, 0.000, 0.014], [0.258, 0.039, 0.406], [0.578, 0.148, 0.404], [0.865, 0.317, 0.226], [0.988, 0.645, 0.040], [0.988, 0.998, 0.645]],
  }[id] || [[0, 0, 0], [1, 1, 1]];
  if (id === 1) {
    if (t < 0.25) return mix3(stops[0], stops[1], t * 4);
    if (t < 0.55) return mix3(stops[1], stops[2], (t - 0.25) / 0.30);
    if (t < 0.85) return mix3(stops[2], stops[3], (t - 0.55) / 0.30);
    return mix3(stops[3], stops[4], (t - 0.85) / 0.15);
  }
  const n = stops.length - 1;
  const x = t * n;
  const i = Math.min(n - 1, Math.floor(x));
  return mix3(stops[i], stops[i + 1], x - i);
}

// -----------------------------------------------------------------------------
// Crisp Canvas 2D Sparkline Chart
// -----------------------------------------------------------------------------
class SparklineChart {
  constructor(canvas, color, fillColor, maxPoints = 180, clampZero = false) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.color = color;
    this.fillColor = fillColor;
    this.maxPoints = maxPoints;
    this.clampZero = clampZero;
    this.values = [];
  }
  push(val) {
    if (!Number.isFinite(val)) return;
    this.values.push(val);
    if (this.values.length > this.maxPoints) {
      this.values.shift();
    }
    this.draw();
  }
  clear() {
    this.values.length = 0;
    this.draw();
  }
  draw() {
    const c = this.canvas;
    const ctx = this.ctx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = c.clientWidth || 260;
    const h = c.clientHeight || 54;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle baseline grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.25); ctx.lineTo(w, h * 0.25);
    ctx.moveTo(0, h * 0.75); ctx.lineTo(w, h * 0.75);
    ctx.stroke();

    const vals = this.values;
    if (vals.length < 2) {
      ctx.restore();
      return;
    }

    let vmin = Infinity, vmax = -Infinity;
    for (let i = 0; i < vals.length; i++) {
      if (vals[i] < vmin) vmin = vals[i];
      if (vals[i] > vmax) vmax = vals[i];
    }
    if (vmax - vmin < 1e-12) {
      vmin = this.clampZero ? Math.max(0, vmin - 0.5) : vmin - 0.5;
      vmax += 0.5;
    } else {
      const pad = (vmax - vmin) * 0.1;
      vmin = this.clampZero ? Math.max(0, vmin - pad) : vmin - pad;
      vmax += pad;
    }

    const dx = w / (vals.length - 1);
    const mapY = (v) => h - 12 - ((v - vmin) / (vmax - vmin)) * (h - 24);

    ctx.beginPath();
    ctx.moveTo(0, mapY(vals[0]));
    for (let i = 1; i < vals.length; i++) {
      ctx.lineTo(i * dx, mapY(vals[i]));
    }
    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.lineTo((vals.length - 1) * dx, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = this.fillColor;
    ctx.fill();

    // Min/max subtle annotations
    ctx.fillStyle = "rgba(148, 163, 184, 0.7)";
    ctx.font = "9.5px Consolas, monospace";
    ctx.fillText(formatCompact(vmax), 3, 10);
    ctx.fillText(formatCompact(vmin), 3, h - 3);
    ctx.restore();
  }
}

function formatCompact(v) {
  if (!Number.isFinite(v)) return "--";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e5 || (a > 0 && a < 1e-3)) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  if (a >= 10) return v.toFixed(2);
  return v.toFixed(3);
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "--";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

function formatDuration(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "--";
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  if (m < 60) return `${m}m ${String(s).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

// -----------------------------------------------------------------------------
// Camera (supports both Z-up 3D orbit/pan/zoom and Y-up 2D ortho pan/zoom)
// -----------------------------------------------------------------------------
class Camera {
  constructor() {
    this.is3D = true;
    this.target = [0.5, 0.5, 0.5];
    this.distance = 2.0;
    this.yaw = -0.82;   // azimuth around Z axis
    this.pitch = 0.42;  // elevation above XY plane
    this.orthoHalfHeight = 1.0;
    this.fov = (42 * Math.PI) / 180;
    this.domainMin = [0, 0, 0];
    this.domainMax = [1, 1, 1];
    this.dx = 0.02;
    this.domainScale = 1.0;
  }

  fitBounds(bmin, bmax, is3D, aspect = 1.4, dx = this.dx) {
    this.is3D = is3D;
    if (Number.isFinite(dx) && dx > 0) this.dx = dx;
    this.domainMin = [bmin[0], bmin[1], is3D ? bmin[2] : 0];
    this.domainMax = [bmax[0], bmax[1], is3D ? bmax[2] : 0];
    const cx = 0.5 * (this.domainMin[0] + this.domainMax[0]);
    const cy = 0.5 * (this.domainMin[1] + this.domainMax[1]);
    const cz = is3D ? 0.5 * (this.domainMin[2] + this.domainMax[2]) : 0;
    const minSpan = Math.max((this.dx || 0) * 4, 1e-6);
    const sx = Math.max(this.domainMax[0] - this.domainMin[0], minSpan);
    const sy = Math.max(this.domainMax[1] - this.domainMin[1], minSpan);
    const sz = is3D ? Math.max(this.domainMax[2] - this.domainMin[2], minSpan) : 0;
    this.domainScale = Math.max(sx, sy, sz, minSpan);
    this.target = [cx, cy, cz];
    if (is3D) {
      const radius = 0.5 * Math.hypot(sx, sy, sz);
      this.distance = Math.max((radius / Math.sin(this.fov * 0.5)) * 1.15, minSpan * 2.0, 1e-4);
      this.yaw = -0.78;
      this.pitch = 0.38;
    } else {
      this.orthoHalfHeight = Math.max(sy * 0.62, (sx * 0.58) / Math.max(aspect, 0.4), minSpan * 0.5, 1e-5);
      this.distance = Math.max(sx, sy, minSpan) * 2.5;
    }
  }

  setPreset(preset, aspect, dx = this.dx) {
    if (Number.isFinite(dx) && dx > 0) this.dx = dx;
    const cx = 0.5 * (this.domainMin[0] + this.domainMax[0]);
    const cy = 0.5 * (this.domainMin[1] + this.domainMax[1]);
    const cz = this.is3D ? 0.5 * (this.domainMin[2] + this.domainMax[2]) : 0;
    this.target = [cx, cy, cz];
    const minSpan = Math.max((this.dx || 0) * 4, 1e-6);
    const sx = Math.max(this.domainMax[0] - this.domainMin[0], minSpan);
    const sy = Math.max(this.domainMax[1] - this.domainMin[1], minSpan);
    const sz = this.is3D ? Math.max(this.domainMax[2] - this.domainMin[2], minSpan) : 0;
    this.domainScale = Math.max(sx, sy, sz, minSpan);
    if (!this.is3D) {
      this.orthoHalfHeight = Math.max(sy * 0.62, (sx * 0.58) / Math.max(aspect, 0.4), minSpan * 0.5, 1e-5);
      return;
    }
    const radius = 0.5 * Math.hypot(sx, sy, sz);
    this.distance = Math.max((radius / Math.sin(this.fov * 0.5)) * 1.15, minSpan * 2.0, 1e-4);
    if (preset === "front") {
      this.yaw = -Math.PI * 0.5;
      this.pitch = 0.05;
    } else if (preset === "side") {
      this.yaw = 0.0;
      this.pitch = 0.05;
    } else if (preset === "top") {
      this.yaw = -Math.PI * 0.5;
      this.pitch = Math.PI * 0.495;
    } else {
      this.yaw = -0.78;
      this.pitch = 0.38;
    }
  }

  getMatrices(aspect) {
    if (this.is3D) {
      const cp = Math.cos(this.pitch);
      const sp = Math.sin(this.pitch);
      const cy = Math.cos(this.yaw);
      const sy = Math.sin(this.yaw);
      const eye = [
        this.target[0] + this.distance * cp * cy,
        this.target[1] + this.distance * cp * sy,
        this.target[2] + this.distance * sp,
      ];
      const viewMat = mat4LookAt(eye, this.target, [0, 0, 1]);
      const near = Math.max(this.distance * 0.002, this.domainScale * 1e-5, 1e-7);
      const far = Math.max(this.distance * 50.0, this.domainScale * 100.0, near * 1000.0);
      const projMat = mat4PerspectiveZO(this.fov, aspect, near, far);
      const viewProj = mat4Multiply(projMat, viewMat);
      return { viewMat, projMat, viewProj, eye };
    } else {
      const hh = Math.max(this.orthoHalfHeight, 1e-6);
      const hw = hh * Math.max(aspect, 0.1);
      const zExtent = Math.max(this.domainScale * 10.0, hh * 10.0, 1e-3);
      const eye = [this.target[0], this.target[1], zExtent];
      const viewMat = mat4LookAt(eye, [this.target[0], this.target[1], 0.0], [0, 1, 0]);
      const projMat = mat4OrthoZO(-hw, hw, -hh, hh, zExtent * 0.001, zExtent * 10.0);
      const viewProj = mat4Multiply(projMat, viewMat);
      return { viewMat, projMat, viewProj, eye };
    }
  }

  orbit(dxPx, dyPx) {
    if (!this.is3D) return;
    this.yaw -= dxPx * 0.0065;
    this.pitch = Math.max(-Math.PI * 0.49, Math.min(Math.PI * 0.49, this.pitch + dyPx * 0.0065));
  }

  pan(dxPx, dyPx, width, height) {
    const aspect = width / Math.max(height, 1);
    if (!this.is3D) {
      const worldPerPx = (2 * this.orthoHalfHeight) / Math.max(height, 1);
      this.target[0] -= dxPx * worldPerPx;
      this.target[1] += dyPx * worldPerPx;
      return;
    }
    const { viewMat } = this.getMatrices(aspect);
    const scale = (2 * this.distance * Math.tan(this.fov * 0.5)) / Math.max(height, 1);
    // Right and Up basis vectors from viewMat rows 0 and 1
    const rx = viewMat[0], ry = viewMat[4], rz = viewMat[8];
    const ux = viewMat[1], uy = viewMat[5], uz = viewMat[9];
    this.target[0] += (-dxPx * rx + dyPx * ux) * scale;
    this.target[1] += (-dxPx * ry + dyPx * uy) * scale;
    this.target[2] += (-dxPx * rz + dyPx * uz) * scale;
  }

  zoom(deltaY) {
    const factor = Math.exp(deltaY * 0.0012);
    if (this.is3D) {
      this.distance = Math.max(1e-4, Math.min(1e6, this.distance * factor));
    } else {
      this.orthoHalfHeight = Math.max(1e-5, Math.min(1e5, this.orthoHalfHeight * factor));
    }
  }
}

// -----------------------------------------------------------------------------
// WebGPU Renderer Engine
// -----------------------------------------------------------------------------
class WebGPURenderer {
  constructor(canvas, onAdapterReady, onError) {
    this.canvas = canvas;
    this.onAdapterReady = onAdapterReady;
    this.onError = onError;
    this.device = null;
    this.pendingDraws = 0;
    this.context = null;
    this.format = null;
    this.shaderCode = null;
    this.msaaTexture = null;
    this.depthTexture = null;
    this.msaaWidth = 0;
    this.msaaHeight = 0;
    this.sampleCount = 4;
    this.shaderModule = null;
    this.cullPipeline = null;
    this.cullBGL = null;
    this.particleCullReadBGL = null;
    this.indirectBuffer = null;
    this.indirectBufferB = null;
    this.cullParamsBuffer = null;
    this.cullParamsBufferB = null;
    this.visibleIndicesBuffer = null;
    this.visibleIndicesBufferB = null;
    this.visibleCapacity = 0;
    this.visibleCapacityB = 0;
    this.cullBindGroup = null;
    this.cullBindGroupB = null;
    this.particleCullReadBindGroup = null;
    this.particleCullReadBindGroupB = null;
    this.indirectResetData = new Uint32Array([3, 0, 0, 0]);
    this.cullParamsData = new Uint32Array(4);

    this.uniformBuffer = null;
    this.uniformData = new ArrayBuffer(UNIFORM_BYTES);
    this.uniformF32 = new Float32Array(this.uniformData);
    this.uniformU32 = new Uint32Array(this.uniformData);

    this.uniformBufferB = null;
    this.uniformDataB = new ArrayBuffer(UNIFORM_BYTES);
    this.uniformF32B = new Float32Array(this.uniformDataB);
    this.uniformU32B = new Uint32Array(this.uniformDataB);

    this.particleBuffer = null;
    this.particleAccBuffer = null;
    this.particlePressureBuffer = null;
    this.particleCapacity = 0;
    this.particleCount = 0;

    // Optional GPU-resident frame cache (GPUBuffer per frame, bounded by gpuCacheMaxBytes)
    this.gpuCacheEnabled = false;
    this.gpuCacheMaxBytes = 128 * 1024 * 1024;
    this.gpuFrameCache = new Map(); // frameIndex -> { buffer, accBuffer, pressureBuffer, bindGroup, bytes, particleCount }
    this.gpuCacheBytes = 0;
    this.activeParticleBindGroup = null;

    this.particleBufferB = null;
    this.particleAccBufferB = null;
    this.particlePressureBufferB = null;
    this.particleCapacityB = 0;
    this.particleCountB = 0;
    this.dummyFloatBuffer = null;

    this.gridCellBuffer = null;
    this.gridCellCapacity = 0;
    this.gridCellCount = 0;

    this.gridCellBufferB = null;
    this.gridCellCapacityB = 0;
    this.gridCellCountB = 0;

    this.lineBuffer = null;
    this.lineCapacity = 0;
    this.lineVertexCount = 0;

    this.particlePipeline = null;
    this.linePipeline = null;
    this.gridCellPipeline = null;
    this.vectorPipeline = null;
    this.pathlineBuffer = null;
    this.pathlineVertexCount = 0;
    this.pathlineCapacity = 0;

    this.particleBindGroup = null;
    this.particleBindGroupB = null;
    this.lineBindGroup = null;
    this.lineBindGroupB = null;
    this.gridBindGroup = null;
    this.gridBindGroupB = null;
    this.particleBGL = null;
    this.lineBGL = null;
    this.gridBGL = null;

    this.lastRenderMs = 0;
    this.ready = false;

    // Dedicated GPU-resident frame pool for front-loaded VTKHDF playback (zero-copy bind-group switching)
    this.vtkGpuFrames = new Map(); // frameIdx -> { buffer, bindGroup, bytes, particleCount }
    this.vtkGpuBytes = 0;
    this.vtkGpuMaxBytes = 2 * 1024 * 1024 * 1024; // 2 GiB default VRAM budget
  }

  async init(powerPreference = "low-power") {
    this.ready = false;
    if (!navigator.gpu) {
      this.onError(
        "WebGPU Unavailable",
        "This browser does not expose navigator.gpu. Open this URL in Chrome, Edge, or a WebGPU-enabled browser."
      );
      return false;
    }

    let adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter();
    }
    if (!adapter) {
      this.onError(
        "No WebGPU Adapter Found",
        "navigator.gpu returned no usable graphics adapter. Check GPU drivers or browser hardware acceleration settings."
      );
      return false;
    }

    let info = adapter.info;
    if (!info && typeof adapter.requestAdapterInfo === "function") {
      try { info = await adapter.requestAdapterInfo(); } catch {}
    }
    const label = info
      ? [info.description || info.device || info.architecture, info.vendor].filter(Boolean).join(" · ") || "WebGPU Adapter"
      : "WebGPU Adapter";
    this.adapterLabel = label;

    const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 1073741824);
    const maxBuffer = Math.min(adapter.limits.maxBufferSize || 268435456, 2147483648);
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: maxStorage,
        maxBufferSize: maxBuffer,
      },
    });
    device.lost.then((loss) => {
      if (loss.reason !== "destroyed") {
        this.ready = false;
        this.onError("WebGPU Device Lost", loss.message || "Graphics device reset.");
      }
    });

    this.device = device;
    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();

    if (!this.shaderCode) {
      const resp = await fetch("/shaders.wgsl", { cache: "no-store" });
      if (!resp.ok) throw new Error(`Failed to fetch shaders.wgsl (${resp.status})`);
      this.shaderCode = await resp.text();
    }

    const module = device.createShaderModule({ label: "SPHShaders", code: this.shaderCode });
    const comp = await module.getCompilationInfo();
    const errs = comp.messages.filter((m) => m.type === "error");
    if (errs.length > 0) {
      const txt = errs.map((e) => `L${e.lineNum}: ${e.message}`).join("\n");
      this.onError("WGSL Shader Error", txt);
      return false;
    }

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniformBufferB = device.createBuffer({
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.dummyFloatBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.particleBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ],
    });
    this.cullBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      ],
    });
    this.particleCullReadBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });
    this.lineBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    this.gridBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });

    this.shaderModule = module;
    this.cullPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.particleBGL, this.cullBGL] }),
      compute: { module, entryPoint: "cs_cull_particles" },
    });

    this.indirectBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    this.indirectBufferB = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    this.cullParamsBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.cullParamsBufferB = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._buildRenderPipelines();

    this.lineBindGroup = device.createBindGroup({
      layout: this.lineBGL,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });
    this.lineBindGroupB = device.createBindGroup({
      layout: this.lineBGL,
      entries: [{ binding: 0, resource: { buffer: this.uniformBufferB } }],
    });

    // Allocate initial dummy buffers so bind groups are valid immediately
    this.particleCapacity = 0;
    this.particleCapacityB = 0;
    this.gridCellCapacity = 0;
    this.gridCellCapacityB = 0;
    this.lineCapacity = 0;
    this._ensureParticleCapacity(1024);
    this._ensureParticleCapacityB(64);
    this._ensureGridCellCapacity(256);
    this._ensureGridCellCapacityB(64);
    this._ensureLineCapacity(512);

    this.msaaWidth = 0;
    this.msaaHeight = 0;
    // Keep the old canvas usable until the replacement device is ready.
    this.context.configure({ device, format: this.format, alphaMode: "opaque" });
    this.ready = true;
    this.onAdapterReady(label, powerPreference);
    return true;
  }

  _buildRenderPipelines() {
    const device = this.device;
    const module = this.shaderModule;
    const sc = this.sampleCount;

    this.particlePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.particleBGL, this.particleCullReadBGL] }),
      vertex: { module, entryPoint: "vs_particle" },
      fragment: {
        module,
        entryPoint: sc === 1 ? "fs_particle_fast" : "fs_particle",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      multisample: { count: sc },
    });

    this.linePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.lineBGL] }),
      vertex: {
        module,
        entryPoint: "vs_line",
        buffers: [{
          arrayStride: 28, // vec3<f32> + vec4<f32>
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x4" },
          ],
        }],
      },
      fragment: {
        module,
        entryPoint: "fs_line",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "line-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less-equal",
      },
      multisample: { count: sc },
    });

    this.gridCellPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.gridBGL] }),
      vertex: { module, entryPoint: "vs_grid_cell" },
      fragment: {
        module,
        entryPoint: "fs_grid_cell",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "line-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less-equal",
      },
      multisample: { count: sc },
    });

    this.vectorPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.particleBGL] }),
      vertex: { module, entryPoint: "vs_vector" },
      fragment: {
        module,
        entryPoint: "fs_vector",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "line-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less-equal",
      },
      multisample: { count: sc },
    });

    this.wallSdfPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.lineBGL] }),
      vertex: {
        module,
        entryPoint: "vs_wall_sdf",
        buffers: [{
          arrayStride: WALL_SDF_VERTEX_STRIDE_F32 * 4, // 32 bytes
          attributes: [
            { shaderLocation: 0, offset: 0,  format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32" },
            { shaderLocation: 3, offset: 28, format: "float32" },
          ],
        }],
      },
      fragment: {
        module,
        entryPoint: "fs_wall_sdf",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      multisample: { count: sc },
    });
  }

  setSampleCount(count) {
    const next = count === 1 ? 1 : 4;
    if (this.sampleCount === next) return;
    this.sampleCount = next;
    if (!this.ready) return;
    this.msaaWidth = 0;
    this.msaaHeight = 0;
    this._buildRenderPipelines();
  }

  _ensureCullCapacity(count, isB = false) {
    const needed = Math.max(count, 64);
    if (!isB) {
      if (this.visibleIndicesBuffer && this.visibleCapacity >= needed) return;
      const cap = Math.max(needed, Math.ceil(this.visibleCapacity * 1.5));
      if (this.visibleIndicesBuffer) this.visibleIndicesBuffer.destroy();
      this.visibleIndicesBuffer = this.device.createBuffer({
        size: cap * 4,
        usage: GPUBufferUsage.STORAGE,
      });
      this.visibleCapacity = cap;
      this.cullBindGroup = this.device.createBindGroup({
        layout: this.cullBGL,
        entries: [
          { binding: 0, resource: { buffer: this.visibleIndicesBuffer } },
          { binding: 1, resource: { buffer: this.indirectBuffer } },
          { binding: 2, resource: { buffer: this.cullParamsBuffer } },
        ],
      });
      this.particleCullReadBindGroup = this.device.createBindGroup({
        layout: this.particleCullReadBGL,
        entries: [
          { binding: 0, resource: { buffer: this.visibleIndicesBuffer } },
        ],
      });
    } else {
      if (this.visibleIndicesBufferB && this.visibleCapacityB >= needed) return;
      const cap = Math.max(needed, Math.ceil(this.visibleCapacityB * 1.5));
      if (this.visibleIndicesBufferB) this.visibleIndicesBufferB.destroy();
      this.visibleIndicesBufferB = this.device.createBuffer({
        size: cap * 4,
        usage: GPUBufferUsage.STORAGE,
      });
      this.visibleCapacityB = cap;
      this.cullBindGroupB = this.device.createBindGroup({
        layout: this.cullBGL,
        entries: [
          { binding: 0, resource: { buffer: this.visibleIndicesBufferB } },
          { binding: 1, resource: { buffer: this.indirectBufferB } },
          { binding: 2, resource: { buffer: this.cullParamsBufferB } },
        ],
      });
      this.particleCullReadBindGroupB = this.device.createBindGroup({
        layout: this.particleCullReadBGL,
        entries: [
          { binding: 0, resource: { buffer: this.visibleIndicesBufferB } },
        ],
      });
    }
  }

  _ensureParticleCapacity(count) {
    const needed = Math.max(count, 64);
    if (this.particleBuffer && this.particleAccBuffer && this.particlePressureBuffer && this.particleCapacity >= needed) return;
    const cap = Math.max(needed, Math.ceil(this.particleCapacity * 1.5));
    if (this.particleBuffer) this.particleBuffer.destroy();
    if (this.particleAccBuffer) this.particleAccBuffer.destroy();
    if (this.particlePressureBuffer) this.particlePressureBuffer.destroy();
    this.particleBuffer = this.device.createBuffer({
      size: cap * PARTICLE_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particleAccBuffer = this.device.createBuffer({
      size: cap * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particlePressureBuffer = this.device.createBuffer({
      size: cap * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particleCapacity = cap;
    this.particleBindGroup = this.device.createBindGroup({
      layout: this.particleBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
        { binding: 3, resource: { buffer: this.particleAccBuffer } },
        { binding: 4, resource: { buffer: this.particlePressureBuffer } },
      ],
    });
  }

  uploadWallSdf(vertices, vertexCount) {
    if (!this.ready) return;
    this.wallSdfVertexCount = vertexCount || 0;
    if (!vertices || this.wallSdfVertexCount <= 0) return;
    const needed = this.wallSdfVertexCount;
    if (!this.wallSdfBuffer || (this.wallSdfCapacity || 0) < needed) {
      const cap = Math.max(needed, Math.ceil((this.wallSdfCapacity || 0) * 1.5), 256);
      if (this.wallSdfBuffer) this.wallSdfBuffer.destroy();
      this.wallSdfBuffer = this.device.createBuffer({
        size: cap * WALL_SDF_VERTEX_STRIDE_F32 * 4,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      this.wallSdfCapacity = cap;
    }
    this.device.queue.writeBuffer(
      this.wallSdfBuffer,
      0,
      vertices.buffer,
      vertices.byteOffset,
      this.wallSdfVertexCount * WALL_SDF_VERTEX_STRIDE_F32 * 4
    );
  }

  _ensureGridCellCapacity(count) {
    const needed = Math.max(count, 64);
    if (this.gridCellBuffer && this.gridCellCapacity >= needed) return;
    const cap = Math.max(needed, Math.ceil(this.gridCellCapacity * 1.5));
    if (this.gridCellBuffer) this.gridCellBuffer.destroy();
    this.gridCellBuffer = this.device.createBuffer({
      size: cap * GRID_CELL_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.gridCellCapacity = cap;
    this.gridBindGroup = this.device.createBindGroup({
      layout: this.gridBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 2, resource: { buffer: this.gridCellBuffer } },
      ],
    });
  }

  _ensureLineCapacity(vertexCount) {
    const needed = Math.max(vertexCount, 64);
    if (this.lineBuffer && this.lineCapacity >= needed) return;
    const cap = Math.max(needed, Math.ceil(this.lineCapacity * 1.5));
    if (this.lineBuffer) this.lineBuffer.destroy();
    this.lineBuffer = this.device.createBuffer({
      size: cap * 28,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.lineCapacity = cap;
  }

  clearGpuFrameCache() {
    for (const entry of this.gpuFrameCache.values()) {
      try { entry.buffer.destroy(); } catch {}
      if (entry.accBuffer) { try { entry.accBuffer.destroy(); } catch {} }
      if (entry.pressureBuffer) { try { entry.pressureBuffer.destroy(); } catch {} }
    }
    this.gpuFrameCache.clear();
    this.gpuCacheBytes = 0;
    this.activeParticleBindGroup = this.particleBindGroup;
  }

  getGpuCacheStats() {
    return {
      enabled: this.gpuCacheEnabled,
      frames: this.gpuFrameCache.size,
      bytes: this.gpuCacheBytes,
      maxBytes: this.gpuCacheMaxBytes,
    };
  }

  clearVtkGpuFrames() {
    for (const entry of this.vtkGpuFrames.values()) {
      try { entry.buffer.destroy(); } catch {}
      if (entry.accBuffer) { try { entry.accBuffer.destroy(); } catch {} }
      if (entry.pressureBuffer) { try { entry.pressureBuffer.destroy(); } catch {} }
    }
    this.vtkGpuFrames.clear();
    this.vtkGpuBytes = 0;
    this.activeParticleBindGroup = this.particleBindGroup;
  }

  getVtkGpuStats() {
    return {
      frames: this.vtkGpuFrames.size,
      bytes: this.vtkGpuBytes,
      maxBytes: this.vtkGpuMaxBytes,
    };
  }

  preloadVtkFrame(frameIdx, frame) {
    if (!this.ready || !frame || !frame.buffer) return false;
    const n = frame.particleCount;
    const bytes = n * PARTICLE_STRIDE;
    if (bytes <= 0) return true;
    const gridBytes = (frame.gridCellCount || 0) * GRID_CELL_STRIDE;
    const hasAcc = (frame.fieldMask & FIELD_ACCELERATION) !== 0;
    const hasPrs = (frame.fieldMask & FIELD_DIRECT_PRESSURE) !== 0;
    const accOffset = SPHV_HEADER_BYTES + bytes + gridBytes;
    const accBytes = (hasAcc && accOffset + n * 4 <= frame.buffer.byteLength) ? n * 4 : 0;
    const prsOffset = accOffset + (hasAcc ? n * 4 : 0);
    const prsBytes = (hasPrs && prsOffset + n * 4 <= frame.buffer.byteLength) ? n * 4 : 0;
    const totalBytes = bytes + accBytes + prsBytes;

    const existing = this.vtkGpuFrames.get(frameIdx);
    if (existing) {
      if (existing.particleCount === n && existing.bytes === totalBytes) return true;
      try { existing.buffer.destroy(); } catch {}
      if (existing.accBuffer) { try { existing.accBuffer.destroy(); } catch {} }
      if (existing.pressureBuffer) { try { existing.pressureBuffer.destroy(); } catch {} }
      this.vtkGpuBytes -= existing.bytes;
      this.vtkGpuFrames.delete(frameIdx);
    }
    if ((this.vtkGpuBytes + totalBytes) > this.vtkGpuMaxBytes) return false;
    try {
      const buf = this.device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(buf, 0, frame.buffer, SPHV_HEADER_BYTES, bytes);
      let accBuf = null;
      if (accBytes > 0) {
        accBuf = this.device.createBuffer({
          size: accBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(accBuf, 0, frame.buffer, accOffset, accBytes);
      }
      let prsBuf = null;
      if (prsBytes > 0) {
        prsBuf = this.device.createBuffer({
          size: prsBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(prsBuf, 0, frame.buffer, prsOffset, prsBytes);
      }
      const bg = this.device.createBindGroup({
        layout: this.particleBGL,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: buf } },
          { binding: 3, resource: { buffer: accBuf || this.dummyFloatBuffer } },
          { binding: 4, resource: { buffer: prsBuf || this.dummyFloatBuffer } },
        ],
      });
      this.vtkGpuFrames.set(frameIdx, {
        buffer: buf,
        accBuffer: accBuf,
        pressureBuffer: prsBuf,
        bindGroup: bg,
        bytes: totalBytes,
        particleCount: n,
      });
      this.vtkGpuBytes += totalBytes;
      return true;
    } catch {
      return false;
    }
  }

  bindVtkGpuFrame(frameIdx) {
    const entry = this.vtkGpuFrames.get(frameIdx);
    if (!entry) return false;
    this.particleCount = entry.particleCount;
    this.activeParticleBindGroup = entry.bindGroup;
    this.gridCellCount = 0;
    return true;
  }

  uploadFrame(frame) {
    if (!this.ready || !frame) return;
    if (frame.gpuResident && Number.isInteger(frame.vtkFrameIdx) && this.bindVtkGpuFrame(frame.vtkFrameIdx)) {
      return;
    }
    if (!frame.buffer) return;
    const n = frame.particleCount;
    const particleBytes = n * PARTICLE_STRIDE;
    const gridCount = frame.gridCellCount || 0;
    const gridOffset = SPHV_HEADER_BYTES + particleBytes;
    const hasAcc = (frame.fieldMask & FIELD_ACCELERATION) !== 0;
    const hasPrs = (frame.fieldMask & FIELD_DIRECT_PRESSURE) !== 0;
    const accOffset = gridOffset + gridCount * GRID_CELL_STRIDE;
    const accBytes = (hasAcc && n > 0 && accOffset + n * 4 <= frame.buffer.byteLength) ? n * 4 : 0;
    const prsOffset = accOffset + (hasAcc ? n * 4 : 0);
    const prsBytes = (hasPrs && n > 0 && prsOffset + n * 4 <= frame.buffer.byteLength) ? n * 4 : 0;

    this.particleCount = n;
    let usedGpuCache = false;
    if (this.gpuCacheEnabled && n > 0 && Number.isInteger(frame.frameIndex)) {
      const key = frame.frameIndex;
      const totalBytes = particleBytes + accBytes + prsBytes;
      const existing = this.gpuFrameCache.get(key);
      if (existing && existing.particleCount === n && existing.bytes === totalBytes) {
        // Refresh LRU order and bind directly — zero CPU->GPU upload!
        this.gpuFrameCache.delete(key);
        this.gpuFrameCache.set(key, existing);
        this.activeParticleBindGroup = existing.bindGroup;
        usedGpuCache = true;
      } else if (totalBytes <= this.gpuCacheMaxBytes) {
        if (existing) {
          try { existing.buffer.destroy(); } catch {}
          if (existing.accBuffer) { try { existing.accBuffer.destroy(); } catch {} }
          if (existing.pressureBuffer) { try { existing.pressureBuffer.destroy(); } catch {} }
          this.gpuCacheBytes -= existing.bytes;
          this.gpuFrameCache.delete(key);
        }
        while (this.gpuFrameCache.size > 0 && (this.gpuCacheBytes + totalBytes) > this.gpuCacheMaxBytes) {
          const oldestKey = this.gpuFrameCache.keys().next().value;
          const oldest = this.gpuFrameCache.get(oldestKey);
          try { oldest.buffer.destroy(); } catch {}
          if (oldest.accBuffer) { try { oldest.accBuffer.destroy(); } catch {} }
          if (oldest.pressureBuffer) { try { oldest.pressureBuffer.destroy(); } catch {} }
          this.gpuCacheBytes -= oldest.bytes;
          this.gpuFrameCache.delete(oldestKey);
        }
        const buf = this.device.createBuffer({
          size: particleBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(buf, 0, frame.buffer, SPHV_HEADER_BYTES, particleBytes);
        let accBuf = null;
        if (accBytes > 0) {
          accBuf = this.device.createBuffer({
            size: accBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          this.device.queue.writeBuffer(accBuf, 0, frame.buffer, accOffset, accBytes);
        }
        let prsBuf = null;
        if (prsBytes > 0) {
          prsBuf = this.device.createBuffer({
            size: prsBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          this.device.queue.writeBuffer(prsBuf, 0, frame.buffer, prsOffset, prsBytes);
        }
        const bg = this.device.createBindGroup({
          layout: this.particleBGL,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuffer } },
            { binding: 1, resource: { buffer: buf } },
            { binding: 3, resource: { buffer: accBuf || this.dummyFloatBuffer } },
            { binding: 4, resource: { buffer: prsBuf || this.dummyFloatBuffer } },
          ],
        });
        this.gpuFrameCache.set(key, {
          buffer: buf,
          accBuffer: accBuf,
          pressureBuffer: prsBuf,
          bindGroup: bg,
          bytes: totalBytes,
          particleCount: n,
        });
        this.gpuCacheBytes += totalBytes;
        this.activeParticleBindGroup = bg;
        usedGpuCache = true;
      }
    }
    if (!usedGpuCache) {
      this._ensureParticleCapacity(n);
      if (n > 0) {
        this.device.queue.writeBuffer(
          this.particleBuffer,
          0,
          frame.buffer,
          SPHV_HEADER_BYTES,
          particleBytes
        );
      }
      if (accBytes > 0) {
        this.device.queue.writeBuffer(this.particleAccBuffer, 0, frame.buffer, accOffset, accBytes);
      }
      if (prsBytes > 0) {
        this.device.queue.writeBuffer(this.particlePressureBuffer, 0, frame.buffer, prsOffset, prsBytes);
      }
      this.activeParticleBindGroup = this.particleBindGroup;
    }
    this.gridCellCount = gridCount;
    if (this.gridCellCount > 0) {
      this._ensureGridCellCapacity(this.gridCellCount);
      this.device.queue.writeBuffer(
        this.gridCellBuffer,
        0,
        frame.buffer,
        gridOffset,
        this.gridCellCount * GRID_CELL_STRIDE
      );
    }
  }

  _ensureParticleCapacityB(count) {
    const needed = Math.max(count, 64);
    if (this.particleBufferB && this.particleAccBufferB && this.particlePressureBufferB && this.particleCapacityB >= needed) return;
    const cap = Math.max(needed, Math.ceil(this.particleCapacityB * 1.5));
    if (this.particleBufferB) this.particleBufferB.destroy();
    if (this.particleAccBufferB) this.particleAccBufferB.destroy();
    if (this.particlePressureBufferB) this.particlePressureBufferB.destroy();
    this.particleBufferB = this.device.createBuffer({
      size: cap * PARTICLE_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particleAccBufferB = this.device.createBuffer({
      size: cap * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particlePressureBufferB = this.device.createBuffer({
      size: cap * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particleCapacityB = cap;
    this.particleBindGroupB = this.device.createBindGroup({
      layout: this.particleBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBufferB } },
        { binding: 1, resource: { buffer: this.particleBufferB } },
        { binding: 3, resource: { buffer: this.particleAccBufferB } },
        { binding: 4, resource: { buffer: this.particlePressureBufferB } },
      ],
    });
  }

  _ensureGridCellCapacityB(count) {
    const needed = Math.max(count, 64);
    if (this.gridCellBufferB && this.gridCellCapacityB >= needed) return;
    const cap = Math.max(needed, Math.ceil(this.gridCellCapacityB * 1.5));
    if (this.gridCellBufferB) this.gridCellBufferB.destroy();
    this.gridCellBufferB = this.device.createBuffer({
      size: cap * GRID_CELL_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.gridCellCapacityB = cap;
    this.gridBindGroupB = this.device.createBindGroup({
      layout: this.gridBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBufferB } },
        { binding: 2, resource: { buffer: this.gridCellBufferB } },
      ],
    });
  }

  uploadFrameB(frame) {
    if (!this.ready || !frame || !frame.buffer) return;
    const n = frame.particleCount;
    this._ensureParticleCapacityB(n);
    this.particleCountB = n;
    if (n > 0) {
      this.device.queue.writeBuffer(
        this.particleBufferB,
        0,
        frame.buffer,
        SPHV_HEADER_BYTES,
        n * PARTICLE_STRIDE
      );
    }
    this.gridCellCountB = frame.gridCellCount || 0;
    const gridOffset = SPHV_HEADER_BYTES + n * PARTICLE_STRIDE;
    if (this.gridCellCountB > 0) {
      this._ensureGridCellCapacityB(this.gridCellCountB);
      this.device.queue.writeBuffer(
        this.gridCellBufferB,
        0,
        frame.buffer,
        gridOffset,
        this.gridCellCountB * GRID_CELL_STRIDE
      );
    }
    const hasAcc = (frame.fieldMask & FIELD_ACCELERATION) !== 0;
    const hasPrs = (frame.fieldMask & FIELD_DIRECT_PRESSURE) !== 0;
    const accOffset = gridOffset + this.gridCellCountB * GRID_CELL_STRIDE;
    if (hasAcc && n > 0 && accOffset + n * 4 <= frame.buffer.byteLength) {
      this.device.queue.writeBuffer(this.particleAccBufferB, 0, frame.buffer, accOffset, n * 4);
    }
    const prsOffset = accOffset + (hasAcc ? n * 4 : 0);
    if (hasPrs && n > 0 && prsOffset + n * 4 <= frame.buffer.byteLength) {
      this.device.queue.writeBuffer(this.particlePressureBufferB, 0, frame.buffer, prsOffset, n * 4);
    }
  }

  uploadGridCellsB(float32Centers, count) {
    if (!this.ready) return;
    this.gridCellCountB = count || 0;
    if (this.gridCellCountB > 0) {
      this._ensureGridCellCapacityB(this.gridCellCountB);
      this.device.queue.writeBuffer(
        this.gridCellBufferB,
        0,
        float32Centers,
        0,
        this.gridCellCountB * 4
      );
    }
  }

  uploadGridCells(float32Centers, count) {
    if (!this.ready) return;
    this.gridCellCount = count || 0;
    if (this.gridCellCount > 0) {
      this._ensureGridCellCapacity(this.gridCellCount);
      this.device.queue.writeBuffer(
        this.gridCellBuffer,
        0,
        float32Centers,
        0,
        this.gridCellCount * 4
      );
    }
  }

  uploadLines(float32Verts) {
    if (!this.ready) return;
    const vcount = Math.floor(float32Verts.length / 7);
    this.lineVertexCount = vcount;
    if (vcount === 0) return;
    this._ensureLineCapacity(vcount);
    this.device.queue.writeBuffer(this.lineBuffer, 0, float32Verts, 0, vcount * 7);
  }

  uploadPathlines(float32Verts) {
    if (!this.ready) return;
    const vcount = Math.floor(float32Verts.length / 7);
    this.pathlineVertexCount = vcount;
    if (vcount === 0) return;
    if (vcount > this.pathlineCapacity || !this.pathlineBuffer) {
      if (this.pathlineBuffer) this.pathlineBuffer.destroy();
      this.pathlineCapacity = Math.max(vcount, Math.ceil(this.pathlineCapacity * 1.5), 4096);
      this.pathlineBuffer = this.device.createBuffer({
        size: this.pathlineCapacity * 7 * 4,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    }
    this.device.queue.writeBuffer(this.pathlineBuffer, 0, float32Verts, 0, vcount * 7);
  }

  _ensureAttachments() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (this.msaaWidth !== w || this.msaaHeight !== h) {
      if (this.msaaTexture) { this.msaaTexture.destroy(); this.msaaTexture = null; }
      if (this.depthTexture) { this.depthTexture.destroy(); this.depthTexture = null; }
      if (this.sampleCount > 1) {
        this.msaaTexture = this.device.createTexture({
          size: [w, h],
          sampleCount: this.sampleCount,
          format: this.format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
      }
      this.depthTexture = this.device.createTexture({
        size: [w, h],
        sampleCount: this.sampleCount,
        format: "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.msaaWidth = w;
      this.msaaHeight = h;
    }
    return { w, h, aspect: w / Math.max(h, 1) };
  }

  _fillUniforms(f32, u32, viewMat, projMat, viewProj, params) {
    f32.set(viewMat, 0);
    f32.set(projMat, 16);
    f32.set(viewProj, 32);

    // renderParams (offset 192 -> f32[48..51])
    f32[48] = params.radius;
    f32[49] = params.wallRadiusScale;
    f32[50] = params.cellEdge;
    f32[51] = params.wallDitherLevel;

    // colorParams (offset 208 -> f32[52..55])
    f32[52] = params.minVal;
    f32[53] = params.maxVal;
    f32[54] = 1.0;
    f32[55] = 1.0;

    // eosParams (offset 224 -> f32[56..59])
    f32[56] = params.rho0;
    f32[57] = params.c0;
    f32[58] = params.gamma;
    f32[59] = params.pBg;

    // clipMin (offset 240 -> f32[60..63])
    f32[60] = params.clipMin[0];
    f32[61] = params.clipMin[1];
    f32[62] = params.clipMin[2];
    f32[63] = 0;

    // clipMax (offset 256 -> f32[64..67])
    f32[64] = params.clipMax[0];
    f32[65] = params.clipMax[1];
    f32[66] = params.clipMax[2];
    f32[67] = 0;

    // flags (offset 272 -> u32[68..71])
    u32[68] = params.typeMask >>> 0;
    u32[69] = params.colorField >>> 0;
    u32[70] = params.colormapId >>> 0;
    u32[71] = params.optionBits >>> 0;

    // lightParams (offset 288 -> f32[72..75]) — pre-normalized key light direction
    f32[72] = 0.42038938;
    f32[73] = 0.62057480;
    f32[74] = 0.66061188;
    f32[75] = 1.0;

    // extraParams (offset 304 -> f32[76..79])
    f32[76] = params.vectorScale ?? 0.045;
    f32[77] = params.isoMin ?? 0.0;
    f32[78] = params.isoMax ?? 1.0;
    f32[79] = params.foamThreshold ?? 0.45;

    // extraFlags (offset 320 -> u32[80..83])
    u32[80] = (params.shadingMode ?? 0) >>> 0;
    u32[81] = Math.max(1, params.vectorStride ?? 24) >>> 0;
    u32[82] = (params.isoFilterMode ?? 0) >>> 0;
    u32[83] = (params.vectorColorMode ?? 1) >>> 0;
  }

  renderCompare(camera, paramsA, paramsB, showGridCells, compareMode, swipePos) {
    if (!this.ready) return;
    const t0 = performance.now();
    const { w, h, aspect } = this._ensureAttachments();
    const isSplit = compareMode === "split";
    const halfW = Math.max(1, Math.floor(w / 2));
    const rightW = Math.max(1, w - halfW);
    const viewAspect = isSplit ? (halfW / Math.max(h, 1)) : aspect;
    const { viewMat, projMat, viewProj } = camera.getMatrices(viewAspect);

    this._fillUniforms(this.uniformF32, this.uniformU32, viewMat, projMat, viewProj, paramsA);
    this._fillUniforms(this.uniformF32B, this.uniformU32B, viewMat, projMat, viewProj, paramsB);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);
    this.device.queue.writeBuffer(this.uniformBufferB, 0, this.uniformDataB);

    if (this.particleCount > 0) {
      this._ensureCullCapacity(this.particleCount, false);
      this.device.queue.writeBuffer(this.indirectBuffer, 0, this.indirectResetData);
      this.cullParamsData[0] = this.particleCount >>> 0;
      this.device.queue.writeBuffer(this.cullParamsBuffer, 0, this.cullParamsData);
    }
    if (this.particleCountB > 0) {
      this._ensureCullCapacity(this.particleCountB, true);
      this.device.queue.writeBuffer(this.indirectBufferB, 0, this.indirectResetData);
      this.cullParamsData[0] = this.particleCountB >>> 0;
      this.device.queue.writeBuffer(this.cullParamsBufferB, 0, this.cullParamsData);
    }

    const swapView = this.context.getCurrentTexture().createView();
    const encoder = this.device.createCommandEncoder();

    // GPU compute indirect frustum/clip/type culling for A and B
    if (this.particleCount > 0 || this.particleCountB > 0) {
      const cpass = encoder.beginComputePass();
      cpass.setPipeline(this.cullPipeline);
      if (this.particleCount > 0) {
        cpass.setBindGroup(0, this.activeParticleBindGroup || this.particleBindGroup);
        cpass.setBindGroup(1, this.cullBindGroup);
        cpass.dispatchWorkgroups(Math.ceil(this.particleCount / 256));
      }
      if (this.particleCountB > 0) {
        cpass.setBindGroup(0, this.particleBindGroupB);
        cpass.setBindGroup(1, this.cullBindGroupB);
        cpass.dispatchWorkgroups(Math.ceil(this.particleCountB / 256));
      }
      cpass.end();
    }

    const colorAttachment = this.sampleCount > 1
      ? {
          view: this.msaaTexture.createView(),
          resolveTarget: swapView,
          clearValue: { r: 0.043, g: 0.063, b: 0.098, a: 1.0 },
          loadOp: "clear",
          storeOp: "discard",
        }
      : {
          view: swapView,
          clearValue: { r: 0.043, g: 0.063, b: 0.098, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        };
    const pass = encoder.beginRenderPass({
      colorAttachments: [colorAttachment],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    const splitX = Math.max(1, Math.min(w - 1, Math.round(w * swipePos)));
    const vertsPerCell = camera.is3D ? 24 : 8;

    // --- Simulation A (Left half or left of swipe curtain) ---
    if (isSplit) {
      pass.setViewport(0, 0, halfW, h, 0, 1);
      pass.setScissorRect(0, 0, halfW, h);
    } else {
      pass.setViewport(0, 0, w, h, 0, 1);
      pass.setScissorRect(0, 0, splitX, h);
    }
    if (this.particleCount > 0) {
      pass.setPipeline(this.particlePipeline);
      pass.setBindGroup(0, this.activeParticleBindGroup || this.particleBindGroup);
      pass.setBindGroup(1, this.particleCullReadBindGroup);
      pass.drawIndirect(this.indirectBuffer, 0);
    }
    if (this.lineVertexCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.lineBuffer);
      pass.draw(this.lineVertexCount, 1, 0, 0);
    }
    if (showGridCells && this.gridCellCount > 0 && paramsA.cellEdge > 0) {
      pass.setPipeline(this.gridCellPipeline);
      pass.setBindGroup(0, this.gridBindGroup);
      pass.draw(vertsPerCell, this.gridCellCount, 0, 0);
    }

    // --- Simulation B (Right half or right of swipe curtain) ---
    if (isSplit) {
      pass.setViewport(halfW, 0, rightW, h, 0, 1);
      pass.setScissorRect(halfW, 0, rightW, h);
    } else {
      pass.setViewport(0, 0, w, h, 0, 1);
      pass.setScissorRect(splitX, 0, w - splitX, h);
    }
    if (this.particleCountB > 0) {
      pass.setPipeline(this.particlePipeline);
      pass.setBindGroup(0, this.particleBindGroupB);
      pass.setBindGroup(1, this.particleCullReadBindGroupB);
      pass.drawIndirect(this.indirectBufferB, 0);
    }
    if (this.lineVertexCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.lineBindGroupB);
      pass.setVertexBuffer(0, this.lineBuffer);
      pass.draw(this.lineVertexCount, 1, 0, 0);
    }
    if (showGridCells && this.gridCellCountB > 0 && paramsB.cellEdge > 0) {
      pass.setPipeline(this.gridCellPipeline);
      pass.setBindGroup(0, this.gridBindGroupB);
      pass.draw(vertsPerCell, this.gridCellCountB, 0, 0);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);

    this.lastRenderMs = performance.now() - t0;
  }

  render(camera, params, showGridCells) {
    if (!this.ready) return;
    const t0 = performance.now();
    const { aspect } = this._ensureAttachments();
    const { viewMat, projMat, viewProj } = camera.getMatrices(aspect);

    const f32 = this.uniformF32;
    const u32 = this.uniformU32;
    f32.set(viewMat, 0);
    f32.set(projMat, 16);
    f32.set(viewProj, 32);

    // renderParams (offset 192 -> f32[48..51])
    f32[48] = params.radius;
    f32[49] = params.wallRadiusScale;
    f32[50] = params.cellEdge;
    f32[51] = params.wallDitherLevel;

    // colorParams (offset 208 -> f32[52..55])
    f32[52] = params.minVal;
    f32[53] = params.maxVal;
    f32[54] = 1.0;
    f32[55] = 1.0;

    // eosParams (offset 224 -> f32[56..59])
    f32[56] = params.rho0;
    f32[57] = params.c0;
    f32[58] = params.gamma;
    f32[59] = params.pBg;

    // clipMin (offset 240 -> f32[60..63])
    f32[60] = params.clipMin[0];
    f32[61] = params.clipMin[1];
    f32[62] = params.clipMin[2];
    f32[63] = 0;

    // clipMax (offset 256 -> f32[64..67])
    f32[64] = params.clipMax[0];
    f32[65] = params.clipMax[1];
    f32[66] = params.clipMax[2];
    f32[67] = 0;

    // flags (offset 272 -> u32[68..71])
    u32[68] = params.typeMask >>> 0;
    u32[69] = params.colorField >>> 0;
    u32[70] = params.colormapId >>> 0;
    u32[71] = params.optionBits >>> 0;

    // lightParams (offset 288 -> f32[72..75]) — pre-normalized key light direction
    f32[72] = 0.42038938;
    f32[73] = 0.62057480;
    f32[74] = 0.66061188;
    f32[75] = 1.0;

    // extraParams (offset 304 -> f32[76..79])
    f32[76] = params.vectorScale ?? 0.045;
    f32[77] = params.isoMin ?? 0.0;
    f32[78] = params.isoMax ?? 1.0;
    f32[79] = params.foamThreshold ?? 0.45;

    // extraFlags (offset 320 -> u32[80..83])
    u32[80] = (params.shadingMode ?? 0) >>> 0;
    u32[81] = Math.max(1, params.vectorStride ?? 24) >>> 0;
    u32[82] = (params.isoFilterMode ?? 0) >>> 0;
    u32[83] = (params.vectorColorMode ?? 1) >>> 0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    if (this.particleCount > 0) {
      this._ensureCullCapacity(this.particleCount, false);
      this.device.queue.writeBuffer(this.indirectBuffer, 0, this.indirectResetData);
      this.cullParamsData[0] = this.particleCount >>> 0;
      this.device.queue.writeBuffer(this.cullParamsBuffer, 0, this.cullParamsData);
    }

    const swapView = this.context.getCurrentTexture().createView();
    const encoder = this.device.createCommandEncoder();

    // GPU compute indirect frustum/clip/type culling
    if (this.particleCount > 0) {
      const cpass = encoder.beginComputePass();
      cpass.setPipeline(this.cullPipeline);
      cpass.setBindGroup(0, this.activeParticleBindGroup || this.particleBindGroup);
      cpass.setBindGroup(1, this.cullBindGroup);
      cpass.dispatchWorkgroups(Math.ceil(this.particleCount / 256));
      cpass.end();
    }

    const colorAttachment = this.sampleCount > 1
      ? {
          view: this.msaaTexture.createView(),
          resolveTarget: swapView,
          clearValue: { r: 0.043, g: 0.063, b: 0.098, a: 1.0 },
          loadOp: "clear",
          storeOp: "discard",
        }
      : {
          view: swapView,
          clearValue: { r: 0.043, g: 0.063, b: 0.098, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        };
    const pass = encoder.beginRenderPass({
      colorAttachments: [colorAttachment],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    // 1. Particles (1-triangle sphere impostors via indirect culled draw)
    if (this.particleCount > 0) {
      pass.setPipeline(this.particlePipeline);
      pass.setBindGroup(0, this.activeParticleBindGroup || this.particleBindGroup);
      pass.setBindGroup(1, this.particleCullReadBindGroup);
      pass.drawIndirect(this.indirectBuffer, 0);
    }

    // 1b. Compact SDF Wall Surface (replaces Fixed wall particles when wallMode === "sdf")
    if (params.showWallSdf && this.wallSdfVertexCount > 0 && this.wallSdfBuffer) {
      pass.setPipeline(this.wallSdfPipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.wallSdfBuffer);
      pass.draw(this.wallSdfVertexCount, 1, 0, 0);
    }

    // 2. Wireframe overlays (domain bbox, floor grid, axes, damping, floating)
    if (this.lineVertexCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.lineBuffer);
      pass.draw(this.lineVertexCount, 1, 0, 0);
    }

    // 3. Instanced live SPH occupied cell grid
    if (showGridCells && this.gridCellCount > 0 && params.cellEdge > 0) {
      pass.setPipeline(this.gridCellPipeline);
      pass.setBindGroup(0, this.gridBindGroup);
      const vertsPerCell = camera.is3D ? 24 : 8;
      pass.draw(vertsPerCell, this.gridCellCount, 0, 0);
    }

    // 4. GPU-instanced velocity vector arrows
    if (params.showVectors && this.particleCount > 0 && this.vectorPipeline) {
      const stride = Math.max(1, params.vectorStride || 24);
      const arrowInstances = Math.ceil(this.particleCount / stride);
      if (arrowInstances > 0) {
        pass.setPipeline(this.vectorPipeline);
        pass.setBindGroup(0, this.activeParticleBindGroup || this.particleBindGroup);
        pass.draw(6, arrowInstances, 0, 0);
      }
    }

    // 5. Lagrangian particle pathlines / motion trails
    if (params.showPathlines && this.pathlineVertexCount > 0 && this.pathlineBuffer) {
      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.pathlineBuffer);
      pass.draw(this.pathlineVertexCount, 1, 0, 0);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);

    this.lastRenderMs = performance.now() - t0;
  }
}

// -----------------------------------------------------------------------------
// Overlay line geometry builder (domain box, reference floor grid, axes, damping, floating)
// -----------------------------------------------------------------------------
function pushLine(arr, ax, ay, az, bx, by, bz, r, g, b, a) {
  arr.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
}

function pushBox(arr, mn, mx, r, g, b, a, is3D) {
  const [x0, y0, z0] = mn;
  const [x1, y1, z1] = mx;
  if (!is3D) {
    pushLine(arr, x0, y0, 0, x1, y0, 0, r, g, b, a);
    pushLine(arr, x1, y0, 0, x1, y1, 0, r, g, b, a);
    pushLine(arr, x1, y1, 0, x0, y1, 0, r, g, b, a);
    pushLine(arr, x0, y1, 0, x0, y0, 0, r, g, b, a);
    return;
  }
  pushLine(arr, x0, y0, z0, x1, y0, z0, r, g, b, a);
  pushLine(arr, x1, y0, z0, x1, y1, z0, r, g, b, a);
  pushLine(arr, x1, y1, z0, x0, y1, z0, r, g, b, a);
  pushLine(arr, x0, y1, z0, x0, y0, z0, r, g, b, a);

  pushLine(arr, x0, y0, z1, x1, y0, z1, r, g, b, a);
  pushLine(arr, x1, y0, z1, x1, y1, z1, r, g, b, a);
  pushLine(arr, x1, y1, z1, x0, y1, z1, r, g, b, a);
  pushLine(arr, x0, y1, z1, x0, y0, z1, r, g, b, a);

  pushLine(arr, x0, y0, z0, x0, y0, z1, r, g, b, a);
  pushLine(arr, x1, y0, z0, x1, y0, z1, r, g, b, a);
  pushLine(arr, x1, y1, z0, x1, y1, z1, r, g, b, a);
  pushLine(arr, x0, y1, z0, x0, y1, z1, r, g, b, a);
}

function niceStep(span) {
  const raw = Math.max(span, 1e-9) / 10;
  const exp = Math.pow(10, Math.floor(Math.log10(raw)));
  const frac = raw / exp;
  if (frac < 1.5) return exp;
  if (frac < 3.5) return 2 * exp;
  if (frac < 7.5) return 5 * exp;
  return 10 * exp;
}

function pushDashedLine(arr, ax, ay, az, bx, by, bz, r, g, b, a, segments = 12) {
  for (let i = 0; i < segments; i += 2) {
    const t0 = i / segments;
    const t1 = Math.min(1, (i + 1) / segments);
    pushLine(
      arr,
      ax + (bx - ax) * t0, ay + (by - ay) * t0, az + (bz - az) * t0,
      ax + (bx - ax) * t1, ay + (by - ay) * t1, az + (bz - az) * t1,
      r, g, b, a
    );
  }
}

function pushDashedBox(arr, mn, mx, r, g, b, a, is3D) {
  const [x0, y0, z0] = mn;
  const [x1, y1, z1] = mx;
  if (!is3D) {
    pushDashedLine(arr, x0, y0, 0, x1, y0, 0, r, g, b, a);
    pushDashedLine(arr, x1, y0, 0, x1, y1, 0, r, g, b, a);
    pushDashedLine(arr, x1, y1, 0, x0, y1, 0, r, g, b, a);
    pushDashedLine(arr, x0, y1, 0, x0, y0, 0, r, g, b, a);
    return;
  }
  pushDashedLine(arr, x0, y0, z0, x1, y0, z0, r, g, b, a);
  pushDashedLine(arr, x1, y0, z0, x1, y1, z0, r, g, b, a);
  pushDashedLine(arr, x1, y1, z0, x0, y1, z0, r, g, b, a);
  pushDashedLine(arr, x0, y1, z0, x0, y0, z0, r, g, b, a);

  pushDashedLine(arr, x0, y0, z1, x1, y0, z1, r, g, b, a);
  pushDashedLine(arr, x1, y0, z1, x1, y1, z1, r, g, b, a);
  pushDashedLine(arr, x1, y1, z1, x0, y1, z1, r, g, b, a);
  pushDashedLine(arr, x0, y1, z1, x0, y0, z1, r, g, b, a);

  pushDashedLine(arr, x0, y0, z0, x0, y0, z1, r, g, b, a);
  pushDashedLine(arr, x1, y0, z0, x1, y0, z1, r, g, b, a);
  pushDashedLine(arr, x1, y1, z0, x1, y1, z1, r, g, b, a);
  pushDashedLine(arr, x0, y1, z0, x0, y1, z1, r, g, b, a);
}

function pushCylinderZone(arr, z, mn, mx, is3D) {
  const ox = (z.origin && z.origin[0]) || 0;
  const oy = (z.origin && z.origin[1]) || 0;
  const oz = is3D ? ((z.origin && z.origin[2]) || 0) : 0;
  let dx = (z.direction && z.direction[0]) || 0;
  let dy = (z.direction && z.direction[1]) || 0;
  let dz = (z.direction && z.direction[2]) || 1;
  const len = Math.hypot(dx, dy, dz) || 1;
  dx /= len; dy /= len; dz /= len;

  // Orthonormal basis (u, v) perpendicular to axis
  let ux, uy, uz;
  if (Math.abs(dz) < 0.9) {
    ux = -dy; uy = dx; uz = 0;
  } else {
    ux = 1; uy = 0; uz = 0;
  }
  const ulen = Math.hypot(ux, uy, uz) || 1;
  ux /= ulen; uy /= ulen; uz /= ulen;
  const vx = dy * uz - dz * uy;
  const vy = dz * ux - dx * uz;
  const vz = dx * uy - dy * ux;

  const rMin = Math.max(0, Number(z.radiusMin) || 0);
  const rMax = Math.max(rMin, Number(z.radiusMax) || 0);
  if (!(rMax > 0)) return;

  const drawRing = (center, radius, col, segs = 40) => {
    const step = (Math.PI * 2) / segs;
    for (let i = 0; i < segs; i++) {
      const a0 = i * step, a1 = (i + 1) * step;
      const c0 = Math.cos(a0) * radius, s0 = Math.sin(a0) * radius;
      const c1 = Math.cos(a1) * radius, s1 = Math.sin(a1) * radius;
      pushLine(
        arr,
        center[0] + ux * c0 + vx * s0, center[1] + uy * c0 + vy * s0, center[2] + uz * c0 + vz * s0,
        center[0] + ux * c1 + vx * s1, center[1] + uy * c1 + vy * s1, center[2] + uz * c1 + vz * s1,
        col[0], col[1], col[2], col[3]
      );
    }
  };

  const colInner = [0.96, 0.72, 0.24, 0.55];
  const colOuter = [0.96, 0.55, 0.14, 0.85];

  if (!is3D) {
    if (rMin > 0) drawRing([ox, oy, 0], rMin, colInner, 40);
    drawRing([ox, oy, 0], rMax, colOuter, 48);
    return;
  }

  // Project domain bounding box corners onto cylinder axis to find axial span
  let sMin = Infinity, sMax = -Infinity;
  for (let ix = 0; ix < 2; ix++) {
    const px = (ix === 0 ? mn[0] : mx[0]) - ox;
    for (let iy = 0; iy < 2; iy++) {
      const py = (iy === 0 ? mn[1] : mx[1]) - oy;
      for (let iz = 0; iz < 2; iz++) {
        const pz = (iz === 0 ? mn[2] : mx[2]) - oz;
        const proj = px * dx + py * dy + pz * dz;
        if (proj < sMin) sMin = proj;
        if (proj > sMax) sMax = proj;
      }
    }
  }
  if (!Number.isFinite(sMin) || !(sMax > sMin)) { sMin = -0.5; sMax = 0.5; }

  const pBot = [ox + dx * sMin, oy + dy * sMin, oz + dz * sMin];
  const pTop = [ox + dx * sMax, oy + dy * sMax, oz + dz * sMax];
  if (rMin > 0) {
    drawRing(pBot, rMin, colInner, 36);
    drawRing(pTop, rMin, colInner, 36);
  }
  drawRing(pBot, rMax, colOuter, 44);
  drawRing(pTop, rMax, colOuter, 44);

  // 4 axial rails on outer and inner cylinders
  for (let k = 0; k < 4; k++) {
    const ang = (k * Math.PI) / 2;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const rx = ux * ca + vx * sa, ry = uy * ca + vy * sa, rz = uz * ca + vz * sa;
    pushLine(
      arr,
      pBot[0] + rx * rMax, pBot[1] + ry * rMax, pBot[2] + rz * rMax,
      pTop[0] + rx * rMax, pTop[1] + ry * rMax, pTop[2] + rz * rMax,
      colOuter[0], colOuter[1], colOuter[2], 0.70
    );
    if (rMin > 0) {
      pushLine(
        arr,
        pBot[0] + rx * rMin, pBot[1] + ry * rMin, pBot[2] + rz * rMin,
        pTop[0] + rx * rMin, pTop[1] + ry * rMin, pTop[2] + rz * rMin,
        colInner[0], colInner[1], colInner[2], 0.42
      );
    }
  }
}

function pushPeriodicityOverlay(arr, per, mn, mx, is3D) {
  if (!per || typeof per !== "object") return;
  const cR = 0.16, cG = 0.86, cB = 0.96, cA = 0.78;
  if (per.kind === "box" && Array.isArray(per.min) && Array.isArray(per.max)) {
    const pmn = [per.min[0] || 0, per.min[1] || 0, is3D ? (per.min[2] || 0) : 0];
    const pmx = [per.max[0] || 0, per.max[1] || 0, is3D ? (per.max[2] || 0) : 0];
    pushDashedBox(arr, pmn, pmx, cR, cG, cB, cA, is3D);
    return;
  }
  if (per.kind === "axis") {
    const ax = Math.max(0, Math.min(is3D ? 2 : 1, (per.axis || 1) - 1));
    const lo = Number(per.min);
    const hi = Number(per.max);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
    if (!is3D) {
      const other = ax === 0 ? 1 : 0;
      for (const val of [lo, hi]) {
        const a = [0, 0, 0], b = [0, 0, 0];
        a[ax] = val; b[ax] = val;
        a[other] = mn[other]; b[other] = mx[other];
        pushDashedLine(arr, a[0], a[1], 0, b[0], b[1], 0, cR, cG, cB, cA, 14);
      }
      // Subtle top connector line indicating periodic pairing
      const p0 = [0, 0, 0], p1 = [0, 0, 0];
      p0[ax] = lo; p1[ax] = hi;
      p0[other] = mx[other]; p1[other] = mx[other];
      pushLine(arr, p0[0], p0[1], 0, p1[0], p1[1], 0, cR, cG, cB, 0.35);
    } else {
      const others = [0, 1, 2].filter((d) => d !== ax);
      const o0 = others[0], o1 = others[1];
      for (const val of [lo, hi]) {
        const corners = [
          [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
        ];
        corners[0][ax] = val; corners[0][o0] = mn[o0]; corners[0][o1] = mn[o1];
        corners[1][ax] = val; corners[1][o0] = mx[o0]; corners[1][o1] = mn[o1];
        corners[2][ax] = val; corners[2][o0] = mx[o0]; corners[2][o1] = mx[o1];
        corners[3][ax] = val; corners[3][o0] = mn[o0]; corners[3][o1] = mx[o1];
        for (let i = 0; i < 4; i++) {
          const a = corners[i], b = corners[(i + 1) % 4];
          pushDashedLine(arr, a[0], a[1], a[2], b[0], b[1], b[2], cR, cG, cB, cA, 12);
        }
      }
    }
  }
}

function buildOverlayLines(state) {
  const arr = [];
  const is3D = state.dimensions === 3;
  const mn = state.domainMin;
  const mx = state.domainMax;
  const dx = (state.simInit && state.simInit.constants && state.simInit.constants.dx) || 0;
  const minSpan = Math.max(dx * 4, 1e-6);
  const spanX = Math.max(mx[0] - mn[0], minSpan);
  const spanY = Math.max(mx[1] - mn[1], minSpan);
  const spanZ = is3D ? Math.max(mx[2] - mn[2], minSpan) : 0;
  const maxSpan = Math.max(spanX, spanY, spanZ);

  // 1. Reference grid (XY floor at z = mn[2] in 3D, or XY backdrop in 2D)
  if (state.showFloor) {
    const step = niceStep(maxSpan);
    const pad = step * 1.0;
    const gx0 = Math.floor((mn[0] - pad) / step) * step;
    const gx1 = Math.ceil((mx[0] + pad) / step) * step;
    const gy0 = Math.floor((mn[1] - pad) / step) * step;
    const gy1 = Math.ceil((mx[1] + pad) / step) * step;
    const zPlane = is3D ? mn[2] - 0.002 * maxSpan : -0.02 * maxSpan;
    const eps = step * 1e-4;
    let count = 0;
    for (let x = gx0; x <= gx1 + eps && count < 120; x += step, count++) {
      const major = Math.abs(Math.round(x / step)) % 5 === 0;
      const a = major ? 0.16 : 0.08;
      pushLine(arr, x, gy0, zPlane, x, gy1, zPlane, 0.58, 0.72, 0.90, a);
    }
    count = 0;
    for (let y = gy0; y <= gy1 + eps && count < 120; y += step, count++) {
      const major = Math.abs(Math.round(y / step)) % 5 === 0;
      const a = major ? 0.16 : 0.08;
      pushLine(arr, gx0, y, zPlane, gx1, y, zPlane, 0.58, 0.72, 0.90, a);
    }
  }

  // 2. Domain bounding box, world axes triad & periodic boundary indicators
  if (state.showBbox) {
    pushBox(arr, mn, mx, 0.35, 0.55, 0.78, 0.42, is3D);
    const axisLen = Math.max(maxSpan * 0.16, 1e-6);
    const ox = mn[0], oy = mn[1], oz = is3D ? mn[2] : 0;
    pushLine(arr, ox, oy, oz, ox + axisLen, oy, oz, 0.95, 0.32, 0.32, 0.92); // X red
    pushLine(arr, ox, oy, oz, ox, oy + axisLen, oz, 0.28, 0.88, 0.48, 0.92); // Y green
    if (is3D) {
      pushLine(arr, ox, oy, oz, ox, oy, oz + axisLen, 0.25, 0.62, 0.98, 0.92); // Z blue
    }
    if (state.simInit && state.simInit.periodicity) {
      pushPeriodicityOverlay(arr, state.simInit.periodicity, mn, mx, is3D);
    }
  }

  // 3. Slice box indicator when slicing is enabled
  if (state.sliceEnabled) {
    const cmin = [
      mn[0] + state.clipFracMin[0] * spanX,
      mn[1] + state.clipFracMin[1] * spanY,
      is3D ? mn[2] + state.clipFracMin[2] * spanZ : 0,
    ];
    const cmax = [
      mn[0] + state.clipFracMax[0] * spanX,
      mn[1] + state.clipFracMax[1] * spanY,
      is3D ? mn[2] + state.clipFracMax[2] * spanZ : 0,
    ];
    pushBox(arr, cmin, cmax, 0.98, 0.75, 0.20, 0.75, is3D);
  }

  // 4. Damping / Uniform Flow Zones (box, uniform_flow, plane, cylinder)
  if (state.showDamping && state.simInit && Array.isArray(state.simInit.dampingZones)) {
    for (const z of state.simInit.dampingZones) {
      if (z.kind === "box" || z.kind === "uniform_flow") {
        const zmn = [z.minPoint[0], z.minPoint[1], is3D ? (z.minPoint[2] || 0) : 0];
        const zmx = [z.maxPoint[0], z.maxPoint[1], is3D ? (z.maxPoint[2] || 0) : 0];
        const col = z.kind === "uniform_flow" ? [0.16, 0.84, 0.84, 0.72] : [0.96, 0.60, 0.16, 0.68];
        pushBox(arr, zmn, zmx, col[0], col[1], col[2], col[3], is3D);
      } else if (z.kind === "plane") {
        const o = [z.origin[0], z.origin[1], is3D ? (z.origin[2] || 0) : 0];
        const d = [z.direction[0], z.direction[1], is3D ? (z.direction[2] || 0) : 0];
        const e = [o[0] + d[0] * z.length, o[1] + d[1] * z.length, o[2] + d[2] * z.length];
        pushLine(arr, o[0], o[1], o[2], e[0], e[1], e[2], 0.96, 0.60, 0.16, 0.85);
      } else if (z.kind === "cylinder") {
        pushCylinderZone(arr, z, mn, mx, is3D);
      }
    }
  }

  // 5. Floating & Moving object force diagrams (3D/2D arrows + directional projections)
  forceDiagram.appendOverlayLines(arr, {
    ...state,
    maxSpan,
    dx,
  });

  // 6. Measurement points & free-surface overlays
  measurementsPanel.appendOverlayLines(arr, state);

  // 7. Physical SPH kernel mouse probe reticle & pinned markers
  kernelProbe.appendOverlayLines(arr, state);

  return new Float32Array(arr);
}

// -----------------------------------------------------------------------------
// Fast sampled fluid statistics directly on binary ArrayBuffer (zero copies)
// -----------------------------------------------------------------------------
function computeFluidSampleStats(frame, simInit, colorField) {
  if (!frame || !frame.buffer) return null;
  const n = frame.particleCount;
  if (n === 0) return null;
  const f32 = new Float32Array(frame.buffer, SPHV_HEADER_BYTES, n * 8);
  const u32 = new Uint32Array(frame.buffer, SPHV_HEADER_BYTES, n * 8);
  const step = Math.max(1, Math.floor(n / 2048));
  const c = simInit ? simInit.constants : null;
  const rho0 = c ? c.rho0 : 1000.0;
  const c0 = c ? c.c0 : 40.0;
  const gamma = c ? c.gamma : 7.0;
  const pBg = c ? c.backgroundPressure : 0.0;
  const is3D = frame.dimensions === 3;
  const hasAcc = (frame.fieldMask & FIELD_ACCELERATION) !== 0;
  const hasDirectPressure = (frame.fieldMask & FIELD_DIRECT_PRESSURE) !== 0;
  const accOff = SPHV_HEADER_BYTES + n * PARTICLE_STRIDE + (frame.gridCellCount || 0) * GRID_CELL_STRIDE;
  const accF32 = (hasAcc && accOff + n * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, accOff, n)
    : null;
  const prsOff = accOff + (hasAcc ? n * 4 : 0);
  const prsF32 = (hasDirectPressure && prsOff + n * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, prsOff, n)
    : null;

  let fieldMin = Infinity, fieldMax = -Infinity;
  let maxSpeed = 0;
  let maxPressure = -Infinity, minPressure = Infinity;
  let fluidSamples = 0;

  for (let i = 0; i < n; i += step) {
    const base = i * 8;
    const ptype = u32[base + 7] & 0xff;
    // Focus statistics & auto-range primarily on Fluid particles (fall back to all if no fluid)
    if (ptype !== 1) continue;
    fluidSamples++;
    const px = f32[base + 0], py = f32[base + 1], pz = f32[base + 2];
    const rho = f32[base + 3];
    const vx = f32[base + 4], vy = f32[base + 5], vz = f32[base + 6];
    const spd = Math.hypot(vx, vy, vz);
    if (spd > maxSpeed) maxSpeed = spd;
    const prs = prsF32
      ? prsF32[i]
      : (c0 * c0 * rho0 / gamma) * (Math.pow(Math.max(rho / Math.max(rho0, 1e-6), 0.01), gamma) - 1.0) + pBg;
    if (prs > maxPressure) maxPressure = prs;
    if (prs < minPressure) minPressure = prs;

    let v = spd;
    if (colorField === 1) v = prs;
    else if (colorField === 2) v = rho;
    else if (colorField === 3) v = vx;
    else if (colorField === 4) v = vy;
    else if (colorField === 5) v = vz;
    else if (colorField === 6) v = is3D ? pz : py;
    else if (colorField === 9) v = accF32 ? accF32[i] : 0;
    else if (colorField === 10) v = (u32[base + 7] >>> 24) & 0xff;
    if (v < fieldMin) fieldMin = v;
    if (v > fieldMax) fieldMax = v;
  }

  if (fluidSamples === 0) {
    // Fallback if scene has only non-fluid particles
    for (let i = 0; i < n; i += step) {
      const base = i * 8;
      const ptype = u32[base + 7] & 0xff;
      const rho = f32[base + 3];
      const vx = f32[base + 4], vy = f32[base + 5], vz = f32[base + 6];
      const spd = Math.hypot(vx, vy, vz);
      const prs = prsF32
        ? prsF32[i]
        : (c0 * c0 * rho0 / gamma) * (Math.pow(Math.max(rho / Math.max(rho0, 1e-6), 0.01), gamma) - 1.0) + pBg;
      let v = spd;
      if (colorField === 1) v = prs;
      else if (colorField === 2) v = rho;
      else if (colorField === 6) v = is3D ? f32[base + 2] : f32[base + 1];
      else if (colorField === 9) v = accF32 ? accF32[i] : 0;
      else if (colorField === 10) v = (u32[base + 7] >>> 24) & 0xff;
      if (v < fieldMin) fieldMin = v;
      if (v > fieldMax) fieldMax = v;
      if (spd > maxSpeed) maxSpeed = spd;
      if (prs > maxPressure) maxPressure = prs;
      if (prs < minPressure) minPressure = prs;
    }
  }

  return {
    fieldMin: Number.isFinite(fieldMin) ? fieldMin : 0,
    fieldMax: Number.isFinite(fieldMax) ? fieldMax : 1,
    maxSpeed: Math.max(maxSpeed, frame.maxSpeed || 0),
    minPressure: Number.isFinite(minPressure) ? minPressure : 0,
    maxPressure: Number.isFinite(maxPressure) ? maxPressure : 0,
  };
}

// -----------------------------------------------------------------------------
// Main Application Controller
// -----------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);

const appState = {
  simInit: null,
  status: "idle",
  dimensions: 3,
  domainMin: [0, 0, 0],
  domainMax: [1, 1, 1],
  floatingBodies: null,

  // Render parameters
  colorField: 0,
  colormapId: 0,
  minVal: 0.0,
  maxVal: 3.0,
  autoScale: true,
  neutralWalls: true,
  radiusScale: 0.62,
  wallMode: "solid", // solid | ghost | hidden
  typeVisible: [false, true, true, true, true, true],
  shaded2D: true,
  showBbox: true,
  showFloor: true,
  showDamping: true,
  showFloating: true,
  showMeasurements: true,
  showCells: false,
  sliceEnabled: false,
  clipFracMin: [0, 0, 0],
  clipFracMax: [1, 1, 1],

  // Zero-slowdown budget settings
  powerPreference: renderPreference(),
  renderMode: "on-frame", // "on-frame" | "10" | "20" | "60" | "telemetry-only"
  maxFps: 20,
  maxParticles: 0,

  // Frame ring buffer & live follow
  liveFollow: true,
  frames: [],
  ringBytes: 0,
  currentFrameIdx: -1,
  droppedFrames: 0,
  wsLatencyMs: null,
  liveSnapshot: null,

  // Dirty-flag on-demand rendering
  dirty: true,
  linesDirty: true,
  lastRenderTimestamp: 0,
  rafScheduled: false,
};

const camera = new Camera();
const charts = {
  dt: new SparklineChart($("chDt"), "#38bdf8", "rgba(56, 189, 248, 0.14)", 180, true),
  mps: new SparklineChart($("chMps"), "#4ade80", "rgba(74, 222, 128, 0.14)", 180, true),
  spd: new SparklineChart($("chSpd"), "#fbbf24", "rgba(251, 191, 36, 0.14)", 180, true),
  prs: new SparklineChart($("chPrs"), "#f472b6", "rgba(244, 114, 182, 0.14)", 180, false),
};

const kernelProbe = new KernelProbeController({
  onChange: (markLines) => requestRender(markLines),
});

const lineProbe = new LineProbeController({
  onChange: () => requestRender(false),
  toolbarEl: $("lineProbeToolbar"),
  lineSelectEl: $("selLineProbeActive"),
  propMenuBtnEl: $("btnLineProbeProps"),
  propMenuEl: $("lineProbePropMenu"),
  modeBtnEl: $("btnLineProbeMode"),
  deleteBtnEl: $("btnDeleteLineProbe"),
  clearBtnEl: $("btnClearLineProbe"),
});

const measurementsPanel = new MeasurementsPanel({
  onOverlayChange: (markLines) => requestRender(markLines),
  onSeekTime: (targetTime) => seekToSimulationTime(targetTime),
});

const forceDiagram = new ForceDiagramPanel({
  onOverlayChange: () => requestRender(true),
  onSeekTime: (targetTime) => seekToSimulationTime(targetTime),
});

const vtkhdfPlayer = new VtkhdfPlayer({
  parseBinaryFrame,
  getMaxParticles: () => appState.maxParticles,
  onSessionOpened: (session) => handleVtkhdfSessionOpened(session),
  onFrameReady: (frame, idx, session) => handleVtkhdfFrameReady(frame, idx, session),
  onExitToLive: () => handleVtkhdfExitToLive(),
  onPreloadFrame: (idx, frame) => renderer.preloadVtkFrame(idx, frame),
  onClearGpuPreload: () => renderer.clearVtkGpuFrames(),
  getGpuPreloadStats: () => renderer.getVtkGpuStats(),
});

const compareController = new CompareController({
  parseBinaryFrame,
  getMaxParticles: () => appState.maxParticles,
  onStateChanged: () => {
    if (compareController.active && compareController.syncTime) {
      const fA = getActiveFrame();
      if (fA) compareController.syncToTime(fA.simTime);
    }
    requestRender(false);
  },
  onFrameBReady: (frameB) => {
    renderer.uploadFrameB(frameB);
    if (appState.showCells && frameB.gridCellCount === 0) {
      const ceB = frameB.cellEdge > 0
        ? frameB.cellEdge
        : ((compareController.session && compareController.session.simInit && compareController.session.simInit.cellEdge) || 0);
      if (ceB > 0) {
        const res = computeOccupiedCellsFromFrame(frameB, ceB);
        renderer.uploadGridCellsB(res.data, res.count);
      }
    }
    requestRender(false);
  },
});

function getActiveFrame() {
  if (vtkhdfPlayer.active) return vtkhdfPlayer.currentFrame;
  return appState.currentFrameIdx >= 0 ? appState.frames[appState.currentFrameIdx] : null;
}

function getCurrentDx() {
  return (appState.simInit && appState.simInit.constants && appState.simInit.constants.dx) || 0.02;
}

function showBanner(title, text) {
  $("bannerTitle").textContent = title;
  $("bannerText").textContent = text;
  $("viewportBanner").classList.remove("hidden");
}
function hideBanner() {
  $("viewportBanner").classList.add("hidden");
}

let renderer = new WebGPURenderer(
  $("gpuCanvas"),
  (label, preference) => {
    $("adapterName").textContent = label;
    $("adapterBadge").title = `WebGPU adapter: ${label}. Requested ${preference}. The browser chooses the adapter.`;
    hideBanner();
  },
  (title, text) => {
    $("adapterName").textContent = "Unavailable";
    showBanner(title, text);
  }
);

// Leave room for the solver on a shared GPU. While both draws are busy,
// retain the latest frame and camera state in the normal dirty flag.
const MAX_PENDING_DRAWS = 2;

function trackPreviewDraw(owner) {
  owner.pendingDraws++;
  const complete = () => {
    owner.pendingDraws--;
    if (owner === renderer && owner.ready && appState.dirty) requestRender();
  };
  owner.device.queue.onSubmittedWorkDone().then(complete, complete);
}

let _fpsCapTimerId = 0;

function requestRender(markLines = false) {
  if (markLines) appState.linesDirty = true;
  appState.dirty = true;
  if (appState.renderMode === "telemetry-only") return;
  if (!appState.rafScheduled && renderer.pendingDraws < MAX_PENDING_DRAWS) {
    if (_fpsCapTimerId) {
      clearTimeout(_fpsCapTimerId);
      _fpsCapTimerId = 0;
    }
    appState.rafScheduled = true;
    requestAnimationFrame(renderTick);
  }
}

function renderTick(ts, capture = false) {
  if (!capture) appState.rafScheduled = false;
  if (!renderer.ready || appState.renderMode === "telemetry-only") return;
  if (!appState.dirty && !capture) return;

  // Respect FPS cap when in Eco/Balanced/Smooth capped mode without spinning rAF at 144Hz
  if (appState.renderMode !== "on-frame" && !capture) {
    const cap = Number(appState.renderMode);
    if (Number.isFinite(cap) && cap > 0) {
      const minMs = 1000 / cap;
      const elapsed = ts - appState.lastRenderTimestamp;
      if (elapsed < minMs) {
        if (!_fpsCapTimerId) {
          const waitMs = Math.max(1, Math.ceil(minMs - elapsed));
          _fpsCapTimerId = setTimeout(() => {
            _fpsCapTimerId = 0;
            if (appState.dirty && !appState.rafScheduled && renderer.pendingDraws < MAX_PENDING_DRAWS) {
              appState.rafScheduled = true;
              requestAnimationFrame(renderTick);
            }
          }, waitMs);
        }
        return;
      }
    }
  }

  if (appState.linesDirty) {
    renderer.uploadLines(buildOverlayLines(appState));
    appState.linesDirty = false;
  }

  const dx = getCurrentDx();
  const c = appState.simInit ? appState.simInit.constants : null;
  const is3D = appState.dimensions === 3;
  const mn = appState.domainMin;
  const mx = appState.domainMax;
  const minSpan = Math.max(dx * 4, 1e-6);
  const spanX = Math.max(mx[0] - mn[0], minSpan);
  const spanY = Math.max(mx[1] - mn[1], minSpan);
  const spanZ = is3D ? Math.max(mx[2] - mn[2], minSpan) : 1.0;

  let typeMask = 0;
  for (let t = 1; t <= 5; t++) {
    if (appState.typeVisible[t]) typeMask |= (1 << t);
  }
  if (appState.wallMode === "hidden" || appState.wallMode === "sdf") {
    typeMask &= ~(1 << 2);
  }

  const curFrame = getActiveFrame();

  let optionBits = 0;
  if (is3D) optionBits |= 1;
  if ((appState.simInit && appState.simInit.models && appState.simInit.models.clonedPressureBoundary) ||
      (curFrame && (curFrame.fieldMask & FIELD_CLONED_WALL_P) !== 0)) optionBits |= 2;
  if (appState.shaded2D) optionBits |= 4;
  if (appState.wallMode === "ghost") optionBits |= 8;
  if (appState.sliceEnabled) optionBits |= 16;
  if (appState.neutralWalls) optionBits |= 32;
  if (curFrame && (curFrame.fieldMask & FIELD_DIRECT_PRESSURE) !== 0) optionBits |= 64;

  if (typeof updateVisualStudioOnFrame === "function") {
    updateVisualStudioOnFrame(curFrame);
  }
  const cellEdge = curFrame && curFrame.cellEdge > 0
    ? curFrame.cellEdge
    : (appState.simInit ? appState.simInit.cellEdge : 0);

  const baseParams = {
    radius: dx * appState.radiusScale,
    wallRadiusScale: 0.94,
    cellEdge,
    wallDitherLevel: 0.16,
    showWallSdf: appState.wallMode === "sdf" && Boolean(appState.typeVisible[2]),
    minVal: appState.minVal,
    maxVal: appState.maxVal > appState.minVal ? appState.maxVal : appState.minVal + 1e-12,
    rho0: c ? c.rho0 : 1000.0,
    c0: c ? c.c0 : 40.0,
    gamma: c ? c.gamma : 7.0,
    pBg: c ? c.backgroundPressure : 0.0,
    clipMin: [
      mn[0] + appState.clipFracMin[0] * spanX,
      mn[1] + appState.clipFracMin[1] * spanY,
      is3D ? mn[2] + appState.clipFracMin[2] * spanZ : -1e6,
    ],
    clipMax: [
      mn[0] + appState.clipFracMax[0] * spanX,
      mn[1] + appState.clipFracMax[1] * spanY,
      is3D ? mn[2] + appState.clipFracMax[2] * spanZ : 1e6,
    ],
    typeMask,
    colorField: appState.colorField,
    colormapId: appState.colormapId,
    optionBits,
    shadingMode: appState.shadingMode || 0,
    foamThreshold: appState.foamThreshold ?? 0.45,
    showVectors: Boolean(appState.showVectors),
    vectorStride: appState.vectorStride || 24,
    vectorScale: appState.vectorScale ?? 0.045,
    vectorColorMode: appState.vectorColorMode ?? 1,
    showPathlines: Boolean(appState.showPathlines),
    isoFilterMode: appState.isoFilterMode || 0,
    isoMin: appState.isoMin ?? 0.0,
    isoMax: appState.isoMax ?? 1.0,
  };

  if (compareController.active) {
    const sessB = compareController.session;
    const initB = sessB ? sessB.simInit : null;
    const cB = initB ? initB.constants : null;
    const frameB = compareController.currentFrame;
    const dxB = (cB && cB.dx) || dx;
    const cellEdgeB = (frameB && frameB.cellEdge > 0)
      ? frameB.cellEdge
      : ((initB && initB.cellEdge) || cellEdge);
    let optionBitsB = baseParams.optionBits & ~(2 | 64);
    if ((initB && initB.models && initB.models.clonedPressureBoundary) ||
        (frameB && (frameB.fieldMask & FIELD_CLONED_WALL_P) !== 0)) optionBitsB |= 2;
    if (frameB && (frameB.fieldMask & FIELD_DIRECT_PRESSURE) !== 0) optionBitsB |= 64;
    const paramsB = {
      ...baseParams,
      radius: dxB * appState.radiusScale,
      cellEdge: cellEdgeB,
      rho0: cB ? cB.rho0 : baseParams.rho0,
      c0: cB ? cB.c0 : baseParams.c0,
      gamma: cB ? cB.gamma : baseParams.gamma,
      pBg: cB ? cB.backgroundPressure : baseParams.pBg,
      optionBits: optionBitsB,
    };
    renderer.renderCompare(
      camera,
      baseParams,
      paramsB,
      appState.showCells,
      compareController.mode,
      compareController.swipePos
    );
    const labelA = vtkhdfPlayer.active && vtkhdfPlayer.session
      ? vtkhdfPlayer.session.filename
      : ((appState.simInit && appState.simInit.simulationName) || "LIVE");
    compareController.updateBadges(labelA, curFrame);
  } else {
    renderer.render(
      camera,
      baseParams,
      appState.showCells
    );
  }

  if (!capture) trackPreviewDraw(renderer);
  renderOverlay2D();
  if (studioState.liveCapture && curFrame) studioState.liveCapture.draw(false);

  appState.dirty = false;
  appState.lastRenderTimestamp = ts;
  $("hudRenderMs").textContent = `${renderer.lastRenderMs.toFixed(2)} ms GPU`;
}

function renderOverlay2D() {
  const overlay = $("overlayCanvas");
  if (!overlay) return;
  const cssW = overlay.clientWidth;
  const cssH = overlay.clientHeight;
  if (cssW <= 0 || cssH <= 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (overlay.width !== targetW || overlay.height !== targetH) {
    overlay.width = targetW;
    overlay.height = targetH;
  }
  const ctx = overlay.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const hasMeasLabels = appState.showMeasurements && measurementsPanel.getTotalProbeCount() > 0;
  const hasProbeLabels = kernelProbe.enabled || kernelProbe.pinnedProbes.length > 0;
  const hasLineProbe = lineProbe.hasLine();
  if (hasMeasLabels || hasProbeLabels || hasLineProbe) {
    const aspect = cssW / Math.max(cssH, 1);
    const { viewProj } = camera.getMatrices(aspect);
    if (hasMeasLabels) {
      measurementsPanel.drawCanvas2DLabels(ctx, viewProj, cssW, cssH, appState);
    }
    if (hasProbeLabels) {
      kernelProbe.drawCanvas2DLabels(ctx, viewProj, cssW, cssH);
    }
    if (hasLineProbe) {
      lineProbe.drawCanvas2D(ctx, viewProj, cssW, cssH);
    }
  }
  ctx.restore();
}

// -----------------------------------------------------------------------------
// Colorbar Legend Rendering
// -----------------------------------------------------------------------------
function drawColorbar() {
  const meta = FIELD_META[appState.colorField] || FIELD_META[0];
  $("cbTitle").textContent = meta.short;
  if (meta.categorical) {
    $("colorbarWrap").classList.add("hidden");
    return;
  }
  $("colorbarWrap").classList.remove("hidden");

  const canvas = $("cbCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const t = 1.0 - y / Math.max(h - 1, 1);
    const [r, g, b] = sampleColormapJS(appState.colormapId, t);
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      img.data[idx + 0] = Math.round(r * 255);
      img.data[idx + 1] = Math.round(g * 255);
      img.data[idx + 2] = Math.round(b * 255);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const mid = 0.5 * (appState.minVal + appState.maxVal);
  $("cbMax").textContent = formatCompact(appState.maxVal);
  $("cbMid").textContent = formatCompact(mid);
  $("cbMin").textContent = formatCompact(appState.minVal);
}

// -----------------------------------------------------------------------------
// Metadata & Telemetry UI Rendering
// -----------------------------------------------------------------------------
async function cancelLiveSimulation() {
  const runId = appState.liveRunId;
  if (!runId || vtkhdfPlayer.active || appState.cancelPending === runId ||
      !["running", "paused"].includes(appState.status)) return;
  appState.cancelPending = runId;
  updateSimToggleButton(appState.status);
  try {
    const response = await fetch(`/api/sim/cancel?runId=${encodeURIComponent(runId)}`, { method: "POST" });
    if (!response.ok) throw new Error(response.status === 409
      ? "This simulation is no longer active." : "Cancellation failed. Please try again.");
  } catch (error) {
    if (appState.liveRunId !== runId) return;
    appState.cancelPending = null;
    updateSimToggleButton(appState.status);
    if (!vtkhdfPlayer.active && ["running", "paused"].includes(appState.status)) window.alert(error.message);
  }
}

function updateSimToggleButton(status) {
  const btn = $("btnSimToggle");
  if (!btn) return;
  const cancel = $("btnSimCancel");
  const active = !vtkhdfPlayer.active && (status === "running" || status === "paused");
  const pending = active && !!appState.liveRunId && appState.cancelPending === appState.liveRunId;
  cancel.classList.toggle("hidden", !active || !appState.liveRunId);
  cancel.disabled = pending;
  cancel.textContent = pending ? "Cancelling…" : "Cancel Simulation";
  if (!active || pending) {
    btn.classList.add("hidden");
    return;
  }
  btn.classList.remove("hidden");
  if (status === "paused") {
    btn.textContent = "▶ Start";
    btn.title = "Start / Resume simulation (Space)";
    btn.classList.remove("btn-sim-pause");
    btn.classList.add("btn-sim-resume");
  } else {
    btn.textContent = "⏸ Pause";
    btn.title = "Pause running simulation (Space)";
    btn.classList.remove("btn-sim-resume");
    btn.classList.add("btn-sim-pause");
  }
}

function sendSimControl(action) {
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    appState.ws.send(JSON.stringify({ type: "sim_control", action }));
    return;
  }
  fetch(`/api/sim/${encodeURIComponent(action)}`, { method: "POST" })
    .then((r) => r.ok ? r.json() : null)
    .then((data) => {
      if (data && data.status && !vtkhdfPlayer.active) {
        setStatusBadge(data.status);
      }
    })
    .catch(() => {});
}

function toggleSimPause() {
  if (appState.liveRunId && appState.cancelPending === appState.liveRunId) return;
  if (appState.status === "paused") {
    sendSimControl("resume");
  } else if (appState.status === "running") {
    sendSimControl("pause");
  }
}

function setStatusBadge(status) {
  appState.status = status;
  const el = $("statusBadge");
  el.textContent = status;
  el.className = "pill pill-" + (["running", "paused", "completed", "interrupted", "cancelled", "failed", "vtk"].includes(status) ? status : "idle");
  updateSimToggleButton(status);
}

function renderKV(containerId, pairs) {
  const el = $(containerId);
  el.innerHTML = "";
  for (const [k, v] of pairs) {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    el.appendChild(dt);
    el.appendChild(dd);
  }
}

function syncDimensionUI(dimensions) {
  const is3D = dimensions === 3;
  const sliceAxisZ = $("sliceAxisZ");
  if (sliceAxisZ) sliceAxisZ.style.display = is3D ? "" : "none";
  const depthRow = $("probeDepthRow");
  if (depthRow) depthRow.style.display = is3D ? "" : "none";
  const selColorField = $("selColorField");
  if (selColorField) {
    const velZOpt = selColorField.querySelector('option[value="5"]');
    if (velZOpt) {
      velZOpt.hidden = !is3D;
      velZOpt.disabled = !is3D;
    }
    if (!is3D && appState.colorField === 5) {
      appState.colorField = 0;
      selColorField.value = "0";
      updateColorbarUI();
    }
  }
  if (typeof lineProbeManager !== "undefined" && lineProbeManager) {
    lineProbeManager.setDimensions(dimensions);
  }
  if (typeof forceDiagram !== "undefined" && forceDiagram) {
    forceDiagram.setDimensions(dimensions);
  }
}

function populateMetadata(init, { fitCamera = true } = {}) {
  if (!init) return;
  appState.simInit = init;
  appState.dimensions = init.dimensions || 3;
  $("simName").textContent = init.simulationName || "SPH Simulation";
  $("dimBadge").textContent = `${appState.dimensions}D · ${init.floatType || "Float32"}`;
  syncDimensionUI(appState.dimensions);

  const c = init.constants || {};
  const dx = Number.isFinite(c.dx) && c.dx > 0 ? c.dx : 0.02;

  if (init.initialBounds) {
    const mn = init.initialBounds.min;
    const mx = init.initialBounds.max;
    appState.domainMin = [mn[0] || 0, mn[1] || 0, appState.dimensions === 3 ? (mn[2] || 0) : 0];
    appState.domainMax = [mx[0] || 1, mx[1] || 1, appState.dimensions === 3 ? (mx[2] || 1) : 0];
    if (fitCamera) {
      const canvasEl = $("gpuCanvas");
      const asp = canvasEl ? canvasEl.clientWidth / Math.max(canvasEl.clientHeight, 1) : 1.4;
      camera.fitBounds(appState.domainMin, appState.domainMax, appState.dimensions === 3, asp, dx);
    }
  }

  // Use hydrostatic pressure range preset when switching to Pressure field
  if (init.pressureRange && appState.colorField === 1) {
    appState.minVal = init.pressureRange[0];
    appState.maxVal = init.pressureRange[1];
    $("inpMinVal").value = appState.minVal.toPrecision(4);
    $("inpMaxVal").value = appState.maxVal.toPrecision(4);
  }

  const m = init.models || {};
  renderKV("metaPhysics", [
    ["Kernel", c.kernelType || m.kernel || "--"],
    ["Δx / h / H", `${formatCompact(c.dx)} / ${formatCompact(c.h)} / ${formatCompact(c.H)} m`],
    ["ρ₀ / c₀ / γ", `${formatCompact(c.rho0)} / ${formatCompact(c.c0)} / ${formatCompact(c.gamma)}`],
    ["Gravity g", `${formatCompact(c.g)} m/s²`],
    ["CFL / δᵩ", `${formatCompact(c.CFL)} / ${formatCompact(c.deltaPhi)}`],
    ["Particle Mass m₀", `${formatCompact(c.m0)} kg`],
    ["Time Stepping", m.timeStepping || "--"],
    ["Boundary Mode", m.boundaryMode || "--"],
    ["Viscosity", m.viscosity || "--"],
    ["Density Diffusion", m.densityDiffusion || "--"],
    ["Shifting", m.shiftingMode || "--"],
    ["Output Schedule", init.outputSchedule || "--"],
    ["Precision", `${init.floatType || "--"} (pos: ${init.positionFloatType || "--"})`],
    ["Periodicity", init.periodicity ? `${init.periodicity.kind}` : "None"],
  ]);

  const g = init.gpuConfig;
  if (g) {
    renderKV("metaGpu", [
      ["CUDA Graphs", g.useGraph ? "Enabled" : "Disabled"],
      ["Async Output", g.asyncOutput ? "Enabled" : "Sync"],
      ["Cell Subdivision", `R=${g.cellSubdivision}, Rₓ=${g.xCellSubdivision}`],
      ["Partitioned Grid", g.partitionedCellList ? "Yes (Fluid/Wall)" : "No"],
      ["Sparse Brick Grid", g.sparseGrid ? "Enabled" : "Dense"],
      ["Spherical Row Clip", g.sphericalRowClip ? "Yes" : "No"],
      ["Origin Shift", g.originShift ? "Float32 shifted" : (g.doublePosition ? "Float64" : "Off")],
      ["Packed Buffers", [g.packVelRho && "VelRho", g.packVelRhoP && "VelRhoP", g.packPosition && "Pos4"].filter(Boolean).join(", ") || "Standard"],
      ["Kernel Fusion", [g.fusePredictor && "Predictor", g.fuseCorrector && "Corrector"].filter(Boolean).join(", ") || "Separate"],
      ["Interactions", g.symmetricInteractions ? "N3L Symmetric" : (g.radialInteractions ? "Radial Gather" : "Reference Gather")],
      ["Fast Math", g.fastMath ? "On" : "Strict"],
      ["Compact Buffers", g.compactBuffers ? "On" : "Full"],
      ["Threads / Lanes", `${g.interactionThreads} thr / ${g.lanesPerParticle || "auto"} lane`],
      ["Max Steps/Sync", `${g.maxStepsPerSync}`],
    ]);
  } else {
    renderKV("metaGpu", [["GPU Config", "Not recorded in VTKHDF"]]);
  }

  const geomEl = $("metaGeom");
  geomEl.innerHTML = "";
  const tc = init.typeCounts || {};
  const summaryRow = document.createElement("div");
  summaryRow.className = "geom-row";
  summaryRow.innerHTML = `<div><strong>Total: ${(init.particleCount || 0).toLocaleString()}</strong><small>Fluid ${tc.Fluid || 0} · Fixed ${tc.Fixed || 0} · Moving ${tc.Moving || 0} · Float ${tc.Floating || 0}</small></div>`;
  geomEl.appendChild(summaryRow);
  for (const gm of init.geometries || []) {
    const row = document.createElement("div");
    row.className = "geom-row";
    const tags = [gm.typeName, gm.hasMotion ? "Motion" : "", gm.isFloating ? "Floating" : ""].filter(Boolean).join(" · ");
    row.innerHTML = `<div><strong>Group ${gm.groupMarker}</strong> (${tags})<small>${gm.source}</small></div><div>${(gm.count || 0).toLocaleString()}</div>`;
    geomEl.appendChild(row);
  }

  populateMemory(init.gpuInfo);
  drawColorbar();
  requestRender(true);
}

function populateMemory(info) {
  if (!info) {
    renderKV("metaMem", [["Device & Memory", "Not recorded in VTKHDF"]]);
    return;
  }
  const vramText = info.freeVramBytes > 0
    ? `${formatBytes(info.totalVramBytes)} (${formatBytes(info.freeVramBytes)} free)`
    : formatBytes(info.totalVramBytes);
  const rows = [
    ["CUDA Device", info.deviceName || "--"],
    ["Device VRAM", vramText],
    ["CUDA Pool Used", formatBytes(info.cudaPoolUsedBytes)],
  ];
  if (info.buffers) {
    const b = info.buffers;
    rows.push(["Particle Buffers", formatBytes(b.particlesBytes)]);
    rows.push(["Support Buffers", formatBytes(b.supportBytes)]);
    rows.push(["Cell-List Workspace", formatBytes(b.cellsBytes)]);
    rows.push(["Auxiliary Buffers", formatBytes(b.auxiliaryBytes)]);
    rows.push(["Total Live GPU", formatBytes(b.totalBytes)]);
    rows.push(["Output Pinned/Queue", `${formatBytes(b.outputPinnedBytes)} / ${formatBytes(b.outputQueueBytes)}`]);
    rows.push(["HDF5 Writer Buffer", formatBytes(b.outputWriterBytes)]);
  }
  renderKV("metaMem", rows);
}

function updateFloatingUI(floating, moving = null, simTime = null) {
  const objs = forceDiagram.updateObjects(floating, moving, simTime);
  if (objs.length > 0) {
    appState.floatingBodies = objs;
    $("floatingSection").classList.remove("hidden");
    const list = $("floatingList");
    list.innerHTML = "";
    for (const obj of objs) {
      const div = document.createElement("div");
      div.className = "floating-item";
      const net = obj.contributions.net || [0, 0, 0];
      const fl = obj.contributions.fluid || [0, 0, 0];
      const v = obj.velocity || [0, 0, 0];
      const c = obj.center || [0, 0, 0];
      const fmag = Math.hypot(net[0], net[1], net[2]);
      const flmag = Math.hypot(fl[0], fl[1], fl[2]);
      const vmag = Math.hypot(v[0], v[1], v[2]);
      const tagCls = obj.kind === "Moving" ? "force-kind-moving" : "force-kind-floating";
      div.innerHTML =
        `<div class="floating-item-head">` +
        `<strong><span class="force-kind-tag ${tagCls}">${obj.kind}</span> #${obj.body} (Grp ${obj.groupMarker})</strong>` +
        `<button class="btn-mini btn-fbd-inspect" title="Open Force Diagram for this object">FBD</button>` +
        `</div>` +
        `Pos: (${c.map((val) => Number(val || 0).toFixed(3)).join(", ")})<br>` +
        `|v|: ${vmag.toFixed(3)} m/s · |F<sub>net</sub>|: ${fmag.toFixed(2)} N<br>` +
        `F: (${net[0].toFixed(1)}, ${net[1].toFixed(1)}, ${net[2].toFixed(1)}) N · Fluid: ${flmag.toFixed(1)} N`;
      div.querySelector(".btn-fbd-inspect").addEventListener("click", () => {
        forceDiagram.focusObject(obj.id);
      });
      list.appendChild(div);
    }
    if (appState.showFloating) appState.linesDirty = true;
  } else {
    appState.floatingBodies = null;
    $("floatingSection").classList.add("hidden");
    if (appState.showFloating) appState.linesDirty = true;
  }
}

function updateTelemetryUI(t) {
  const simEnd = appState.simInit ? appState.simInit.simulationTime : 0;
  $("timeLabel").textContent = `${(t.time || 0).toFixed(3)} / ${simEnd.toFixed(3)} s`;
  const pct = Math.max(0, Math.min(100, (t.progress || 0) * 100));
  $("progressPct").textContent = `${pct.toFixed(0)}%`;
  $("progressBar").style.width = `${pct.toFixed(2)}%`;
  $("etaLabel").textContent = appState.status === "running"
    ? (t.etaSeconds > 0 ? `ETA ${formatDuration(t.etaSeconds)}` : formatDuration(t.wallTime))
    : formatDuration(t.wallTime);

  $("execPathBadge").textContent = t.executionPath || "--";
  $("kpiIter").textContent = (t.iteration || 0).toLocaleString();
  $("kpiStepsSec").textContent = Number.isFinite(t.stepsPerSec) ? `${Math.round(t.stepsPerSec).toLocaleString()} steps/s` : "--";
  $("kpiDt").textContent = Number.isFinite(t.dt) ? `${t.dt.toExponential(2)} s` : "--";
  $("kpiMeanDt").textContent = Number.isFinite(t.meanDt) ? `mean ${t.meanDt.toExponential(2)}` : "mean --";

  const mps = Number.isFinite(t.mparticleStepsPerSec) ? t.mparticleStepsPerSec : t.avgMparticleStepsPerSec;
  $("kpiMps").textContent = Number.isFinite(mps) ? `${mps.toFixed(1)} M/s` : "--";
  $("kpiMsStep").textContent = Number.isFinite(t.msPerStep) ? `${t.msPerStep.toFixed(3)} ms/step` : "--";
  $("kpiRebuilds").textContent = `${t.cellListRebuilds || 0} rebuilds`;
  const dims = Array.isArray(t.gridDims) && t.gridDims.length ? t.gridDims.join("×") : "--";
  $("kpiGridDims").textContent = t.frozenParticles > 0 ? `${dims} (${t.frozenParticles} frz)` : `dims ${dims}`;

  appState.droppedFrames = t.droppedFrames || 0;
  $("hudDropped").textContent = `${appState.droppedFrames} skipped`;

  if (Number.isFinite(t.dt) && t.dt > 0) {
    $("chDtVal").textContent = t.dt.toExponential(2);
    charts.dt.push(t.dt);
  }
  if (Number.isFinite(mps) && mps > 0) {
    $("chMpsVal").textContent = mps.toFixed(1);
    charts.mps.push(mps);
  }

  // Floating & Moving object force telemetry
  if ((Array.isArray(t.floating) && t.floating.length > 0) || (Array.isArray(t.moving) && t.moving.length > 0)) {
    updateFloatingUI(t.floating, t.moving, t.time);
  }
}

// -----------------------------------------------------------------------------
// Binary Frame Parser & Ring Buffer
// -----------------------------------------------------------------------------
function parseBinaryFrame(arrayBuffer) {
  if (arrayBuffer.byteLength < SPHV_HEADER_BYTES) return null;
  const dv = new DataView(arrayBuffer);
  const magic = dv.getUint32(0, true);
  if (magic !== SPHV_MAGIC) return null;
  const version = dv.getUint16(4, true);
  if (version !== 1) return null;
  const dimensions = dv.getUint16(6, true);
  const frameIndex = dv.getUint32(8, true);
  const iteration = dv.getUint32(12, true);
  const particleCount = dv.getUint32(16, true);
  const totalParticles = dv.getUint32(20, true);
  const stride = dv.getUint32(24, true);
  const fieldMask = dv.getUint32(28, true);
  const simTime = dv.getFloat64(32, true);
  const dt = dv.getFloat64(40, true);
  const wallTime = dv.getFloat64(48, true);
  const gridCellCount = dv.getUint32(56, true);
  const cellEdge = dv.getFloat32(60, true);
  const bboxMin = [dv.getFloat32(64, true), dv.getFloat32(68, true), dv.getFloat32(72, true)];
  const bboxMax = [dv.getFloat32(76, true), dv.getFloat32(80, true), dv.getFloat32(84, true)];
  const maxSpeed = dv.getFloat32(88, true);
  const flags = dv.getUint32(92, true);

  return {
    buffer: arrayBuffer,
    dimensions,
    frameIndex,
    iteration,
    particleCount,
    totalParticles,
    stride,
    fieldMask,
    simTime,
    dt,
    wallTime,
    gridCellCount,
    cellEdge,
    bboxMin,
    bboxMax,
    maxSpeed,
    flags,
  };
}

function mapFloorCell(x, invEdge) {
  const u = Math.trunc(Math.abs(x) * invEdge + 0.5);
  return x < 0 ? -u : (x > 0 ? u : 0);
}

function computeOccupiedCellsFromFrame(frame, cellEdge) {
  if (!frame || frame.particleCount <= 0 || !(cellEdge > 0)) {
    return { data: new Float32Array(0), count: 0 };
  }
  if (frame._clientGridCells && frame._clientGridCells.cellEdge === cellEdge) {
    return frame._clientGridCells;
  }
  const MAX_CELLS = 60000;
  const invEdge = 1.0 / cellEdge;
  const is3D = frame.dimensions === 3;
  const f32 = new Float32Array(frame.buffer, SPHV_HEADER_BYTES, frame.particleCount * 8);
  const seen = new Set();
  const centers = [];
  for (let i = 0; i < frame.particleCount; i++) {
    const base = i * 8;
    const px = f32[base];
    const py = f32[base + 1];
    const pz = is3D ? f32[base + 2] : 0;
    if (!Number.isFinite(px) || !Number.isFinite(py) || (is3D && !Number.isFinite(pz))) continue;
    const cx = mapFloorCell(px, invEdge);
    const cy = mapFloorCell(py, invEdge);
    const cz = is3D ? mapFloorCell(pz, invEdge) : 0;
    const inRange = cx > -65536 && cx < 65536 && cy > -65536 && cy < 65536 && (!is3D || (cz > -65536 && cz < 65536));
    const key = inRange
      ? (is3D ? ((cx + 65536) + (cy + 65536) * 131072 + (cz + 65536) * 17179869184) : ((cx + 65536) + (cy + 65536) * 131072))
      : (is3D ? `${cx},${cy},${cz}` : `${cx},${cy}`);
    if (!seen.has(key)) {
      seen.add(key);
      centers.push(cx * cellEdge, cy * cellEdge, cz * cellEdge, 0);
      if (seen.size >= MAX_CELLS) break;
    }
  }
  const result = { cellEdge, data: new Float32Array(centers), count: seen.size };
  frame._clientGridCells = result;
  return result;
}

function updateHudParticlesText(frame, displayCellCount) {
  if (!frame) return;
  const strideNote = frame.stride > 1 ? ` (1/${frame.stride} of ${frame.totalParticles.toLocaleString()})` : "";
  const cellNote = displayCellCount > 0 ? ` · ${displayCellCount.toLocaleString()} cells` : "";
  $("hudParticles").textContent = `${frame.particleCount.toLocaleString()} pts${strideNote}${cellNote}`;
}

function syncGridCellsForCurrentFrame(frame = (appState.currentFrameIdx >= 0 ? appState.frames[appState.currentFrameIdx] : null)) {
  if (!frame) return;
  if (!appState.showCells) {
    updateHudParticlesText(frame, frame.gridCellCount);
    return;
  }
  if (frame.gridCellCount > 0) {
    updateHudParticlesText(frame, frame.gridCellCount);
    return;
  }
  const cellEdge = frame.cellEdge > 0
    ? frame.cellEdge
    : (appState.simInit ? appState.simInit.cellEdge : 0);
  if (cellEdge > 0) {
    const res = computeOccupiedCellsFromFrame(frame, cellEdge);
    renderer.uploadGridCells(res.data, res.count);
    updateHudParticlesText(frame, res.count);
  }
}

function refreshWallSdf(frame) {
  const infoEl = $("wallSdfInfo");
  if (appState.wallMode !== "sdf" || !frame || !frame.buffer || !renderer || !renderer.ready) {
    if (infoEl) infoEl.classList.add("hidden");
    return;
  }
  const simKey = `${appState.simInit?.simulationName || ""}_${frame.dimensions}_${frame.particleCount}`;
  if (!appState.wallSdfMesh || appState.wallSdfSimKey !== simKey) {
    appState.wallSdfMesh = extractWallSdfMesh(frame, appState.simInit);
    appState.wallSdfSimKey = simKey;
  }
  const mesh = appState.wallSdfMesh;
  if (!mesh || mesh.vertexCount <= 0) {
    renderer.uploadWallSdf(null, 0);
    if (infoEl) {
      infoEl.textContent = "SDF: no Fixed wall particles in frame";
      infoEl.classList.remove("hidden");
    }
    return;
  }
  interpolateWallSdfFields(mesh, frame, appState.simInit, appState.colorField, {
    neutralWalls: appState.neutralWalls,
  });
  renderer.uploadWallSdf(mesh.vertices, mesh.vertexCount);
  if (infoEl) {
    const pct = mesh.wallParticleCount > 0
      ? Math.max(0, (1 - mesh.quadCount / mesh.wallParticleCount) * 100).toFixed(1)
      : "0.0";
    infoEl.textContent = `SDF: ${mesh.quadCount.toLocaleString()} quads vs ${mesh.wallParticleCount.toLocaleString()} wall pts (${pct}% fewer)`;
    infoEl.classList.remove("hidden");
  }
}

function applyFrameToViewport(frame, pushSparklines = false) {
  renderer.uploadFrame(frame);
  refreshWallSdf(frame);
  if (frame.buffer) {
    syncGridCellsForCurrentFrame(frame);
  }

  // Update bounding box subtly if simulation expands
  if (frame.particleCount > 0) {
    for (let k = 0; k < 3; k++) {
      if (Number.isFinite(frame.bboxMin[k])) appState.domainMin[k] = Math.min(appState.domainMin[k], frame.bboxMin[k]);
      if (Number.isFinite(frame.bboxMax[k])) appState.domainMax[k] = Math.max(appState.domainMax[k], frame.bboxMax[k]);
    }
  }

  const stats = frame.buffer ? computeFluidSampleStats(frame, appState.simInit, appState.colorField) : null;
  if (stats) {
    if (appState.autoScale && !FIELD_META[appState.colorField]?.categorical) {
      let lo = stats.fieldMin;
      let hi = stats.fieldMax;
      if (appState.colorField === 0) lo = 0; // Speed always starts at 0
      if (hi - lo < 1e-12) hi = lo + Math.max(Math.abs(lo) * 0.1, 1e-6);
      appState.minVal = lo;
      appState.maxVal = hi;
      $("inpMinVal").value = Number(lo.toPrecision(4));
      $("inpMaxVal").value = Number(hi.toPrecision(4));
      drawColorbar();
    }
    if (pushSparklines) {
      $("chSpdVal").textContent = stats.maxSpeed.toFixed(2);
      charts.spd.push(stats.maxSpeed);
      const pKpa = stats.maxPressure / 1000.0;
      $("chPrsVal").textContent = pKpa.toFixed(2);
      charts.prs.push(pKpa);
    }
  }

  const displayCells = appState.showCells ? renderer.gridCellCount : frame.gridCellCount;
  updateHudParticlesText(frame, displayCells);

  if (compareController.active && compareController.syncTime) {
    compareController.pendingSync = compareController.syncToTime(frame.simTime);
  }

  // Sync measurements cursor & kernel probe readouts
  measurementsPanel.setCurrentTime(frame.simTime);
  if (kernelProbe.enabled || kernelProbe.pinnedProbes.length > 0) {
    kernelProbe.reevaluateAll(frame, appState.simInit);
  }
  if (lineProbe.hasLine()) {
    lineProbe.reevaluate(frame, appState.simInit);
  }
  const needLines = appState.showMeasurements && measurementsPanel.getTotalProbeCount() > 0;
  requestRender(needLines);
}

function displayFrame(idx) {
  if (idx < 0 || idx >= appState.frames.length) return;
  appState.currentFrameIdx = idx;
  const frame = appState.frames[idx];
  if (vtkhdfPlayer.active) return;

  applyFrameToViewport(frame, appState.liveFollow);

  $("sldTimeline").max = Math.max(0, appState.frames.length - 1);
  $("sldTimeline").value = idx;
  $("lblTimeline").textContent = `Frame #${frame.frameIndex} · t=${frame.simTime.toFixed(3)}s`;

  // Also update header time bar even if telemetry hasn't fired yet
  if (appState.simInit) {
    const simEnd = appState.simInit.simulationTime || 0;
    const initT = appState.simInit.initialTime || 0;
    $("timeLabel").textContent = `${frame.simTime.toFixed(3)} / ${simEnd.toFixed(3)} s`;
    if (simEnd > initT) {
      const pct = Math.max(0, Math.min(100, ((frame.simTime - initT) / (simEnd - initT)) * 100));
      $("progressPct").textContent = `${pct.toFixed(0)}%`;
      $("progressBar").style.width = `${pct.toFixed(2)}%`;
    }
  }
}

function seekToSimulationTime(targetTime) {
  if (!Number.isFinite(targetTime)) return;
  if (window.sweepTools?.seek) return window.sweepTools.seek(targetTime);
  if (vtkhdfPlayer.active) {
    vtkhdfPlayer.seekTime(targetTime);
    return;
  }
  if (appState.frames.length === 0) return;
  let bestIdx = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < appState.frames.length; i++) {
    const d = Math.abs(appState.frames[i].simTime - targetTime);
    if (d < bestDiff) {
      bestDiff = d;
      bestIdx = i;
    }
  }
  appState.liveFollow = false;
  $("btnLiveFollow").classList.remove("active");
  $("btnLiveFollow").textContent = "❚❚ PAUSED";
  sendServerConfig();
  displayFrame(bestIdx);
}

// -----------------------------------------------------------------------------
// VTKHDF Playback Mode <-> Live Mode Transitions
// -----------------------------------------------------------------------------
function handleVtkhdfSessionOpened(session) {
  if (!appState.liveSnapshot) {
    appState.liveSnapshot = {
      simInit: appState.simInit,
      status: appState.status,
      domainMin: [...appState.domainMin],
      domainMax: [...appState.domainMax],
      floatingBodies: appState.floatingBodies,
      measurementsSnap: measurementsPanel.snapshotState(),
      liveFollow: appState.liveFollow,
    };
  }
  sendServerConfig(); // pause live frame push while viewing VTKHDF

  const init = session.simInit ? { ...session.simInit } : {
    simulationName: session.filename,
    dimensions: 3,
    floatType: "Float32",
    constants: { dx: 0.02, rho0: 1000, c0: 40, gamma: 7, backgroundPressure: 0 },
  };
  if (!init.simulationName) init.simulationName = session.filename;
  if (session.times && session.times.length > 0) {
    init.initialTime = session.times[0];
    init.simulationTime = session.times[session.times.length - 1];
  }

  setStatusBadge("vtk");
  $("statusBadge").textContent = "VTKHDF";
  kernelProbe.clearPins();
  updateFloatingUI(null);
  populateMetadata(init, { fitCamera: true });

  measurementsPanel.reset(init.simulationName, init.dimensions || 3);
  if (init.measurements) {
    measurementsPanel.setMetadata(init.measurements, init.simulationName, init.dimensions || 3);
  }
  if (session.measurementHistory) {
    measurementsPanel.loadHistory(session.measurementHistory);
  }
}

function handleVtkhdfFrameReady(frame, idx, session) {
  // Fit camera on first VTKHDF frame if simInit lacked initialBounds
  if (idx === 0 && !window.sweepTools?.fitted && (!session.simInit || !session.simInit.initialBounds) && frame.particleCount > 0) {
    appState.dimensions = frame.dimensions || 3;
    appState.domainMin = [frame.bboxMin[0], frame.bboxMin[1], appState.dimensions === 3 ? frame.bboxMin[2] : 0];
    appState.domainMax = [frame.bboxMax[0], frame.bboxMax[1], appState.dimensions === 3 ? frame.bboxMax[2] : 0];
    const canvasEl = $("gpuCanvas");
    const asp = canvasEl ? canvasEl.clientWidth / Math.max(canvasEl.clientHeight, 1) : 1.4;
    camera.fitBounds(appState.domainMin, appState.domainMax, appState.dimensions === 3, asp, getCurrentDx());
    if (window.sweepTools) window.sweepTools.fitted = true;
    $("dimBadge").textContent = `${appState.dimensions}D · VTKHDF`;
    syncDimensionUI(appState.dimensions);
    appState.linesDirty = true;
  }

  if (session.floatingFrames && idx < session.floatingFrames.length) {
    updateFloatingUI(session.floatingFrames[idx]);
  }

  applyFrameToViewport(frame, false);

  const times = session.times || [];
  const tEnd = times.length > 0 ? times[times.length - 1] : (appState.simInit ? appState.simInit.simulationTime : frame.simTime);
  const pct = session.frameCount > 1 ? (idx / (session.frameCount - 1)) * 100 : 100;
  $("timeLabel").textContent = `${frame.simTime.toFixed(4)} / ${(tEnd || 0).toFixed(4)} s`;
  $("progressPct").textContent = `${pct.toFixed(0)}%`;
  $("progressBar").style.width = `${pct.toFixed(2)}%`;
  $("etaLabel").textContent = `${idx + 1}/${session.frameCount}`;
}

function handleVtkhdfExitToLive() {
  const snap = appState.liveSnapshot;
  appState.liveSnapshot = null;
  kernelProbe.clearPins();

  if (snap) {
    setStatusBadge(snap.status || "idle");
    if (snap.simInit) {
      populateMetadata(snap.simInit, { fitCamera: true });
    } else {
      $("simName").textContent = "Waiting for simulation…";
    }
    appState.domainMin = snap.domainMin;
    appState.domainMax = snap.domainMax;
    updateFloatingUI(snap.floatingBodies);
    measurementsPanel.restoreState(snap.measurementsSnap);
    appState.liveFollow = snap.liveFollow;
    $("btnLiveFollow").classList.toggle("active", appState.liveFollow);
    $("btnLiveFollow").textContent = appState.liveFollow ? "● LIVE" : "❚❚ PAUSED";
  } else {
    setStatusBadge("idle");
  }

  sendServerConfig();
  fetchInitialMeasurementsREST();
  if (appState.frames.length > 0) {
    const targetIdx = appState.liveFollow ? appState.frames.length - 1 : Math.max(0, appState.currentFrameIdx);
    displayFrame(targetIdx);
  } else {
    renderer.particleCount = 0;
    renderer.gridCellCount = 0;
    requestRender(true);
  }
}

function updateGpuCacheStatusUI() {
  const el = $("lblGpuCacheStatus");
  if (!el) return;
  const st = renderer.getGpuCacheStats();
  if (!appState.retainInGpu) {
    el.textContent = "";
    return;
  }
  const mib = (st.bytes / (1024 * 1024)).toFixed(1);
  const maxMib = (st.maxBytes / (1024 * 1024)).toFixed(0);
  el.textContent = `GPU cache: ${st.frames} frame${st.frames === 1 ? "" : "s"} (${mib} / ${maxMib} MiB)`;
}

function pushIncomingFrame(frame) {
  // Reset ring buffer on a fresh simulation initial frame
  if ((frame.flags & 2) !== 0) {
    appState.frames = [];
    appState.ringBytes = 0;
    appState.currentFrameIdx = -1;
    renderer.clearGpuFrameCache();
  }
  appState.frames.push(frame);
  appState.ringBytes += frame.buffer.byteLength;
  while (appState.frames.length > 1 && (appState.frames.length > MAX_RING_FRAMES || appState.ringBytes > MAX_RING_BYTES)) {
    const old = appState.frames.shift();
    appState.ringBytes -= old.buffer.byteLength;
    if (appState.currentFrameIdx > 0) appState.currentFrameIdx--;
  }

  if (vtkhdfPlayer.active) return;

  if (appState.liveFollow) {
    displayFrame(appState.frames.length - 1);
  } else {
    $("sldTimeline").max = Math.max(0, appState.frames.length - 1);
  }
  updateGpuCacheStatusUI();
}

async function hydrateRetainedFrames() {
  try {
    const resp = await fetch("/api/live/frames", { cache: "no-store" });
    if (!resp.ok) return;
    const meta = await resp.json();
    if (!meta || !Array.isArray(meta.frames) || meta.frames.length === 0) return;

    const existingByIndex = new Map();
    for (const f of appState.frames) {
      existingByIndex.set(f.frameIndex, f);
    }

    const hydrated = [];
    let totalBytes = 0;
    for (let i = 0; i < meta.frames.length; i++) {
      const m = meta.frames[i];
      let f = existingByIndex.get(m.frameIndex);
      if (!f) {
        const fResp = await fetch(`/api/live/frame?index=${m.index}`, { cache: "no-store" });
        if (!fResp.ok) continue;
        const buf = await fResp.arrayBuffer();
        f = parseBinaryFrame(buf);
      }
      if (f) {
        hydrated.push(f);
        totalBytes += f.buffer.byteLength;
      }
    }
    if (hydrated.length === 0) return;
    hydrated.sort((a, b) => a.frameIndex - b.frameIndex);
    appState.frames = hydrated;
    appState.ringBytes = totalBytes;
    if (!vtkhdfPlayer.active) {
      const targetIdx = appState.liveFollow
        ? hydrated.length - 1
        : Math.max(0, Math.min(appState.currentFrameIdx, hydrated.length - 1));
      displayFrame(targetIdx);
      updateGpuCacheStatusUI();
    }
  } catch {}
}

// -----------------------------------------------------------------------------
// WebSocket Client (auto-reconnect + control config + ping latency)
// -----------------------------------------------------------------------------
let ws = null;
let reconnectTimer = null;
let pingTimer = null;

function sendServerConfig() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: "config",
    paused: !appState.liveFollow || vtkhdfPlayer.active,
    sendGrid: appState.showCells,
    maxFps: appState.maxFps,
    maxParticles: appState.maxParticles,
    retainFrames: Boolean(appState.retainInGpu),
  }));
}

async function fetchInitialMeasurementsREST() {
  try {
    const resp = await fetch("/api/measurements", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    if (data && Array.isArray(data.times) && data.times.length > 0) {
      if (vtkhdfPlayer.active && appState.liveSnapshot) {
        // Hydrate background snapshot so Back-to-Live has full live measurements
        const tmp = new MeasurementsPanel({ onOverlayChange: () => {}, onSeekTime: () => {} });
        tmp.restoreState(appState.liveSnapshot.measurementsSnap);
        tmp.loadHistory(data);
        appState.liveSnapshot.measurementsSnap = tmp.snapshotState();
      } else if (!vtkhdfPlayer.active) {
        measurementsPanel.loadHistory(data);
      }
    }
  } catch {}
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws`;
  try {
    ws = new WebSocket(url);
  } catch {
    scheduleReconnect();
    return;
  }
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    $("connDot").className = "brand-dot connected";
    sendServerConfig();
    fetchInitialMeasurementsREST();
    hydrateRetainedFrames();
    if (pingTimer) clearInterval(pingTimer);
    pingTimer = setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "ping", t: performance.now() }));
      }
    }, 3000);
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.type === "hello") {
        if (!vtkhdfPlayer.active) setStatusBadge(msg.status || (msg.paused ? "paused" : "idle"));
        if (msg.title) document.title = `${msg.title} · SPHExampleGPU WebGPU`;
      } else if (msg.type === "control") {
        const nextStatus = msg.status || (msg.paused ? "paused" : "running");
        if (vtkhdfPlayer.active && appState.liveSnapshot) {
          appState.liveSnapshot.status = nextStatus;
        } else if (!vtkhdfPlayer.active) {
          setStatusBadge(nextStatus);
        }
      } else if (msg.type === "sim_init") {
        appState.liveRunId = msg.runId;
        const initStatus = msg.paused ? "paused" : "running";
        if (msg.viewerConfig && typeof msg.viewerConfig.retainFrames === "boolean") {
          appState.retainInGpu = msg.viewerConfig.retainFrames;
          renderer.gpuCacheEnabled = appState.retainInGpu;
          if (typeof msg.viewerConfig.retainMaxBytes === "number" && msg.viewerConfig.retainMaxBytes > 0) {
            renderer.gpuCacheMaxBytes = msg.viewerConfig.retainMaxBytes;
          }
          const chk = $("chkRetainGpu");
          if (chk) chk.checked = appState.retainInGpu;
          updateGpuCacheStatusUI();
        }
        if (vtkhdfPlayer.active && appState.liveSnapshot) {
          appState.liveSnapshot.simInit = msg;
          appState.liveSnapshot.status = initStatus;
          return;
        }
        setStatusBadge(initStatus);
        Object.values(charts).forEach((ch) => ch.clear());
        updateFloatingUI(null);
        populateMetadata(msg, { fitCamera: true });
        measurementsPanel.reset(msg.simulationName, msg.dimensions || 3);
        if (msg.measurements) {
          measurementsPanel.setMetadata(msg.measurements, msg.simulationName, msg.dimensions || 3);
        }
      } else if (msg.type === "measurement_sample") {
        if (vtkhdfPlayer.active) return;
        measurementsPanel.pushSample(msg);
      } else if (msg.type === "measurement_history") {
        if (vtkhdfPlayer.active) return;
        measurementsPanel.loadHistory(msg);
      } else if (msg.type === "telemetry") {
        if (vtkhdfPlayer.active) return;
        updateTelemetryUI(msg);
      } else if (msg.type === "sim_end") {
        if (vtkhdfPlayer.active && appState.liveSnapshot) {
          appState.liveSnapshot.status = msg.status || "completed";
          return;
        }
        setStatusBadge(msg.status || "completed");
        if (msg.gpuInfo) populateMemory(msg.gpuInfo);
        if (msg.performance) {
          const p = msg.performance;
          $("kpiIter").textContent = (p.steps || 0).toLocaleString();
          if (Number.isFinite(p.mparticleStepsPerSecond)) $("kpiMps").textContent = `${p.mparticleStepsPerSecond.toFixed(1)} M/s`;
          if (Number.isFinite(p.millisecondsPerStep)) $("kpiMsStep").textContent = `${p.millisecondsPerStep.toFixed(3)} ms/step`;
          if (Number.isFinite(p.meanTimestep)) $("kpiMeanDt").textContent = `mean ${p.meanTimestep.toExponential(2)}`;
          $("etaLabel").textContent = formatDuration(p.wallTimeSeconds);
          if (msg.status === "completed") {
            $("progressPct").textContent = "100%";
            $("progressBar").style.width = "100%";
          }
        }
        if (msg.diagnostics) {
          $("kpiRebuilds").textContent = `${msg.diagnostics.cellListRebuilds || 0} rebuilds`;
        }
        if (msg.execution) {
          $("execPathBadge").textContent = msg.execution.path || "--";
        }
        if (msg.retainedFrames && msg.retainedFrames.count > 0) {
          hydrateRetainedFrames();
        }
      } else if (msg.type === "pong") {
        const rtt = performance.now() - (msg.t || 0);
        appState.wsLatencyMs = rtt;
        $("hudLatency").textContent = `${rtt.toFixed(1)} ms WS`;
      }
    } else if (ev.data instanceof ArrayBuffer) {
      const frame = parseBinaryFrame(ev.data);
      if (frame) pushIncomingFrame(frame);
    }
  };

  ws.onclose = () => {
    $("connDot").className = "brand-dot disconnected";
    if (pingTimer) { clearInterval(pingTimer); pingTimer = null; }
    scheduleReconnect();
  };

  ws.onerror = () => {
    try { ws.close(); } catch {}
  };
}

function scheduleReconnect() {
  if (reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connectWebSocket();
  }, 1200);
}

// -----------------------------------------------------------------------------
// UI Event Bindings & Camera Interaction
// -----------------------------------------------------------------------------
function bindUI() {
  // Color & field
  $("selColorField").addEventListener("change", (e) => {
    appState.colorField = Number(e.target.value);
    const activeFrame = getActiveFrame();
    if (appState.colorField === 1 && appState.simInit && appState.simInit.pressureRange && !appState.autoScale) {
      appState.minVal = appState.simInit.pressureRange[0];
      appState.maxVal = appState.simInit.pressureRange[1];
      $("inpMinVal").value = appState.minVal;
      $("inpMaxVal").value = appState.maxVal;
    } else if (appState.autoScale && activeFrame) {
      const stats = computeFluidSampleStats(activeFrame, appState.simInit, appState.colorField);
      if (stats) {
        appState.minVal = (appState.colorField === 0 || appState.colorField === 9) ? 0 : stats.fieldMin;
        appState.maxVal = stats.fieldMax > appState.minVal ? stats.fieldMax : appState.minVal + 1;
        $("inpMinVal").value = Number(appState.minVal.toPrecision(4));
        $("inpMaxVal").value = Number(appState.maxVal.toPrecision(4));
      }
    }
    refreshWallSdf(activeFrame);
    drawColorbar();
    requestRender();
  });

  $("selColormap").addEventListener("change", (e) => {
    appState.colormapId = Number(e.target.value);
    drawColorbar();
    requestRender();
  });

  const onRangeManual = () => {
    const lo = parseFloat($("inpMinVal").value);
    const hi = parseFloat($("inpMaxVal").value);
    if (Number.isFinite(lo)) appState.minVal = lo;
    if (Number.isFinite(hi)) appState.maxVal = hi;
    appState.autoScale = false;
    $("chkAutoScale").checked = false;
    drawColorbar();
    requestRender();
  };
  $("inpMinVal").addEventListener("change", onRangeManual);
  $("inpMaxVal").addEventListener("change", onRangeManual);

  $("chkAutoScale").addEventListener("change", (e) => {
    appState.autoScale = e.target.checked;
    const activeFrame = getActiveFrame();
    if (appState.autoScale && activeFrame) {
      applyFrameToViewport(activeFrame, false);
    }
  });

  $("btnAutoRange").addEventListener("click", () => {
    const activeFrame = getActiveFrame();
    if (!activeFrame) return;
    const stats = computeFluidSampleStats(activeFrame, appState.simInit, appState.colorField);
    if (!stats) return;
    appState.minVal = appState.colorField === 0 ? 0 : stats.fieldMin;
    appState.maxVal = stats.fieldMax > appState.minVal ? stats.fieldMax : appState.minVal + 1;
    $("inpMinVal").value = Number(appState.minVal.toPrecision(4));
    $("inpMaxVal").value = Number(appState.maxVal.toPrecision(4));
    drawColorbar();
    requestRender();
  });

  $("chkNeutralWalls").addEventListener("change", (e) => {
    appState.neutralWalls = e.target.checked;
    refreshWallSdf(getActiveFrame());
    requestRender();
  });

  // Particles & walls
  $("sldRadius").addEventListener("input", (e) => {
    appState.radiusScale = parseFloat(e.target.value);
    $("lblRadius").textContent = `${appState.radiusScale.toFixed(2)}×Δx`;
    requestRender();
  });

  $("selWallMode").addEventListener("change", (e) => {
    appState.wallMode = e.target.value;
    refreshWallSdf(getActiveFrame());
    requestRender();
  });

  if ($("selRenderAA")) {
    $("selRenderAA").addEventListener("change", (e) => {
      const sc = parseInt(e.target.value, 10) === 1 ? 1 : 4;
      if (renderer) renderer.setSampleCount(sc);
      requestRender();
    });
  }

  for (let t = 1; t <= 5; t++) {
    $(`chkType${t}`).addEventListener("change", (e) => {
      appState.typeVisible[t] = e.target.checked;
      requestRender();
    });
  }

  $("chkShaded2D").addEventListener("change", (e) => {
    appState.shaded2D = e.target.checked;
    requestRender();
  });

  // Overlays & slicing
  $("chkShowBbox").addEventListener("change", (e) => { appState.showBbox = e.target.checked; requestRender(true); });
  $("chkShowFloor").addEventListener("change", (e) => { appState.showFloor = e.target.checked; requestRender(true); });
  $("chkShowDamping").addEventListener("change", (e) => { appState.showDamping = e.target.checked; requestRender(true); });
  $("chkShowFloating").addEventListener("change", (e) => { appState.showFloating = e.target.checked; requestRender(true); });
  $("chkShowMeasurements").addEventListener("change", (e) => { appState.showMeasurements = e.target.checked; requestRender(true); });
  $("chkShowCells").addEventListener("change", (e) => {
    appState.showCells = e.target.checked;
    sendServerConfig();
    syncGridCellsForCurrentFrame();
    requestRender();
  });

  // Physical SPH Kernel Probe controls
  const setProbeMode = (enabled) => {
    kernelProbe.setEnabled(enabled);
    $("chkProbeEnable").checked = enabled;
    $("btnProbeToggle").classList.toggle("active", enabled);
    $("gpuCanvas").classList.toggle("probe-cursor", enabled);
  };
  $("chkProbeEnable").addEventListener("change", (e) => setProbeMode(e.target.checked));
  $("btnProbeToggle").addEventListener("click", () => setProbeMode(!kernelProbe.enabled));
  $("chkProbeFluidOnly").addEventListener("change", (e) => {
    kernelProbe.setFluidOnly(e.target.checked);
    lineProbe.setFluidOnly(e.target.checked);
  });
  $("selProbeDepth3D").addEventListener("change", (e) => kernelProbe.setDepthMode3D(e.target.value));
  $("btnClearPins").addEventListener("click", () => kernelProbe.clearPins());
  if (document.body.classList.contains("sweep-tile")) {
    window.sweepTools = {
      pins: kernelProbe, lines: lineProbe, frame: getActiveFrame, init: () => appState.simInit,
      captureView: simulationView(),
      camera, render: requestRender,
      aspect: () => canvas.clientWidth / Math.max(canvas.clientHeight, 1),
      fittedView(min, max, aspect, dx) {
        const view = new Camera();
        view.fitBounds(min, max, camera.is3D, aspect, dx);
        if (view.is3D && aspect < 1) view.distance /= Math.max(aspect, 0.1);
        return view;
      },
      setMode(mode) {
        setProbeMode(mode === "point");
        $("gpuCanvas").classList.toggle("draw-line", mode === "line");
      },
      setFluidOnly(enabled) {
        kernelProbe.setFluidOnly(enabled);
        lineProbe.setFluidOnly(enabled);
      },
      showMeasurements: enabled => measurementsPanel.toggleDrawer(enabled),
    };
  }

  $("chkSliceEnable").addEventListener("change", (e) => {
    appState.sliceEnabled = e.target.checked;
    $("sliceControls").classList.toggle("disabled", !appState.sliceEnabled);
    requestRender(true);
  });

  const bindSlice = (axis, minId, maxId) => {
    $(minId).addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      appState.clipFracMin[axis] = Math.min(v, appState.clipFracMax[axis] - 0.01);
      requestRender(true);
    });
    $(maxId).addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      appState.clipFracMax[axis] = Math.max(v, appState.clipFracMin[axis] + 0.01);
      requestRender(true);
    });
  };
  bindSlice(0, "sldClipXMin", "sldClipXMax");
  bindSlice(1, "sldClipYMin", "sldClipYMax");
  bindSlice(2, "sldClipZMin", "sldClipZMax");

  $("btnResetSlice").addEventListener("click", () => {
    appState.clipFracMin = [0, 0, 0];
    appState.clipFracMax = [1, 1, 1];
    ["X", "Y", "Z"].forEach((ax) => {
      $(`sldClip${ax}Min`).value = "0";
      $(`sldClip${ax}Max`).value = "1";
    });
    requestRender(true);
  });

  // Zero-slowdown budget controls
  $("selPowerPref").addEventListener("change", switchRenderGPU);

  $("selRenderMode").addEventListener("change", (e) => {
    appState.renderMode = e.target.value;
    if (appState.renderMode !== "telemetry-only") requestRender();
  });

  $("selMaxFps").addEventListener("change", (e) => {
    appState.maxFps = Number(e.target.value);
    sendServerConfig();
  });

  $("selMaxParticles").addEventListener("change", (e) => {
    appState.maxParticles = Number(e.target.value);
    sendServerConfig();
    if (vtkhdfPlayer.active) vtkhdfPlayer.invalidateForMaxParticles();
    if (compareController.active) compareController.invalidateCacheForMaxParticles();
  });

  const chkRetainGpu = $("chkRetainGpu");
  if (chkRetainGpu) {
    chkRetainGpu.addEventListener("change", (e) => {
      appState.retainInGpu = e.target.checked;
      renderer.gpuCacheEnabled = appState.retainInGpu;
      if (!appState.retainInGpu) {
        renderer.clearGpuFrameCache();
      } else {
        const activeFrame = getActiveFrame();
        if (activeFrame) renderer.uploadFrame(activeFrame);
      }
      updateGpuCacheStatusUI();
      sendServerConfig();
    });
  }

  // Header & Panel toggles
  $("btnToggleLeft").addEventListener("click", (e) => {
    const collapsed = $("leftPanel").classList.toggle("collapsed");
    e.currentTarget.classList.toggle("active", !collapsed);
    requestRender();
  });
  $("btnToggleRight").addEventListener("click", (e) => {
    const collapsed = $("rightPanel").classList.toggle("collapsed");
    e.currentTarget.classList.toggle("active", !collapsed);
    requestRender();
  });
  const liveTuner = initTunerModal({
    runTune: async (mode, opts = {}) => {
      const resp = await fetch("/api/tune", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          enforceTimeBudget: opts.enforceTimeBudget ?? true,
          maxSeconds: opts.maxSeconds ?? 10.0,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      return data;
    },
  });
  const btnAutoTune = $("btnAutoTune");
  if (btnAutoTune) {
    btnAutoTune.addEventListener("click", () => liveTuner.open());
  }

  if ($("btnSimToggle")) {
    $("btnSimToggle").addEventListener("click", toggleSimPause);
    $("btnSimCancel").addEventListener("click", cancelLiveSimulation);
  }
  $("btnScreenshot").addEventListener("click", saveCurrentSnap);
  $("btnClearCharts").addEventListener("click", () => {
    Object.values(charts).forEach((c) => c.clear());
  });

  // Metadata tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-body").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Camera preset buttons
  const aspect = () => $("gpuCanvas").clientWidth / Math.max($("gpuCanvas").clientHeight, 1);
  $("btnCamFit").addEventListener("click", () => {
    camera.fitBounds(appState.domainMin, appState.domainMax, appState.dimensions === 3, aspect(), getCurrentDx());
    requestRender();
  });
  $("btnCamFront").addEventListener("click", () => { camera.setPreset("front", aspect(), getCurrentDx()); requestRender(); });
  $("btnCamSide").addEventListener("click", () => { camera.setPreset("side", aspect(), getCurrentDx()); requestRender(); });
  $("btnCamTop").addEventListener("click", () => { camera.setPreset("top", aspect(), getCurrentDx()); requestRender(); });
  $("btnCamIso").addEventListener("click", () => { camera.setPreset("iso", aspect(), getCurrentDx()); requestRender(); });

  // Live / Scrub timeline
  const setLiveFollow = (live) => {
    const changed = appState.liveFollow !== live;
    appState.liveFollow = live;
    $("btnLiveFollow").classList.toggle("active", live);
    $("btnLiveFollow").textContent = live ? "● LIVE" : "❚❚ PAUSED";
    if (changed) sendServerConfig();
    if (live && appState.frames.length > 0) {
      displayFrame(appState.frames.length - 1);
    }
  };
  $("btnLiveFollow").addEventListener("click", () => setLiveFollow(!appState.liveFollow));
  let _liveScrubRaf = 0;
  let _liveScrubIdx = -1;
  $("sldTimeline").addEventListener("input", (e) => {
    setLiveFollow(false);
    _liveScrubIdx = Number(e.target.value);
    if (!_liveScrubRaf) {
      _liveScrubRaf = requestAnimationFrame(() => {
        _liveScrubRaf = 0;
        const idx = _liveScrubIdx;
        _liveScrubIdx = -1;
        if (idx >= 0) displayFrame(idx);
      });
    }
  });
  $("btnStepPrev").addEventListener("click", () => {
    setLiveFollow(false);
    if (appState.currentFrameIdx > 0) displayFrame(appState.currentFrameIdx - 1);
  });
  $("btnStepNext").addEventListener("click", () => {
    setLiveFollow(false);
    if (appState.currentFrameIdx < appState.frames.length - 1) displayFrame(appState.currentFrameIdx + 1);
  });

  // Mouse camera controls + Physical SPH Kernel Probe hover & click-to-pin
  const canvas = $("gpuCanvas");
  let dragMode = null; // "orbit" | "pan"
  let lastX = 0, lastY = 0;
  let downX = 0, downY = 0;
  let downButton = -1;
  let movedPx = 0;
  let lineStartWorld = null;
  let lineSnapRefWorld = null;
  let linePlaneNormal = [0, 0, 1];

  window.addEventListener("blur", () => {
    if (dragMode === "orbit" || dragMode === "pan") dragMode = null;
  });

  function computeDragPlaneNormal(anchorWorld) {
    if (camera.is3D && anchorWorld) {
      const { eye } = camera.getMatrices(canvas.clientWidth / Math.max(canvas.clientHeight, 1));
      const nx = eye[0] - anchorWorld[0];
      const ny = eye[1] - anchorWorld[1];
      const nz = eye[2] - anchorWorld[2];
      const nlen = Math.hypot(nx, ny, nz);
      return nlen > 1e-9 ? [nx / nlen, ny / nlen, nz / nlen] : [0, 0, 1];
    }
    return [0, 0, 1];
  }

  function hitTestLineProbeFromEvent(clientX, clientY) {
    if (!lineProbe.hasLine()) return null;
    const rect = canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    const asp = rect.width / Math.max(rect.height, 1);
    const { viewProj } = camera.getMatrices(asp);
    return lineProbe.hitTest(cx, cy, viewProj, rect.width, rect.height);
  }

  function pickWorldFromEvent(clientX, clientY, frame) {
    const rect = canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    const asp = rect.width / Math.max(rect.height, 1);
    const { viewProj } = camera.getMatrices(asp);
    const ray = screenToWorldRay(cx, cy, rect.width, rect.height, viewProj);
    if (!ray) return null;
    if (camera.is3D) {
      return pickWorldPoint3D(ray, frame, appState.simInit, camera, appState, kernelProbe.depthMode3D, kernelProbe.fluidOnly);
    }
    if (Math.abs(ray.dir[2]) > 1e-12) {
      const t = -ray.origin[2] / ray.dir[2];
      return [ray.origin[0] + t * ray.dir[0], ray.origin[1] + t * ray.dir[1], 0];
    }
    return null;
  }

  function intersectEventWithPlane(clientX, clientY, planePoint, planeNormal) {
    const rect = canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    const asp = rect.width / Math.max(rect.height, 1);
    const { viewProj } = camera.getMatrices(asp);
    const ray = screenToWorldRay(cx, cy, rect.width, rect.height, viewProj);
    if (!ray) return null;
    const denom = ray.dir[0] * planeNormal[0] + ray.dir[1] * planeNormal[1] + ray.dir[2] * planeNormal[2];
    if (Math.abs(denom) < 1e-12) return null;
    const t =
      ((planePoint[0] - ray.origin[0]) * planeNormal[0] +
       (planePoint[1] - ray.origin[1]) * planeNormal[1] +
       (planePoint[2] - ray.origin[2]) * planeNormal[2]) / denom;
    if (!Number.isFinite(t)) return null;
    return [
      ray.origin[0] + t * ray.dir[0],
      ray.origin[1] + t * ray.dir[1],
      camera.is3D ? ray.origin[2] + t * ray.dir[2] : 0,
    ];
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("mousedown", (e) => {
    lastX = downX = e.clientX;
    lastY = downY = e.clientY;
    downButton = e.button;
    movedPx = 0;
    lineStartWorld = null;
    lineSnapRefWorld = null;

    // Interactive editing of existing measurement lines (points, midpoint '+' handles, segments)
    if (lineProbe.hasLine() && !e.shiftKey) {
      const hit = hitTestLineProbeFromEvent(e.clientX, e.clientY);
      const frame = getActiveFrame();
      if (hit && e.button === 2 && hit.type === "point") {
        // Right-click a control point to remove it (when line has > 2 points)
        if (lineProbe.removePoint(hit.lineId, hit.pointIndex, frame, appState.simInit)) {
          return;
        }
      }
      if (hit && e.button === 0) {
        if (hit.type === "card-resize") {
          const rect = canvas.getBoundingClientRect();
          dragMode = "line-probe-card-resize";
          lineProbe.startCardResize(hit.lineId, hit.edge, e.clientX - rect.left, e.clientY - rect.top);
          canvas.style.cursor =
            hit.edge === "n" || hit.edge === "s"
              ? "ns-resize"
              : hit.edge === "e" || hit.edge === "w"
                ? "ew-resize"
                : hit.edge === "nw" || hit.edge === "se"
                  ? "nwse-resize"
                  : "nesw-resize";
          return;
        }
        if (hit.type === "card") {
          const rect = canvas.getBoundingClientRect();
          dragMode = "line-probe-card";
          lineProbe.startCardDrag(hit.lineId, e.clientX - rect.left, e.clientY - rect.top);
          canvas.style.cursor = "grabbing";
          return;
        }
        if (hit.type === "point") {
          dragMode = "line-probe-edit";
          lineStartWorld = hit.worldPos;
          linePlaneNormal = computeDragPlaneNormal(hit.worldPos);
          const line = lineProbe.getLineById(hit.lineId);
          if (line && line.points.length >= 2) {
            const refIdx = hit.pointIndex > 0 ? hit.pointIndex - 1 : 1;
            lineSnapRefWorld = [...line.points[refIdx]];
          }
          lineProbe.startPointDrag(hit.lineId, hit.pointIndex, frame, appState.simInit);
          canvas.style.cursor = "grabbing";
          return;
        }
        if (hit.type === "midpoint") {
          dragMode = "line-probe-edit";
          lineStartWorld = hit.worldPos;
          linePlaneNormal = computeDragPlaneNormal(hit.worldPos);
          const line = lineProbe.getLineById(hit.lineId);
          if (line && line.points[hit.segIndex]) {
            lineSnapRefWorld = [...line.points[hit.segIndex]];
          }
          lineProbe.insertPoint(hit.lineId, hit.insertIndex, hit.worldPos, frame, appState.simInit, true);
          canvas.style.cursor = "grabbing";
          return;
        }
        if (hit.type === "segment") {
          dragMode = "line-probe-edit";
          lineStartWorld = hit.worldPos;
          linePlaneNormal = computeDragPlaneNormal(hit.worldPos);
          lineSnapRefWorld = [...hit.worldPos];
          lineProbe.startLineDrag(hit.lineId, hit.worldPos, frame, appState.simInit);
          canvas.style.cursor = "grabbing";
          return;
        }
      }
    }

    if (e.button === 0 && (e.shiftKey || canvas.classList.contains("draw-line"))) {
      dragMode = "line-probe";
      const frame = getActiveFrame();
      if (frame) {
        lineStartWorld = pickWorldFromEvent(e.clientX, e.clientY, frame);
        lineSnapRefWorld = lineStartWorld ? [...lineStartWorld] : null;
        linePlaneNormal = computeDragPlaneNormal(lineStartWorld);
      }
    } else if (!camera.is3D || e.button === 2 || e.button === 1) {
      dragMode = "pan";
    } else if (e.button === 0) {
      dragMode = "orbit";
    }
  });
  canvas.addEventListener("dblclick", (e) => {
    if (!lineProbe.hasLine()) return;
    const hit = hitTestLineProbeFromEvent(e.clientX, e.clientY);
    if (hit && (hit.type === "card" || hit.type === "card-resize")) {
      lineProbe.resetCardPosition(hit.lineId);
      return;
    }
    if (hit && (hit.type === "segment" || hit.type === "midpoint")) {
      const frame = getActiveFrame();
      lineProbe.insertPoint(hit.lineId, hit.insertIndex, hit.worldPos, frame, appState.simInit, false);
    }
  });
  canvas.addEventListener("mousemove", (e) => {
    if (dragMode) return;
    if (lineProbe.hasLine()) {
      const hit = hitTestLineProbeFromEvent(e.clientX, e.clientY);
      lineProbe.setHoverTarget(hit);
      if (hit) {
        canvas.style.cursor =
          hit.type === "card-resize"
            ? (hit.edge === "n" || hit.edge === "s"
                ? "ns-resize"
                : hit.edge === "e" || hit.edge === "w"
                  ? "ew-resize"
                  : hit.edge === "nw" || hit.edge === "se"
                    ? "nwse-resize"
                    : "nesw-resize")
            : hit.type === "point" || hit.type === "card"
              ? "grab"
              : hit.type === "midpoint"
                ? "copy"
                : "move";
      } else {
        canvas.style.cursor = "";
      }
    } else if (canvas.style.cursor) {
      canvas.style.cursor = "";
    }
    if (!kernelProbe.enabled) return;
    const rect = canvas.getBoundingClientRect();
    const frame = getActiveFrame();
    if (!frame) return;
    kernelProbe.handleMouseMove(
      e.clientX - rect.left,
      e.clientY - rect.top,
      rect.width,
      rect.height,
      camera,
      appState,
      frame
    );
  });
  canvas.addEventListener("mouseleave", () => {
    if (lineProbe.hoverTarget) lineProbe.setHoverTarget(null);
    if (!dragMode) canvas.style.cursor = "";
    if (kernelProbe.enabled) kernelProbe.clearHover();
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragMode) return;
    if ((dragMode === "orbit" || dragMode === "pan") && e.buttons === 0) {
      dragMode = null;
      return;
    }
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    movedPx += Math.hypot(dx, dy);
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === "line-probe") {
      if (movedPx >= 5 && lineStartWorld) {
        const frame = getActiveFrame();
        if (frame) {
          if (!lineProbe.dragging) {
            lineProbe.startDrag(lineStartWorld, frame, appState.simInit);
          }
          let endWorld = intersectEventWithPlane(e.clientX, e.clientY, lineStartWorld, linePlaneNormal);
          if (endWorld && e.altKey && lineSnapRefWorld) {
            endWorld = snapWorldPointToAngle(lineSnapRefWorld, endWorld, linePlaneNormal, 15);
          }
          if (endWorld) {
            lineProbe.updateDrag(endWorld, frame, appState.simInit);
          }
        }
      }
      return;
    }
    if (dragMode === "line-probe-card") {
      if (lineProbe.dragging) {
        const rect = canvas.getBoundingClientRect();
        lineProbe.updateCardDrag(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
      }
      return;
    }
    if (dragMode === "line-probe-card-resize") {
      if (lineProbe.dragging) {
        const rect = canvas.getBoundingClientRect();
        lineProbe.updateCardResize(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
      }
      return;
    }
    if (dragMode === "line-probe-edit") {
      if (lineStartWorld && lineProbe.dragging) {
        const frame = getActiveFrame();
        let nextWorld = intersectEventWithPlane(e.clientX, e.clientY, lineStartWorld, linePlaneNormal);
        if (nextWorld && e.altKey && lineSnapRefWorld) {
          nextWorld = snapWorldPointToAngle(lineSnapRefWorld, nextWorld, linePlaneNormal, 15);
        }
        if (nextWorld) {
          lineProbe.updateDrag(nextWorld, frame, appState.simInit);
        }
      }
      return;
    }
    if (dragMode === "orbit") {
      camera.orbit(dx, dy);
    } else {
      camera.pan(dx, dy, canvas.clientWidth, canvas.clientHeight);
    }
    window.sweepTools?.viewChanged?.();
    requestRender();
  });
  window.addEventListener("mouseup", (e) => {
    const prevMode = dragMode;
    const wasClick = dragMode !== null && downButton === 0 && movedPx < 5;
    dragMode = null;
    if ((prevMode === "line-probe" || prevMode === "line-probe-edit" || prevMode === "line-probe-card" || prevMode === "line-probe-card-resize") && lineProbe.dragging) {
      lineProbe.endDrag(getActiveFrame(), appState.simInit);
      lineStartWorld = null;
      lineSnapRefWorld = null;
      canvas.style.cursor = "";
      return;
    }
    lineStartWorld = null;
    lineSnapRefWorld = null;
    if (wasClick && (kernelProbe.enabled || e.shiftKey)) {
      const rect = canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      if (cx >= 0 && cy >= 0 && cx <= rect.width && cy <= rect.height) {
        const frame = getActiveFrame();
        if (frame) {
          let worldPos = kernelProbe.enabled && !window.sweepTools ? kernelProbe.hoverPos : null;
          if (!worldPos) {
            worldPos = pickWorldFromEvent(e.clientX, e.clientY, frame);
          }
          if (worldPos) kernelProbe.pinAt(worldPos, frame, appState.simInit);
        }
      }
    }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.zoom(e.deltaY);
    window.sweepTools?.viewChanged?.();
    requestRender();
  }, { passive: false });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if ($("btnRecordVideo").dataset.exporting) return;
    if (document.body.classList.contains("sweep-tile")) return;
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "Escape") {
      if (vtkhdfPlayer.modalOpen) {
        vtkhdfPlayer.closeModal();
        return;
      }
      if (lineProbe.hasLine()) {
        lineProbe.clear();
        return;
      }
    }
    if ((e.key === "Delete" || e.key === "Backspace") && lineProbe.hasLine()) {
      e.preventDefault();
      lineProbe.deleteSelectedLine();
      return;
    }
    if (e.code === "Space") {
      e.preventDefault();
      if (vtkhdfPlayer.active) vtkhdfPlayer.togglePlay();
      else if (appState.status === "running" || appState.status === "paused") toggleSimPause();
      else setLiveFollow(!appState.liveFollow);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (vtkhdfPlayer.active) { vtkhdfPlayer.pause(); vtkhdfPlayer.step(-1); }
      else { setLiveFollow(false); if (appState.currentFrameIdx > 0) displayFrame(appState.currentFrameIdx - 1); }
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (vtkhdfPlayer.active) { vtkhdfPlayer.pause(); vtkhdfPlayer.step(1); }
      else { setLiveFollow(false); if (appState.currentFrameIdx < appState.frames.length - 1) displayFrame(appState.currentFrameIdx + 1); }
    } else if (e.key === "k" || e.key === "K") {
      setProbeMode(!kernelProbe.enabled);
    } else if (e.key === "m" || e.key === "M") {
      measurementsPanel.toggleDrawer();
    } else if (e.key === "d" || e.key === "D") {
      forceDiagram.toggleDrawer();
    } else if (e.key === "f" || e.key === "F" || e.key === "r" || e.key === "R") {
      camera.fitBounds(appState.domainMin, appState.domainMax, appState.dimensions === 3, aspect(), getCurrentDx());
      requestRender();
    } else if (e.key === "w" || e.key === "W") {
      const modes = ["solid", "sdf", "ghost", "hidden"];
      const next = modes[(modes.indexOf(appState.wallMode) + 1) % modes.length];
      appState.wallMode = next;
      $("selWallMode").value = next;
      refreshWallSdf(getActiveFrame());
      requestRender();
    } else if (e.key === "g" || e.key === "G") {
      appState.showCells = !appState.showCells;
      $("chkShowCells").checked = appState.showCells;
      sendServerConfig();
      syncGridCellsForCurrentFrame();
      requestRender();
    } else if (e.key === "p" || e.key === "P") {
      $("btnScreenshot").click();
    }
  });

  // Sub-module UI bindings
  measurementsPanel.bindUI();
  vtkhdfPlayer.bindUI();
  compareController.bindUI(() => {
    vtkhdfPlayer.openModal("local", {
      title: "Compare with .vtkhdf Result File",
      subtitle: "Select a second .vtkhdf simulation (B) to compare side-by-side or with a swipe curtain against the active simulation (A).",
      onLoaded: (data) => {
        const fA = getActiveFrame();
        compareController.activateSession(data, fA ? fA.simTime : null);
      },
    });
  });

  // Resize observer so WebGPU viewport stays crisp on window or panel resize
  const ro = new ResizeObserver(() => requestRender());
  ro.observe(canvas);

  bindStudioUI();
}

// -----------------------------------------------------------------------------
// Visual Studio Features (Vector Arrows, Water+Foam, Pathlines, Turntable/Video, Histogram+Iso-Band)
// -----------------------------------------------------------------------------
const studioState = {
  lastFrameRef: null,
  lastFieldKey: "",
  trailLength: 24,
  maxTrails: 420,
  trailSamples: [], // array of { pid, history: [[x,y,z,spd], ...] }
  turntableActive: false,
  turntableSpeed: 0.45,
  turntableLastTs: 0,
  camAnim: null, // { startTs, dur, fromTheta, fromPhi, toTheta, toPhi }
  mediaRecorder: null,
  liveCapture: null,
  recStartTs: 0,
  recTimerId: null,
};

function clearPathlines() {
  studioState.trailSamples = [];
  studioState.lastFrameRef = null;
  if (renderer && renderer.ready) {
    renderer.uploadPathlines(new Float32Array(0));
  }
  requestRender();
}

function updatePathlinesForFrame(frame) {
  if (!appState.showPathlines || !frame || !frame.buffer || frame.nParticles <= 0) {
    if (renderer && renderer.pathlineVertexCount > 0 && !appState.showPathlines) {
      renderer.uploadPathlines(new Float32Array(0));
    }
    return;
  }
  const f32 = new Float32Array(frame.buffer);
  const u32 = new Uint32Array(frame.buffer);
  const n = frame.nParticles;
  const is3D = appState.dimensions === 3;

  // Initialize deterministic fluid particle sample indices
  if (studioState.trailSamples.length === 0) {
    const fluidIndices = [];
    for (let i = 0; i < n; i++) {
      if ((u32[i * 8 + 7] & 0xff) === 1) fluidIndices.push(i);
    }
    if (fluidIndices.length === 0) return;
    const step = Math.max(1, Math.floor(fluidIndices.length / studioState.maxTrails));
    for (let k = 0; k < fluidIndices.length && studioState.trailSamples.length < studioState.maxTrails; k += step) {
      studioState.trailSamples.push({ pid: fluidIndices[k], history: [] });
    }
  }

  const maxLen = studioState.trailLength;
  const z2d = 0.015 * Math.max(getCurrentDx(), 1e-4);
  let totalSegs = 0;

  for (let s = 0; s < studioState.trailSamples.length; s++) {
    const tr = studioState.trailSamples[s];
    if (tr.pid >= n) continue;
    const base = tr.pid * 8;
    if ((u32[base + 7] & 0xff) !== 1) continue;
    const px = f32[base + 0], py = f32[base + 1], pz = is3D ? f32[base + 2] : z2d;
    const spd = Math.hypot(f32[base + 4], f32[base + 5], is3D ? f32[base + 6] : 0);
    // Avoid huge jump across periodic boundaries
    if (tr.history.length > 0) {
      const prev = tr.history[tr.history.length - 1];
      const jump = Math.hypot(px - prev[0], py - prev[1], pz - prev[2]);
      const span = Math.hypot(
        appState.domainMax[0] - appState.domainMin[0],
        appState.domainMax[1] - appState.domainMin[1],
        is3D ? (appState.domainMax[2] - appState.domainMin[2]) : 0
      );
      if (jump > span * 0.25) {
        tr.history.length = 0;
      }
    }
    tr.history.push([px, py, pz, spd]);
    if (tr.history.length > maxLen) tr.history.shift();
    if (tr.history.length > 1) totalSegs += tr.history.length - 1;
  }

  if (totalSegs === 0) return;
  const verts = new Float32Array(totalSegs * 2 * 7);
  let ptr = 0;
  const minV = appState.minVal;
  const denom = Math.max(appState.maxVal - minV, 1e-6);

  for (let s = 0; s < studioState.trailSamples.length; s++) {
    const hist = studioState.trailSamples[s].history;
    const L = hist.length;
    if (L < 2) continue;
    for (let k = 0; k < L - 1; k++) {
      const a = hist[k], b = hist[k + 1];
      const alphaA = 0.08 + 0.85 * (k / (L - 1));
      const alphaB = 0.08 + 0.85 * ((k + 1) / (L - 1));
      const tA = Math.max(0, Math.min(1, (a[3] - minV) / denom));
      const tB = Math.max(0, Math.min(1, (b[3] - minV) / denom));
      // Cyan -> Gold -> White speed ribbon
      const rA = 0.15 + 0.85 * tA, gA = 0.72 + 0.24 * (1 - Math.abs(tA - 0.5)), bA = 1.0 - 0.55 * tA;
      const rB = 0.15 + 0.85 * tB, gB = 0.72 + 0.24 * (1 - Math.abs(tB - 0.5)), bB = 1.0 - 0.55 * tB;
      verts[ptr++] = a[0]; verts[ptr++] = a[1]; verts[ptr++] = a[2];
      verts[ptr++] = rA;   verts[ptr++] = gA;   verts[ptr++] = bA;   verts[ptr++] = alphaA;
      verts[ptr++] = b[0]; verts[ptr++] = b[1]; verts[ptr++] = b[2];
      verts[ptr++] = rB;   verts[ptr++] = gB;   verts[ptr++] = bB;   verts[ptr++] = alphaB;
    }
  }
  renderer.uploadPathlines(verts);
}

function updateFieldHistogram(frame) {
  const cvs = $("fieldHistogramCanvas");
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const W = cvs.width, H = cvs.height;
  ctx.clearRect(0, 0, W, H);
  const n = frame ? (frame.particleCount ?? frame.nParticles ?? 0) : 0;
  if (!frame || !frame.buffer || n <= 0) return;

  const bins = 32;
  const counts = new Uint32Array(bins);
  const f32 = new Float32Array(frame.buffer, SPHV_HEADER_BYTES, n * 8);
  const u32 = new Uint32Array(frame.buffer, SPHV_HEADER_BYTES, n * 8);
  const step = Math.max(1, Math.floor(n / 12000));
  const cf = appState.colorField;
  const is3D = appState.dimensions === 3;
  const c = appState.simInit ? appState.simInit.constants : null;
  const rho0 = c ? c.rho0 : 1000.0;
  const c0 = c ? c.c0 : 40.0;
  const gamma = c ? c.gamma : 7.0;
  const pBg = c ? c.backgroundPressure : 0.0;
  const minV = appState.minVal;
  const denom = Math.max(appState.maxVal - minV, 1e-12);
  const hasAcc = (frame.fieldMask & FIELD_ACCELERATION) !== 0;
  const hasDirectPressure = (frame.fieldMask & FIELD_DIRECT_PRESSURE) !== 0;
  const accOff = SPHV_HEADER_BYTES + n * PARTICLE_STRIDE + (frame.gridCellCount || 0) * GRID_CELL_STRIDE;
  const accF32 = (hasAcc && accOff + n * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, accOff, n)
    : null;
  const prsOff = accOff + (hasAcc ? n * 4 : 0);
  const prsF32 = (hasDirectPressure && prsOff + n * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, prsOff, n)
    : null;

  let maxCount = 1;
  for (let i = 0; i < n; i += step) {
    const base = i * 8;
    if ((u32[base + 7] & 0xff) !== 1) continue;
    let val = 0;
    if (cf === 0) val = Math.hypot(f32[base + 4], f32[base + 5], f32[base + 6]);
    else if (cf === 1) {
      if (prsF32) {
        val = prsF32[i];
      } else {
        const ratio = Math.max(f32[base + 3] / Math.max(rho0, 1e-6), 0.01);
        val = (c0 * c0 * rho0 / gamma) * (Math.pow(ratio, gamma) - 1.0) + pBg;
      }
    } else if (cf === 2) val = f32[base + 3];
    else if (cf === 3) val = f32[base + 4];
    else if (cf === 4) val = f32[base + 5];
    else if (cf === 5) val = f32[base + 6];
    else if (cf === 6) val = is3D ? f32[base + 2] : f32[base + 1];
    else if (cf === 9) val = accF32 ? accF32[i] : 0;
    const t = Math.max(0, Math.min(0.9999, (val - minV) / denom));
    const b = Math.floor(t * bins);
    counts[b]++;
    if (counts[b] > maxCount) maxCount = counts[b];
  }

  const isoOn = (appState.isoFilterMode || 0) > 0;
  const isoMin = appState.isoMin ?? 0;
  const isoMax = appState.isoMax ?? 1;
  const barW = W / bins;

  for (let b = 0; b < bins; b++) {
    const t = (b + 0.5) / bins;
    const frac = Math.sqrt(counts[b] / maxCount); // sqrt scale for readable tails
    const bh = Math.max(1, frac * (H - 6));
    const inBand = !isoOn || (t >= isoMin && t <= isoMax);
    const [r, g, bl] = sampleColormapJS(appState.colormapId, t);
    ctx.fillStyle = inBand
      ? `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(bl * 255)}, 0.92)`
      : `rgba(100, 116, 139, 0.25)`;
    ctx.fillRect(b * barW + 0.5, H - bh, Math.max(1, barW - 1.2), bh);
  }

  if (isoOn) {
    ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
    ctx.lineWidth = 1.5;
    const x0 = isoMin * W, x1 = isoMax * W;
    ctx.strokeRect(x0, 1, Math.max(2, x1 - x0), H - 2);
  }
}

function updateVisualStudioOnFrame(curFrame) {
  const fieldKey = `${appState.colorField}_${appState.colormapId}_${appState.minVal.toFixed(3)}_${appState.maxVal.toFixed(3)}_${appState.isoFilterMode}_${(appState.isoMin ?? 0).toFixed(2)}_${(appState.isoMax ?? 1).toFixed(2)}`;
  const frameChanged = curFrame !== studioState.lastFrameRef;
  if (frameChanged) {
    studioState.lastFrameRef = curFrame;
    updatePathlinesForFrame(curFrame);
  }
  if (frameChanged || fieldKey !== studioState.lastFieldKey) {
    studioState.lastFieldKey = fieldKey;
    updateFieldHistogram(curFrame);
  }
}

function startCameraPreset(preset) {
  if (!camera.is3D) return;
  const presets = {
    iso:   { theta: 0.72, phi: 0.48 },
    front: { theta: 0.0,  phi: 0.14 },
    side:  { theta: Math.PI * 0.5, phi: 0.16 },
    top:   { theta: 0.0,  phi: 1.48 },
  };
  const target = presets[preset];
  if (!target) return;
  studioState.camAnim = {
    startTs: performance.now(),
    dur: 420,
    fromTheta: camera.theta,
    fromPhi: camera.phi,
    toTheta: target.theta,
    toPhi: target.phi,
  };
  requestAnimationFrame(stepCameraStudioLoop);
}

function stepCameraStudioLoop(ts) {
  let keepGoing = false;
  if (studioState.camAnim) {
    const a = studioState.camAnim;
    const p = Math.min(1, (ts - a.startTs) / a.dur);
    const e = 1 - Math.pow(1 - p, 3);
    camera.theta = a.fromTheta + (a.toTheta - a.fromTheta) * e;
    camera.phi = a.fromPhi + (a.toPhi - a.fromPhi) * e;
    requestRender();
    if (p < 1) keepGoing = true;
    else studioState.camAnim = null;
  }
  if (studioState.turntableActive && camera.is3D) {
    const dt = studioState.turntableLastTs ? Math.min(0.1, (ts - studioState.turntableLastTs) / 1000) : 0.016;
    studioState.turntableLastTs = ts;
    camera.theta += studioState.turntableSpeed * dt;
    requestRender();
    keepGoing = true;
  } else {
    studioState.turntableLastTs = 0;
  }
  if (keepGoing) requestAnimationFrame(stepCameraStudioLoop);
}

function simulationView() {
  return {
    canvas: $("gpuCanvas"), overlay: $("overlayCanvas"),
    label: () => `${vtkhdfPlayer.session?.filename || appState.simInit?.simulationName || "SPH"}  ·  t = ${Number(getActiveFrame().simTime.toPrecision(6))} s`,
    renderNow() {
      if (!renderer.ready || appState.renderMode === "telemetry-only" || !getActiveFrame()) {
        throw Error("Load a simulation frame and enable WebGPU rendering first.");
      }
      renderTick(performance.now(), true);
    },
  };
}

async function saveCurrentSnap() {
  try {
    const name = appState.simInit?.simulationName || "sph_live";
    await saveSnap(createCapture([simulationView()], 1), `${name}_frame_${getActiveFrame()?.frameIndex || 0}`);
  } catch (err) {
    window.alert(err.message);
  }
}

async function saveReplay() {
  const player = vtkhdfPlayer;
  const original = player.currentIdx;
  const playing = player.playing;
  const capture = createCapture([simulationView()], 1);
  player.pause();
  const seek = async i => {
    if (!await player.seekFrame(i)) throw Error(`Could not load frame ${i + 1}.`);
    if (compareController.active && compareController.syncTime) {
      if (await compareController.pendingSync === false) throw Error("Could not load comparison frame.");
    }
  };
  await exportReplay({
    button: $("btnRecordVideo"), snap: $("btnScreenshot"), capture,
    name: appState.simInit?.simulationName || "sph", count: player.session.frameCount, seek,
    lock: active => { document.querySelector(".workspace").inert = active; },
    restore: async () => { await seek(original); if (playing) player.play(); },
  });
}

function toggleVideoRecording() {
  const btn = $("btnRecordVideo");
  if (btn?.dataset.exporting) return;
  const badge = $("recStatusBadge");
  if (studioState.mediaRecorder && studioState.mediaRecorder.state === "recording") {
    studioState.liveCapture = null;
    studioState.mediaRecorder.stop();
    if (studioState.recTimerId) { clearInterval(studioState.recTimerId); studioState.recTimerId = null; }
    if (btn) { btn.textContent = "Save Animation"; btn.classList.remove("active"); }
    if (badge) badge.textContent = "";
    return;
  }
  if (vtkhdfPlayer.active) {
    saveReplay().catch(err => window.alert(err.message));
    return;
  }
  const canvas = $("gpuCanvas");
  if (!canvas || typeof canvas.captureStream !== "function" || typeof MediaRecorder === "undefined") {
    showBanner("Video Recording Unavailable", "Your browser does not support canvas.captureStream() / MediaRecorder.");
    return;
  }
  if (!renderer.ready || appState.renderMode === "telemetry-only") {
    window.alert("Enable WebGPU rendering before recording.");
    return;
  }
  const capture = createCapture([simulationView()], 1);
  const stream = capture.canvas.captureStream(30);
  const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
    ? "video/webm;codecs=vp9"
    : "video/webm";
  let mr;
  try {
    mr = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 8_000_000 });
    mr.start(250);
  } catch (error) {
    stream.getTracks().forEach(track => track.stop());
    window.alert("Could not start live recording. " + error.message);
    return;
  }
  const chunks = [];
  mr.ondataavailable = (ev) => { if (ev.data && ev.data.size > 0) chunks.push(ev.data); };
  mr.onstop = () => {
    stream.getTracks().forEach(track => track.stop());
    if (studioState.mediaRecorder === mr) {
      studioState.liveCapture = studioState.mediaRecorder = null;
      clearInterval(studioState.recTimerId);
      studioState.recTimerId = null;
      if (badge) badge.textContent = "";
      if (btn) { btn.textContent = "Save Animation"; btn.classList.remove("active"); }
    }
    const blob = new Blob(chunks, { type: mime });
    if (!blob.size) return window.alert("No live frames were recorded.");
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const name = (appState.simInit && appState.simInit.simulationName) || "sph_render";
    a.download = `${name}_capture.webm`;
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };
  studioState.mediaRecorder = mr;
  studioState.recStartTs = performance.now();
  studioState.liveCapture = capture;
  requestRender();
  if (btn) { btn.textContent = "■ Stop Rec"; btn.classList.add("active"); }
  studioState.recTimerId = setInterval(() => {
    const sec = Math.floor((performance.now() - studioState.recStartTs) / 1000);
    const mm = String(Math.floor(sec / 60)).padStart(2, "0");
    const ss = String(sec % 60).padStart(2, "0");
    if (badge) badge.textContent = `REC ${mm}:${ss}`;
  }, 500);
}

function bindStudioUI() {
  // Defaults on appState
  appState.shadingMode = 0;
  appState.foamThreshold = 0.45;
  appState.showVectors = false;
  appState.vectorStride = 24;
  appState.vectorScale = 0.045;
  appState.vectorColorMode = 1;
  appState.showPathlines = false;
  appState.isoFilterMode = 0;
  appState.isoMin = 0.0;
  appState.isoMax = 1.0;

  const selShading = $("selShadingMode");
  const foamRow = $("foamThresholdRow");
  if (selShading) {
    selShading.addEventListener("change", (e) => {
      appState.shadingMode = Number(e.target.value) || 0;
      if (foamRow) foamRow.classList.toggle("hidden", appState.shadingMode !== 1);
      requestRender();
    });
  }
  const sldFoam = $("sldFoamThreshold");
  if (sldFoam) {
    sldFoam.addEventListener("input", (e) => {
      appState.foamThreshold = Number(e.target.value);
      const lbl = $("lblFoamThreshold");
      if (lbl) lbl.textContent = appState.foamThreshold.toFixed(2);
      requestRender();
    });
  }

  const chkVec = $("chkShowVectors");
  const vecBox = $("vectorControls");
  if (chkVec) {
    chkVec.addEventListener("change", (e) => {
      appState.showVectors = e.target.checked;
      if (vecBox) vecBox.classList.toggle("hidden", !appState.showVectors);
      requestRender();
    });
  }
  const selStride = $("selVectorStride");
  if (selStride) selStride.addEventListener("change", (e) => { appState.vectorStride = Number(e.target.value) || 24; requestRender(); });
  const sldVecScale = $("sldVectorScale");
  if (sldVecScale) {
    sldVecScale.addEventListener("input", (e) => {
      appState.vectorScale = Number(e.target.value);
      const lbl = $("lblVectorScale");
      if (lbl) lbl.textContent = appState.vectorScale.toFixed(3);
      requestRender();
    });
  }
  const selVecCol = $("selVectorColor");
  if (selVecCol) selVecCol.addEventListener("change", (e) => { appState.vectorColorMode = Number(e.target.value); requestRender(); });

  const chkPath = $("chkShowPathlines");
  const pathBox = $("pathlineControls");
  if (chkPath) {
    chkPath.addEventListener("change", (e) => {
      appState.showPathlines = e.target.checked;
      if (pathBox) pathBox.classList.toggle("hidden", !appState.showPathlines);
      if (!appState.showPathlines) clearPathlines();
      else { updatePathlinesForFrame(getActiveFrame()); requestRender(); }
    });
  }
  const sldTrail = $("sldTrailLength");
  if (sldTrail) {
    sldTrail.addEventListener("input", (e) => {
      studioState.trailLength = Number(e.target.value) || 24;
      const lbl = $("lblTrailLength");
      if (lbl) lbl.textContent = `${studioState.trailLength} frames`;
    });
  }
  const btnClrTrail = $("btnClearTrails");
  if (btnClrTrail) btnClrTrail.addEventListener("click", clearPathlines);

  const selIso = $("selIsoFilter");
  const sldIsoMin = $("sldIsoMin");
  const sldIsoMax = $("sldIsoMax");
  const syncIso = () => {
    let mn = sldIsoMin ? Number(sldIsoMin.value) : 0;
    let mx = sldIsoMax ? Number(sldIsoMax.value) : 1;
    if (mn > mx) { const tmp = mn; mn = mx; mx = tmp; }
    appState.isoMin = mn;
    appState.isoMax = mx;
    const lbl = $("lblIsoRange");
    if (lbl) lbl.textContent = `${Math.round(mn * 100)}%–${Math.round(mx * 100)}%`;
    studioState.lastFieldKey = "";
    requestRender();
  };
  if (selIso) selIso.addEventListener("change", (e) => { appState.isoFilterMode = Number(e.target.value) || 0; syncIso(); });
  if (sldIsoMin) sldIsoMin.addEventListener("input", syncIso);
  if (sldIsoMax) sldIsoMax.addEventListener("input", syncIso);

  const chkTurn = $("chkTurntable");
  if (chkTurn) {
    chkTurn.addEventListener("change", (e) => {
      studioState.turntableActive = e.target.checked;
      if (studioState.turntableActive) requestAnimationFrame(stepCameraStudioLoop);
    });
  }
  const sldTurn = $("sldTurntableSpeed");
  if (sldTurn) {
    sldTurn.addEventListener("input", (e) => {
      studioState.turntableSpeed = Number(e.target.value);
      const lbl = $("lblTurntableSpeed");
      if (lbl) lbl.textContent = `${studioState.turntableSpeed.toFixed(2)} rad/s`;
    });
  }
  if ($("btnStudioCamIso"))   $("btnStudioCamIso").addEventListener("click", () => startCameraPreset("iso"));
  if ($("btnStudioCamFront")) $("btnStudioCamFront").addEventListener("click", () => startCameraPreset("front"));
  if ($("btnStudioCamSide"))  $("btnStudioCamSide").addEventListener("click", () => startCameraPreset("side"));
  if ($("btnStudioCamTop"))   $("btnStudioCamTop").addEventListener("click", () => startCameraPreset("top"));
  if ($("btnRecordVideo")) $("btnRecordVideo").addEventListener("click", toggleVideoRecording);

  // Expose studio controls on debug hook
  window.__sphStudio = { studioState, startCameraPreset, toggleVideoRecording, clearPathlines, updateFieldHistogram };
}

// -----------------------------------------------------------------------------
// Bootstrap
// -----------------------------------------------------------------------------
async function switchRenderGPU() {
  const select = $("selPowerPref");
  const previous = renderer;
  const preference = select.value;
  select.disabled = true;
  $("adapterName").textContent = "Switching…";
  // Every bind group, texture and cached frame belongs to its original device.
  const next = new WebGPURenderer(previous.canvas, previous.onAdapterReady, previous.onError);
  next.shaderCode = previous.shaderCode;
  next.sampleCount = previous.sampleCount;
  try {
    if (!await next.init(preference)) return;
    next.gpuCacheEnabled = previous.gpuCacheEnabled;
    next.gpuCacheMaxBytes = previous.gpuCacheMaxBytes;
    next.vtkGpuMaxBytes = previous.vtkGpuMaxBytes;
    vtkhdfPlayer.clearGpuPreload();
    renderer = next;
    previous.device?.destroy();
    if (window.__sphLiveApp) window.__sphLiveApp.renderer = next;
    appState.powerPreference = preference;
    saveRenderPreference(preference);
    const frame = getActiveFrame();
    if (frame?.gpuResident) await vtkhdfPlayer.seekFrame(vtkhdfPlayer.currentIdx);
    else if (frame) {
      next.uploadFrame(frame);
      refreshWallSdf(frame);
      syncGridCellsForCurrentFrame(frame);
    }
    if (compareController.active && compareController.currentFrame)
      compareController.onFrameBReady(compareController.currentFrame);
    requestRender(true);
  } catch (error) {
    showBanner("Rendering GPU switch failed", error.message);
  } finally {
    if (renderer === previous) {
      next.device?.destroy();
      select.value = appState.powerPreference;
      $("adapterName").textContent = previous.adapterLabel || "Unavailable";
    }
    select.disabled = false;
  }
}

async function main() {
  const query = new URLSearchParams(location.search);
  if (query.has("tile")) document.body.classList.add("sweep-tile");
  bindUI();
  drawColorbar();
  showBanner("Initializing WebGPU…", "Requesting graphics adapter and connecting to SPHExampleGPU live server.");
  const select = $("selPowerPref");
  select.value = appState.powerPreference;
  select.disabled = true;
  try {
    await renderer.init(appState.powerPreference);
  } catch (error) {
    renderer.onError("WebGPU initialization failed", error.message);
  } finally {
    select.disabled = false;
  }
  const initialVtkSession = query.get("vtkhdf");
  if (query.has("retained") && initialVtkSession) {
    vtkhdfPlayer.retainedId = initialVtkSession;
  } else {
    connectWebSocket();
  }
  if (initialVtkSession) {
    await vtkhdfPlayer.attachSessionById(initialVtkSession);
  }
  // Expose lightweight debug hook for automated browser checks
  window.__sphLiveApp = { appState, renderer, camera, requestRender, kernelProbe, lineProbe, measurementsPanel, vtkhdfPlayer };
  return vtkhdfPlayer;
}

window.viewerReady = main();
