// Physical SPH Kernel Mouse Probe
// Exact WendlandC2 & CubicSpline kernels matching gpu_version/src/SPHKernels.jl,
// Shepard-normalized interpolation matching gpu_version/src/SPHMeasurements.jl,
// typed-array SpatialHashGrid with periodic image wrapping, 2D/3D unprojection &
// 3D Amanatides-Woo DDA ray-particle picking, support-radius reticles & pinned probes.

export const SPHV_HEADER_BYTES = 96;

// -----------------------------------------------------------------------------
// 4x4 Column-Major Matrix Inversion & Projection / Unprojection Helpers
// -----------------------------------------------------------------------------
export function mat4Invert(m) {
  const m00 = m[0],  m01 = m[1],  m02 = m[2],  m03 = m[3];
  const m10 = m[4],  m11 = m[5],  m12 = m[6],  m13 = m[7];
  const m20 = m[8],  m21 = m[9],  m22 = m[10], m23 = m[11];
  const m30 = m[12], m31 = m[13], m32 = m[14], m33 = m[15];

  const b00 = m00 * m11 - m01 * m10;
  const b01 = m00 * m12 - m02 * m10;
  const b02 = m00 * m13 - m03 * m10;
  const b03 = m01 * m12 - m02 * m11;
  const b04 = m01 * m13 - m03 * m11;
  const b05 = m02 * m13 - m03 * m12;
  const b06 = m20 * m31 - m21 * m30;
  const b07 = m20 * m32 - m22 * m30;
  const b08 = m20 * m33 - m23 * m30;
  const b09 = m21 * m32 - m22 * m31;
  const b10 = m21 * m33 - m23 * m31;
  const b11 = m22 * m33 - m23 * m32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-24) return null;
  det = 1.0 / det;

  const out = new Float64Array(16);
  out[0]  = (m11 * b11 - m12 * b10 + m13 * b09) * det;
  out[1]  = (m02 * b10 - m01 * b11 - m03 * b09) * det;
  out[2]  = (m31 * b05 - m32 * b04 + m33 * b03) * det;
  out[3]  = (m22 * b04 - m21 * b05 - m23 * b03) * det;
  out[4]  = (m12 * b08 - m10 * b11 - m13 * b07) * det;
  out[5]  = (m00 * b11 - m02 * b08 + m03 * b07) * det;
  out[6]  = (m32 * b02 - m30 * b05 - m33 * b01) * det;
  out[7]  = (m20 * b05 - m22 * b02 + m23 * b01) * det;
  out[8]  = (m10 * b10 - m11 * b08 + m13 * b06) * det;
  out[9]  = (m01 * b08 - m00 * b10 - m03 * b06) * det;
  out[10] = (m30 * b04 - m31 * b02 + m33 * b00) * det;
  out[11] = (m21 * b02 - m20 * b04 - m23 * b00) * det;
  out[12] = (m11 * b07 - m10 * b09 - m12 * b06) * det;
  out[13] = (m00 * b09 - m01 * b07 + m02 * b06) * det;
  out[14] = (m31 * b01 - m30 * b03 - m32 * b00) * det;
  out[15] = (m20 * b03 - m21 * b01 + m22 * b00) * det;
  return out;
}

function unprojectPoint(nx, ny, nz, invVP) {
  const x = invVP[0] * nx + invVP[4] * ny + invVP[8]  * nz + invVP[12];
  const y = invVP[1] * nx + invVP[5] * ny + invVP[9]  * nz + invVP[13];
  const z = invVP[2] * nx + invVP[6] * ny + invVP[10] * nz + invVP[14];
  const w = invVP[3] * nx + invVP[7] * ny + invVP[11] * nz + invVP[15];
  const invW = Math.abs(w) > 1e-20 ? 1.0 / w : 1.0;
  return [x * invW, y * invW, z * invW];
}

export function screenToWorldRay(cssX, cssY, width, height, viewProj) {
  if (width <= 0 || height <= 0) return null;
  const inv = mat4Invert(viewProj);
  if (!inv) return null;
  const nx = (2.0 * cssX) / width - 1.0;
  const ny = 1.0 - (2.0 * cssY) / height;
  // WebGPU clip-space Z is in [0, 1]
  const pNear = unprojectPoint(nx, ny, 0.0, inv);
  const pFar = unprojectPoint(nx, ny, 1.0, inv);
  let dx = pFar[0] - pNear[0];
  let dy = pFar[1] - pNear[1];
  let dz = pFar[2] - pNear[2];
  const len = Math.hypot(dx, dy, dz);
  if (!(len > 1e-20)) return null;
  dx /= len; dy /= len; dz /= len;
  return { origin: pNear, dir: [dx, dy, dz], pNear, pFar };
}

export function projectWorldToScreen(worldPos, viewProj, width, height) {
  const wx = worldPos[0] || 0;
  const wy = worldPos[1] || 0;
  const wz = worldPos[2] || 0;
  const cx = viewProj[0] * wx + viewProj[4] * wy + viewProj[8]  * wz + viewProj[12];
  const cy = viewProj[1] * wx + viewProj[5] * wy + viewProj[9]  * wz + viewProj[13];
  const cz = viewProj[2] * wx + viewProj[6] * wy + viewProj[10] * wz + viewProj[14];
  const cw = viewProj[3] * wx + viewProj[7] * wy + viewProj[11] * wz + viewProj[15];
  if (!(cw > 1e-12)) return { x: -1e9, y: -1e9, z: -1, visible: false };
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  const x = (ndcX * 0.5 + 0.5) * width;
  const y = (0.5 - ndcY * 0.5) * height;
  const visible = ndcZ >= 0 && ndcZ <= 1 && ndcX >= -1.15 && ndcX <= 1.15 && ndcY >= -1.15 && ndcY <= 1.15;
  return { x, y, z: ndcZ, visible };
}

// -----------------------------------------------------------------------------
// SPH Kernel Parameter Resolution & Exact Kernel Evaluation
// -----------------------------------------------------------------------------
export function resolveKernelParams(simInit, dimensions = 3, supportScale = 1.0) {
  const D = dimensions === 2 ? 2 : 3;
  const c = (simInit && simInit.constants) || {};
  const m = (simInit && simInit.models) || {};

  const rawKernel = String(c.kernelType || m.kernel || "WendlandC2");
  const kernelType = /cubic/i.test(rawKernel) ? "CubicSpline" : "WendlandC2";

  const dx = Number.isFinite(c.dx) && c.dx > 0 ? c.dx : 0.02;
  const k = Number.isFinite(c.k) && c.k > 0 ? c.k : 2.0;
  const baseH = Number.isFinite(c.h) && c.h > 0 ? c.h : 1.3 * Math.sqrt(D) * dx;
  const scale = Number.isFinite(supportScale) && supportScale > 0 ? supportScale : 1.0;
  const h = baseH * scale;
  const H = (Number.isFinite(c.H) && c.H > 0 ? c.H : k * baseH) * scale;

  let alphaD;
  if (scale === 1.0 && Number.isFinite(c.alphaD) && c.alphaD > 0) {
    alphaD = c.alphaD;
  } else if (kernelType === "CubicSpline") {
    alphaD = D === 2 ? 10.0 / (7.0 * Math.PI * h * h) : 1.0 / (Math.PI * h * h * h);
  } else {
    alphaD = D === 2 ? 7.0 / (4.0 * Math.PI * h * h) : 21.0 / (16.0 * Math.PI * h * h * h);
  }

  const eta2 =
    scale === 1.0 && Number.isFinite(c.eta2) && c.eta2 >= 0
      ? c.eta2
      : (0.01 * h) * (0.01 * h);

  const rho0 = Number.isFinite(c.rho0) && c.rho0 > 0 ? c.rho0 : 1000.0;
  const c0 = Number.isFinite(c.c0) && c.c0 > 0 ? c.c0 : 40.0;
  const gamma = Number.isFinite(c.gamma) && c.gamma > 0 ? c.gamma : 7.0;
  const pBg = Number.isFinite(c.backgroundPressure) ? c.backgroundPressure : 0.0;
  const m0 = Number.isFinite(c.m0) && c.m0 > 0 ? c.m0 : rho0 * Math.pow(dx, D);
  const clonedWallP = Boolean(m.clonedPressureBoundary);

  return {
    D,
    kernelType,
    dx,
    k,
    h,
    hInv: 1.0 / h,
    H,
    H2: H * H,
    alphaD,
    alphaDGrad: alphaD * 0.625 / (h * h), // (5/8) * alphaD / h^2
    eta2,
    rho0,
    c0,
    gamma,
    pBg,
    m0,
    clonedWallP,
  };
}

/**
 * Exact SPH kernel value W(q) and radial gradient factor (1/r)(dW/dr)
 * matching gpu_version/src/SPHKernels.jl:
 *   grad_{x_q} W(x_q - x_j) = gradFactor * (x_q - x_j)
 */
export function evaluateKernel(kp, r) {
  if (!(r >= 0) || r > kp.H) return { W: 0, gradFactor: 0 };
  const q = r * kp.hInv;
  if (kp.kernelType === "CubicSpline") {
    if (q <= 1.0) {
      const q2 = q * q;
      const W = kp.alphaD * (1.0 + (-1.5 + 0.75 * q) * q2);
      const dWdq = kp.alphaD * q * (-3.0 + 2.25 * q);
      const gradFactor = (dWdq * kp.hInv) / (r + kp.eta2);
      return { W, gradFactor };
    }
    if (q <= 2.0) {
      const q2 = 2.0 - q;
      const q2Sq = q2 * q2;
      const W = kp.alphaD * 0.25 * q2Sq * q2;
      const dWdq = kp.alphaD * (-0.75) * q2Sq;
      const gradFactor = (dWdq * kp.hInv) / (r + kp.eta2);
      return { W, gradFactor };
    }
    return { W: 0, gradFactor: 0 };
  }
  // WendlandC2 (default)
  if (q > 2.0) return { W: 0, gradFactor: 0 };
  const s = 1.0 - 0.5 * q;
  const s2 = s * s;
  const W = kp.alphaD * s2 * s2 * (2.0 * q + 1.0);
  const qm2 = q - 2.0;
  const gradFactor = kp.alphaDGrad * (qm2 * qm2 * qm2);
  return { W, gradFactor };
}

export function computeParticlePressure(rho, ptype, kp) {
  const rho0 = Math.max(kp.rho0, 1e-6);
  const isPb = ptype === 2 || ptype === 3 || ptype === 4;
  if (kp.clonedWallP && isPb) {
    return kp.c0 * kp.c0 * (rho - rho0) + kp.pBg;
  }
  const ratio = Math.max(rho / rho0, 0.01);
  return ((kp.c0 * kp.c0 * rho0) / kp.gamma) * (Math.pow(ratio, kp.gamma) - 1.0) + kp.pBg;
}

// -----------------------------------------------------------------------------
// Periodic Boundary Descriptor & Position Wrapping (matches PeriodicBoundaries.jl)
// -----------------------------------------------------------------------------
export function parsePeriodicity(raw, D) {
  if (!raw || typeof raw !== "object") return null;
  if (raw.kind === "axis") {
    const axis = Math.max(0, Math.min(D - 1, (raw.axis || 1) - 1));
    const lo = Number(raw.min);
    const hi = Number(raw.max);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return null;
    const L = hi - lo;
    const tr = [0, 0, 0];
    if (Array.isArray(raw.shift)) {
      for (let d = 0; d < D; d++) {
        const sv = Number(raw.shift[d]);
        tr[d] = Number.isFinite(sv) ? sv : 0;
      }
    }
    // Support both pure transverse shift (shift[axis] == 0) and full translation vector (shift[axis] == -L)
    if (Math.abs(tr[axis]) < 1e-12) {
      tr[axis] = -L;
    }
    return { kind: "axis", axis, min: lo, max: hi, length: L, translation: tr };
  }
  if (raw.kind === "box") {
    if (!Array.isArray(raw.min) || !Array.isArray(raw.max)) return null;
    const min = [0, 0, 0];
    const max = [0, 0, 0];
    const lengths = [0, 0, 0];
    const axes = Array.isArray(raw.axes)
      ? raw.axes.map((a) => Number(a) - 1).filter((a) => a >= 0 && a < D)
      : (D === 2 ? [0, 1] : [0, 1, 2]);
    if (axes.length === 0) return null;
    for (let d = 0; d < D; d++) {
      min[d] = Number(raw.min[d]) || 0;
      max[d] = Number(raw.max[d]) || 0;
      const L = Array.isArray(raw.lengths) && Number.isFinite(Number(raw.lengths[d]))
        ? Number(raw.lengths[d])
        : (max[d] - min[d]);
      lengths[d] = L;
    }
    for (const ax of axes) {
      if (!(lengths[ax] > 0)) return null;
    }
    return { kind: "box", axes, min, max, lengths };
  }
  return null;
}

export function wrapPeriodicPos(pos, per, D) {
  const x = pos[0] || 0;
  const y = pos[1] || 0;
  const z = D === 3 ? (pos[2] || 0) : 0;
  if (!per) return [x, y, z];
  if (per.kind === "axis") {
    const res = [x, y, z];
    const val = res[per.axis];
    if (!Number.isFinite(val) || (val >= per.min && val < per.max)) return res;
    const crossings = Math.floor((val - per.min) / per.length);
    res[0] += crossings * per.translation[0];
    res[1] += crossings * per.translation[1];
    if (D === 3) res[2] += crossings * per.translation[2];
    let axial = per.min + ((((val - per.min) % per.length) + per.length) % per.length);
    if (axial >= per.max) axial = per.max - 1e-12;
    res[per.axis] = axial;
    return res;
  }
  if (per.kind === "box") {
    const res = [x, y, z];
    for (const ax of per.axes) {
      const val = res[ax];
      const lo = per.min[ax];
      const hi = per.max[ax];
      const L = per.lengths[ax];
      if (!Number.isFinite(val) || (val >= lo && val < hi)) continue;
      let axial = lo + ((((val - lo) % L) + L) % L);
      if (axial >= hi) axial = hi - 1e-12;
      res[ax] = axial;
    }
    return res;
  }
  return [x, y, z];
}

function getQueryPeriodicImages(qWrapped, per, H, D) {
  if (!per) return [qWrapped];
  if (per.kind === "axis") {
    const imgs = [qWrapped];
    const val = qWrapped[per.axis];
    const tr = per.translation;
    if (val - per.min <= H) {
      imgs.push([qWrapped[0] - tr[0], qWrapped[1] - tr[1], D === 3 ? qWrapped[2] - tr[2] : 0]);
    }
    if (per.max - val <= H) {
      imgs.push([qWrapped[0] + tr[0], qWrapped[1] + tr[1], D === 3 ? qWrapped[2] + tr[2] : 0]);
    }
    return imgs;
  }
  if (per.kind === "box") {
    let imgs = [qWrapped];
    for (const ax of per.axes) {
      const val = qWrapped[ax];
      const lo = per.min[ax];
      const hi = per.max[ax];
      const L = per.lengths[ax];
      const shifts = [0];
      if (val - lo <= H) shifts.push(L);
      if (hi - val <= H) shifts.push(-L);
      if (shifts.length === 1) continue;
      const next = [];
      for (const base of imgs) {
        for (const s of shifts) {
          if (s === 0) {
            next.push(base);
          } else {
            const copy = [base[0], base[1], base[2]];
            copy[ax] += s;
            next.push(copy);
          }
        }
      }
      imgs = next;
    }
    return imgs;
  }
  return [qWrapped];
}

// -----------------------------------------------------------------------------
// Fast Typed-Array Linked-List Spatial Hash Grid (Zero GC per query)
// -----------------------------------------------------------------------------
function nextPow2(n) {
  let p = 1024;
  while (p < n && p < (1 << 20)) p <<= 1;
  return p;
}

export class SpatialHashGrid {
  constructor(frame, cellSize, periodicity = null) {
    this.D = frame.dimensions === 2 ? 2 : 3;
    this.count = frame.particleCount || 0;
    this.cellSize = Math.max(cellSize, 1e-9);
    this.invCell = 1.0 / this.cellSize;
    this.periodicity = periodicity;

    this.f32 = new Float32Array(frame.buffer, SPHV_HEADER_BYTES, this.count * 8);
    this.u32 = new Uint32Array(frame.buffer, SPHV_HEADER_BYTES, this.count * 8);

    // Only allocate wrapped positions when periodicity is active
    this.wrappedPos = periodicity ? new Float64Array(this.count * 3) : null;

    const tableSize = nextPow2(Math.max(this.count * 2, 1024));
    this.mask = tableSize - 1;
    this.head = new Int32Array(tableSize);
    this.head.fill(-1);
    this.next = new Int32Array(this.count);

    const inv = this.invCell;
    const f32 = this.f32;
    const head = this.head;
    const next = this.next;
    const D = this.D;

    if (periodicity) {
      const wp = this.wrappedPos;
      for (let i = 0; i < this.count; i++) {
        const b = i * 8;
        const p = wrapPeriodicPos([f32[b], f32[b + 1], D === 3 ? f32[b + 2] : 0], periodicity, D);
        wp[i * 3] = p[0];
        wp[i * 3 + 1] = p[1];
        wp[i * 3 + 2] = p[2];
        const cx = Math.floor(p[0] * inv);
        const cy = Math.floor(p[1] * inv);
        const cz = D === 3 ? Math.floor(p[2] * inv) : 0;
        const h = this.hashCell(cx, cy, cz);
        next[i] = head[h];
        head[h] = i;
      }
    } else {
      for (let i = 0; i < this.count; i++) {
        const b = i * 8;
        const cx = Math.floor(f32[b] * inv);
        const cy = Math.floor(f32[b + 1] * inv);
        const cz = D === 3 ? Math.floor(f32[b + 2] * inv) : 0;
        const h = this.hashCell(cx, cy, cz);
        next[i] = head[h];
        head[h] = i;
      }
    }
  }

  hashCell(cx, cy, cz) {
    let h = (Math.imul(cx, 73856093) + Math.imul(cy, 19349663) + Math.imul(cz, 83492791)) | 0;
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
    h = h ^ (h >>> 16);
    return h & this.mask;
  }

  getPosX(i) { return this.wrappedPos ? this.wrappedPos[i * 3] : this.f32[i * 8]; }
  getPosY(i) { return this.wrappedPos ? this.wrappedPos[i * 3 + 1] : this.f32[i * 8 + 1]; }
  getPosZ(i) { return this.D === 3 ? (this.wrappedPos ? this.wrappedPos[i * 3 + 2] : this.f32[i * 8 + 2]) : 0; }
}

export function getOrBuildSpatialGrid(frame, cellSize, periodicity = null) {
  if (!frame || !frame.buffer) return null;
  const pKey = periodicity
    ? (periodicity.kind === "axis"
      ? `a:${periodicity.axis}:${periodicity.min}:${periodicity.max}`
      : `b:${periodicity.min.join(",")}:${periodicity.max.join(",")}`)
    : "none";
  const key = `${cellSize.toPrecision(8)}|${pKey}`;
  if (frame._spatialGrid && frame._spatialGridKey === key) {
    return frame._spatialGrid;
  }
  const grid = new SpatialHashGrid(frame, cellSize, periodicity);
  frame._spatialGrid = grid;
  frame._spatialGridKey = key;
  return grid;
}

// -----------------------------------------------------------------------------
// Physical SPH Kernel Probe Evaluation
// -----------------------------------------------------------------------------
export function evaluateKernelProbe(frame, simInit, queryPos, options = {}) {
  if (!frame || !frame.particleCount) return null;
  const D = frame.dimensions === 2 ? 2 : 3;
  const fluidOnly = options.fluidOnly !== undefined ? Boolean(options.fluidOnly) : true;
  const supportScale = options.supportScale !== undefined ? Number(options.supportScale) : 1.0;

  const kp = resolveKernelParams(simInit, D, supportScale);
  const per = parsePeriodicity(simInit && simInit.periodicity, D);
  const grid = getOrBuildSpatialGrid(frame, kp.H, per);
  if (!grid) return null;

  const qRaw = [queryPos[0] || 0, queryPos[1] || 0, D === 3 ? (queryPos[2] || 0) : 0];
  const qWrapped = wrapPeriodicPos(qRaw, per, D);
  const queryImages = getQueryPeriodicImages(qWrapped, per, kp.H, D);

  const f32 = grid.f32;
  const u32 = grid.u32;
  const head = grid.head;
  const next = grid.next;
  const invCell = grid.invCell;
  const H2 = kp.H2;
  const m0 = kp.m0;
  const zRange = D === 3 ? 1 : 0;

  const hasAcc = (frame.fieldMask & 64) !== 0;
  const hasDirectPressure = (frame.fieldMask & 128) !== 0;
  const prsOffset = SPHV_HEADER_BYTES + grid.count * 32 + (frame.gridCellCount || 0) * 16 + (hasAcc ? grid.count * 4 : 0);
  const prsF32 = (hasDirectPressure && frame.buffer && prsOffset + grid.count * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, prsOffset, grid.count)
    : null;

  let weightSum = 0.0;
  let shepardSum = 0.0;
  let rawDensity = 0.0;
  let pSum = 0.0;
  let rhoSum = 0.0;
  let vxSum = 0.0;
  let vySum = 0.0;
  let vzSum = 0.0;

  // Single-pass reference-velocity shifted accumulators for exact float64 gradients
  let hasRefVel = false;
  let vxRef = 0.0, vyRef = 0.0, vzRef = 0.0;
  let sumGradX = 0.0, sumGradY = 0.0, sumGradZ = 0.0;
  let sumDvDotG = 0.0;
  let sumGcrossDvX = 0.0, sumGcrossDvY = 0.0, sumGcrossDvZ = 0.0;

  let neighborCount = 0;
  let minDist2 = Infinity;

  const seenBuckets = new Int32Array(27);

  for (let imgIdx = 0; imgIdx < queryImages.length; imgIdx++) {
    const qi = queryImages[imgIdx];
    const qx = qi[0], qy = qi[1], qz = qi[2];
    const baseCx = Math.floor(qx * invCell);
    const baseCy = Math.floor(qy * invCell);
    const baseCz = D === 3 ? Math.floor(qz * invCell) : 0;
    let seenCount = 0;

    for (let dz = -zRange; dz <= zRange; dz++) {
      const cz = baseCz + dz;
      for (let dy = -1; dy <= 1; dy++) {
        const cy = baseCy + dy;
        for (let dxC = -1; dxC <= 1; dxC++) {
          const cx = baseCx + dxC;
          const bucket = grid.hashCell(cx, cy, cz);
          let dup = false;
          for (let s = 0; s < seenCount; s++) {
            if (seenBuckets[s] === bucket) { dup = true; break; }
          }
          if (dup) continue;
          seenBuckets[seenCount++] = bucket;
          let idx = head[bucket];
          while (idx !== -1) {
            const b = idx * 8;
            const ptype = u32[b + 7] & 0xff;
            if (!fluidOnly || ptype === 1) {
              const px = grid.getPosX(idx);
              const py = grid.getPosY(idx);
              const pz = grid.getPosZ(idx);
              const rx = qx - px;
              const ry = qy - py;
              const rz = D === 3 ? (qz - pz) : 0.0;
              const r2 = rx * rx + ry * ry + rz * rz;
              if (r2 <= H2) {
                const r = Math.sqrt(r2);
                const { W, gradFactor } = evaluateKernel(kp, r);
                if (W > 0.0 || gradFactor !== 0.0) {
                  const rho = f32[b + 3];
                  if (Number.isFinite(rho) && rho > 1e-6) {
                    const invRho = 1.0 / rho;
                    const w = W * invRho;
                    const vol = m0 * invRho;
                    const pVal = prsF32 ? prsF32[idx] : computeParticlePressure(rho, ptype, kp);
                    const vx = f32[b + 4];
                    const vy = f32[b + 5];
                    const vz = D === 3 ? f32[b + 6] : 0.0;

                    if (!hasRefVel) {
                      hasRefVel = true;
                      vxRef = vx; vyRef = vy; vzRef = vz;
                    }

                    weightSum += w;
                    shepardSum += vol * W;
                    rawDensity += m0 * W;
                    pSum += w * pVal;
                    rhoSum += W; // w * rho == W
                    vxSum += w * vx;
                    vySum += w * vy;
                    vzSum += w * vz;

                    const gx = gradFactor * rx;
                    const gy = gradFactor * ry;
                    const gz = D === 3 ? gradFactor * rz : 0.0;
                    const vgx = vol * gx;
                    const vgy = vol * gy;
                    const vgz = vol * gz;

                    const dvx = vx - vxRef;
                    const dvy = vy - vyRef;
                    const dvz = vz - vzRef;

                    sumGradX += vgx;
                    sumGradY += vgy;
                    sumGradZ += vgz;
                    sumDvDotG += dvx * vgx + dvy * vgy + dvz * vgz;

                    sumGcrossDvX += vgy * dvz - vgz * dvy;
                    sumGcrossDvY += vgz * dvx - vgx * dvz;
                    sumGcrossDvZ += vgx * dvy - vgy * dvx;

                    neighborCount++;
                    if (r2 < minDist2) minDist2 = r2;
                  }
                }
              }
            }
            idx = next[idx];
          }
        }
      }
    }
  }

  let pressure = NaN;
  let density = NaN;
  let velocity = [NaN, NaN, NaN];
  let speed = NaN;
  let divergence = NaN;
  let vorticityVec = [NaN, NaN, NaN];
  let vorticity = NaN;

  if (weightSum > 0.0 && neighborCount > 0) {
    pressure = pSum / weightSum;
    density = rhoSum / weightSum;
    const vxQ = vxSum / weightSum;
    const vyQ = vySum / weightSum;
    const vzQ = D === 3 ? vzSum / weightSum : 0.0;
    velocity = [vxQ, vyQ, vzQ];
    speed = Math.hypot(vxQ, vyQ, vzQ);

    const dvqX = vxQ - vxRef;
    const dvqY = vyQ - vyRef;
    const dvqZ = vzQ - vzRef;

    divergence = sumDvDotG - (dvqX * sumGradX + dvqY * sumGradY + dvqZ * sumGradZ);
    const omX = sumGcrossDvX - (sumGradY * dvqZ - sumGradZ * dvqY);
    const omY = sumGcrossDvY - (sumGradZ * dvqX - sumGradX * dvqZ);
    const omZ = sumGcrossDvZ - (sumGradX * dvqY - sumGradY * dvqX);
    vorticityVec = [omX, omY, omZ];
    vorticity = D === 2 ? omZ : Math.hypot(omX, omY, omZ);
  }

  let completenessClass = "air";
  let completenessLabel = "Air";
  if (neighborCount > 0 && shepardSum >= 0.75) {
    completenessClass = "interior";
    completenessLabel = "Interior";
  } else if (neighborCount > 0 && shepardSum >= 0.05) {
    completenessClass = "surface";
    completenessLabel = "Free Surface";
  }

  return {
    pos: qRaw,
    wrappedPos: qWrapped,
    dimensions: D,
    pressure,
    density,
    rawDensity,
    velocity,
    speed,
    shepardSum,
    completenessClass,
    completenessLabel,
    divergence,
    vorticity,
    vorticityVec,
    neighborCount,
    minDist: Number.isFinite(minDist2) ? Math.sqrt(minDist2) : NaN,
    h: kp.h,
    H: kp.H,
    kernelType: kp.kernelType,
    fluidOnly,
  };
}

// -----------------------------------------------------------------------------
// 3D Amanatides-Woo DDA Ray-Particle Picking & Plane Intersections
// -----------------------------------------------------------------------------
function intersectRayAABB(ro, rd, bmin, bmax) {
  let tmin = -Infinity;
  let tmax = Infinity;
  for (let a = 0; a < 3; a++) {
    const o = ro[a], d = rd[a];
    if (Math.abs(d) < 1e-12) {
      if (o < bmin[a] || o > bmax[a]) return null;
    } else {
      let t1 = (bmin[a] - o) / d;
      let t2 = (bmax[a] - o) / d;
      if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) return null;
    }
  }
  if (tmax < 0) return null;
  return [Math.max(tmin, 0), tmax];
}

function intersectRayPlane(ro, rd, planePoint, planeNormal) {
  const denom = rd[0] * planeNormal[0] + rd[1] * planeNormal[1] + rd[2] * planeNormal[2];
  if (Math.abs(denom) < 1e-12) return null;
  const t =
    ((planePoint[0] - ro[0]) * planeNormal[0] +
     (planePoint[1] - ro[1]) * planeNormal[1] +
     (planePoint[2] - ro[2]) * planeNormal[2]) / denom;
  if (!Number.isFinite(t) || t < 0) return null;
  return [ro[0] + t * rd[0], ro[1] + t * rd[1], ro[2] + t * rd[2]];
}

export function pickWorldPoint3D(ray, frame, simInit, camera, appState, depthMode = "surface", fluidOnly = true) {
  const mn = appState.domainMin;
  const mx = appState.domainMax;
  const span = [
    Math.max(mx[0] - mn[0], 1e-6),
    Math.max(mx[1] - mn[1], 1e-6),
    Math.max(mx[2] - mn[2], 1e-6),
  ];
  const clipMin = appState.sliceEnabled
    ? [mn[0] + appState.clipFracMin[0] * span[0], mn[1] + appState.clipFracMin[1] * span[1], mn[2] + appState.clipFracMin[2] * span[2]]
    : mn;
  const clipMax = appState.sliceEnabled
    ? [mn[0] + appState.clipFracMax[0] * span[0], mn[1] + appState.clipFracMax[1] * span[1], mn[2] + appState.clipFracMax[2] * span[2]]
    : mx;

  if (depthMode === "slice-x") {
    const mid = 0.5 * (clipMin[0] + clipMax[0]);
    return intersectRayPlane(ray.origin, ray.dir, [mid, 0, 0], [1, 0, 0]);
  }
  if (depthMode === "slice-y") {
    const mid = 0.5 * (clipMin[1] + clipMax[1]);
    return intersectRayPlane(ray.origin, ray.dir, [0, mid, 0], [0, 1, 0]);
  }
  if (depthMode === "slice-z") {
    const mid = 0.5 * (clipMin[2] + clipMax[2]);
    return intersectRayPlane(ray.origin, ray.dir, [0, 0, mid], [0, 0, 1]);
  }
  if (depthMode === "surface" && frame && frame.particleCount > 0) {
    const kp = resolveKernelParams(simInit, 3, 1.0);
    const per = parsePeriodicity(simInit && simInit.periodicity, 3);
    const grid = getOrBuildSpatialGrid(frame, kp.H, per);
    if (grid) {
      const pad = kp.H;
      const boxMin = [clipMin[0] - pad, clipMin[1] - pad, clipMin[2] - pad];
      const boxMax = [clipMax[0] + pad, clipMax[1] + pad, clipMax[2] + pad];
      const hitRange = intersectRayAABB(ray.origin, ray.dir, boxMin, boxMax);
      if (hitRange) {
        const [tStart, tEnd] = hitRange;
        const cs = grid.cellSize;
        const inv = grid.invCell;
        const pickR = Math.max(kp.dx * (appState.radiusScale || 0.62) * 1.4, kp.dx * 0.85);
        const pickR2 = pickR * pickR;

        const ro = ray.origin;
        const rd = ray.dir;
        let sx = ro[0] + tStart * rd[0];
        let sy = ro[1] + tStart * rd[1];
        let sz = ro[2] + tStart * rd[2];
        let cx = Math.floor(sx * inv);
        let cy = Math.floor(sy * inv);
        let cz = Math.floor(sz * inv);

        const stepX = rd[0] >= 0 ? 1 : -1;
        const stepY = rd[1] >= 0 ? 1 : -1;
        const stepZ = rd[2] >= 0 ? 1 : -1;

        const tDeltaX = Math.abs(rd[0]) > 1e-12 ? Math.abs(cs / rd[0]) : Infinity;
        const tDeltaY = Math.abs(rd[1]) > 1e-12 ? Math.abs(cs / rd[1]) : Infinity;
        const tDeltaZ = Math.abs(rd[2]) > 1e-12 ? Math.abs(cs / rd[2]) : Infinity;

        let tMaxX = Math.abs(rd[0]) > 1e-12 ? tStart + (((cx + (stepX > 0 ? 1 : 0)) * cs - sx) / rd[0]) : Infinity;
        let tMaxY = Math.abs(rd[1]) > 1e-12 ? tStart + (((cy + (stepY > 0 ? 1 : 0)) * cs - sy) / rd[1]) : Infinity;
        let tMaxZ = Math.abs(rd[2]) > 1e-12 ? tStart + (((cz + (stepZ > 0 ? 1 : 0)) * cs - sz) / rd[2]) : Infinity;

        const u32 = grid.u32;
        const head = grid.head;
        const next = grid.next;
        const typeVis = appState.typeVisible || [false, true, true, true, true, true];
        const wallHidden = appState.wallMode === "hidden";
        const sliceOn = Boolean(appState.sliceEnabled);

        let bestT = Infinity;
        let bestPos = null;
        let tCur = tStart;
        const maxSteps = 512;

        const testCell = (ix, iy, iz) => {
          let idx = head[grid.hashCell(ix, iy, iz)];
          while (idx !== -1) {
            const ptype = u32[idx * 8 + 7] & 0xff;
            const visible = typeVis[ptype] && !(wallHidden && ptype === 2) && (!fluidOnly || ptype === 1);
            if (visible) {
              const px = grid.getPosX(idx);
              const py = grid.getPosY(idx);
              const pz = grid.getPosZ(idx);
              if (!sliceOn || (px >= clipMin[0] && px <= clipMax[0] && py >= clipMin[1] && py <= clipMax[1] && pz >= clipMin[2] && pz <= clipMax[2])) {
                const ocX = px - ro[0];
                const ocY = py - ro[1];
                const ocZ = pz - ro[2];
                const proj = ocX * rd[0] + ocY * rd[1] + ocZ * rd[2];
                if (proj > 0 && proj < bestT) {
                  const d2 = (ocX * ocX + ocY * ocY + ocZ * ocZ) - proj * proj;
                  if (d2 <= pickR2) {
                    const tHit = Math.max(0, proj - Math.sqrt(Math.max(0, pickR2 - d2)));
                    if (tHit < bestT) {
                      bestT = tHit;
                      bestPos = [px, py, pz];
                    }
                  }
                }
              }
            }
            idx = next[idx];
          }
        };

        for (let step = 0; step < maxSteps && tCur <= tEnd; step++) {
          testCell(cx, cy, cz);
          if (bestPos && tCur > bestT + pickR) {
            // Check 6 face neighbors around hit cell to avoid cell-seam misses
            const hcx = Math.floor(bestPos[0] * inv);
            const hcy = Math.floor(bestPos[1] * inv);
            const hcz = Math.floor(bestPos[2] * inv);
            testCell(hcx + 1, hcy, hcz); testCell(hcx - 1, hcy, hcz);
            testCell(hcx, hcy + 1, hcz); testCell(hcx, hcy - 1, hcz);
            testCell(hcx, hcy, hcz + 1); testCell(hcx, hcy, hcz - 1);
            break;
          }
          if (tMaxX < tMaxY) {
            if (tMaxX < tMaxZ) { cx += stepX; tCur = tMaxX; tMaxX += tDeltaX; }
            else { cz += stepZ; tCur = tMaxZ; tMaxZ += tDeltaZ; }
          } else {
            if (tMaxY < tMaxZ) { cy += stepY; tCur = tMaxY; tMaxY += tDeltaY; }
            else { cz += stepZ; tCur = tMaxZ; tMaxZ += tDeltaZ; }
          }
        }
        if (bestPos) return bestPos;
      }
    }
  }

  // Fallback: camera target plane perpendicular to ray direction
  return intersectRayPlane(ray.origin, ray.dir, camera.target, ray.dir);
}

// -----------------------------------------------------------------------------
// Overlay Reticle & Pinned Probes Controller
// -----------------------------------------------------------------------------
function pushLine(arr, ax, ay, az, bx, by, bz, r, g, b, a) {
  arr.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
}

function pushCircle(arr, center, radius, uAxis, vAxis, segments, r, g, b, a, dashed = false) {
  const [cx, cy, cz] = center;
  const step = (Math.PI * 2) / segments;
  for (let i = 0; i < segments; i++) {
    if (dashed && (i & 1) === 1) continue;
    const a0 = i * step;
    const a1 = (i + 1) * step;
    const c0 = Math.cos(a0) * radius, s0 = Math.sin(a0) * radius;
    const c1 = Math.cos(a1) * radius, s1 = Math.sin(a1) * radius;
    pushLine(
      arr,
      cx + uAxis[0] * c0 + vAxis[0] * s0,
      cy + uAxis[1] * c0 + vAxis[1] * s0,
      cz + uAxis[2] * c0 + vAxis[2] * s0,
      cx + uAxis[0] * c1 + vAxis[0] * s1,
      cy + uAxis[1] * c1 + vAxis[1] * s1,
      cz + uAxis[2] * c1 + vAxis[2] * s1,
      r, g, b, a
    );
  }
}

function fmtNum(v, digits = 3) {
  if (!Number.isFinite(v)) return "--";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e5 || (a > 0 && a < 1e-3)) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  if (a >= 10) return v.toFixed(2);
  return v.toFixed(digits);
}

function fmtPressure(pa) {
  if (!Number.isFinite(pa)) return "--";
  if (Math.abs(pa) >= 1000) return `${(pa / 1000).toFixed(2)} kPa`;
  return `${pa.toFixed(1)} Pa`;
}

export class KernelProbeController {
  constructor({ onChange }) {
    this.onChange = onChange;
    this.enabled = false;
    this.fluidOnly = true;
    this.depthMode3D = "surface";
    this.hoverPos = null;
    this.hoverScreen = null;
    this.hoverResult = null;
    this.pinnedProbes = []; // [{ id, pos: [x,y,z], result }]
    this.nextPinId = 1;
    this._currentFrame = null;
    this._simInit = null;
  }

  setEnabled(flag) {
    const next = Boolean(flag);
    if (this.enabled === next) return;
    this.enabled = next;
    if (!next) {
      this.hoverPos = null;
      this.hoverScreen = null;
      this.hoverResult = null;
    }
    this.renderReadoutUI();
    this.onChange(true);
  }

  setFluidOnly(flag) {
    this.fluidOnly = Boolean(flag);
    this.reevaluateAll(this._currentFrame, this._simInit);
  }

  setDepthMode3D(mode) {
    this.depthMode3D = mode || "surface";
  }

  clearHover() {
    if (!this.hoverPos) return;
    this.hoverPos = null;
    this.hoverScreen = null;
    this.hoverResult = null;
    this.renderReadoutUI();
    this.onChange(true);
  }

  handleMouseMove(cssX, cssY, canvasW, canvasH, camera, appState, frame) {
    if (!this.enabled || !frame || frame.particleCount === 0) return false;
    this._currentFrame = frame;
    this._simInit = appState.simInit;

    const aspect = canvasW / Math.max(canvasH, 1);
    const { viewProj } = camera.getMatrices(aspect);
    const ray = screenToWorldRay(cssX, cssY, canvasW, canvasH, viewProj);
    if (!ray) return false;

    let worldPos = null;
    if (camera.is3D) {
      worldPos = pickWorldPoint3D(ray, frame, appState.simInit, camera, appState, this.depthMode3D, this.fluidOnly);
    } else {
      // Exact z=0 intersection in 2D ortho
      if (Math.abs(ray.dir[2]) > 1e-12) {
        const t = -ray.origin[2] / ray.dir[2];
        worldPos = [ray.origin[0] + t * ray.dir[0], ray.origin[1] + t * ray.dir[1], 0];
      }
    }
    if (!worldPos) return false;

    this.hoverPos = worldPos;
    this.hoverScreen = [cssX, cssY];
    this.hoverResult = evaluateKernelProbe(frame, appState.simInit, worldPos, { fluidOnly: this.fluidOnly });
    this.renderReadoutUI();
    this.onChange(true);
    return true;
  }

  pinAt(worldPos, frame, simInit) {
    if (!worldPos) return null;
    this._currentFrame = frame;
    this._simInit = simInit;
    const pos = [worldPos[0] || 0, worldPos[1] || 0, worldPos[2] || 0];
    const result = frame ? evaluateKernelProbe(frame, simInit, pos, { fluidOnly: this.fluidOnly }) : null;
    const pin = { id: this.nextPinId++, pos, result };
    this.pinnedProbes.push(pin);
    this.onPinChange?.(pin, true);
    this.renderReadoutUI();
    this.onChange(true);
    return pin;
  }

  removePin(id) {
    const pin = this.pinnedProbes.find(p => p.id === id);
    this.pinnedProbes = this.pinnedProbes.filter((p) => p.id !== id);
    if (pin) this.onPinChange?.(pin, false);
    this.renderReadoutUI();
    this.onChange(true);
  }

  clearPins() {
    if (this.pinnedProbes.length === 0) return;
    for (const pin of this.pinnedProbes) this.onPinChange?.(pin, false);
    this.pinnedProbes = [];
    this.nextPinId = 1;
    this.renderReadoutUI();
    this.onChange(true);
  }

  reevaluateAll(frame, simInit) {
    this._currentFrame = frame;
    this._simInit = simInit;
    if (this.hoverPos && frame) {
      this.hoverResult = evaluateKernelProbe(frame, simInit, this.hoverPos, { fluidOnly: this.fluidOnly });
    } else if (!frame) {
      this.hoverResult = null;
    }
    for (const pin of this.pinnedProbes) {
      pin.result = frame ? evaluateKernelProbe(frame, simInit, pin.pos, { fluidOnly: this.fluidOnly }) : null;
    }
    this.renderReadoutUI();
    this.onChange(true);
  }

  appendOverlayLines(arr, state) {
    const is3D = state.dimensions === 3;
    const kp = resolveKernelParams(state.simInit, state.dimensions, 1.0);
    const H = kp.H;
    const h = kp.h;
    const zLift = is3D ? 0 : Math.max(kp.dx * 0.15, 1e-6);

    const drawReticle = (pos, colOuter, colInner, dashedOuter = false) => {
      const c = [pos[0], pos[1], is3D ? pos[2] : zLift];
      const crossR = Math.min(h * 0.55, H * 0.35);
      if (is3D) {
        pushCircle(arr, c, H, [1, 0, 0], [0, 1, 0], 40, colOuter[0], colOuter[1], colOuter[2], colOuter[3], dashedOuter);
        pushCircle(arr, c, H, [1, 0, 0], [0, 0, 1], 40, colOuter[0], colOuter[1], colOuter[2], colOuter[3] * 0.72, dashedOuter);
        pushCircle(arr, c, H, [0, 1, 0], [0, 0, 1], 40, colOuter[0], colOuter[1], colOuter[2], colOuter[3] * 0.72, dashedOuter);
        pushLine(arr, c[0] - crossR, c[1], c[2], c[0] + crossR, c[1], c[2], colInner[0], colInner[1], colInner[2], colInner[3]);
        pushLine(arr, c[0], c[1] - crossR, c[2], c[0], c[1] + crossR, c[2], colInner[0], colInner[1], colInner[2], colInner[3]);
        pushLine(arr, c[0], c[1], c[2] - crossR, c[0], c[1], c[2] + crossR, colInner[0], colInner[1], colInner[2], colInner[3]);
      } else {
        pushCircle(arr, c, H, [1, 0, 0], [0, 1, 0], 48, colOuter[0], colOuter[1], colOuter[2], colOuter[3], dashedOuter);
        pushCircle(arr, c, h, [1, 0, 0], [0, 1, 0], 32, colInner[0], colInner[1], colInner[2], colInner[3] * 0.65, true);
        pushLine(arr, c[0] - crossR, c[1], c[2], c[0] + crossR, c[1], c[2], colInner[0], colInner[1], colInner[2], colInner[3]);
        pushLine(arr, c[0], c[1] - crossR, c[2], c[0], c[1] + crossR, c[2], colInner[0], colInner[1], colInner[2], colInner[3]);
      }
    };

    if (this.enabled && this.hoverPos) {
      const cls = this.hoverResult ? this.hoverResult.completenessClass : "air";
      const outer = cls === "interior"
        ? [0.22, 0.88, 0.98, 0.92]
        : (cls === "surface" ? [0.98, 0.76, 0.22, 0.92] : [0.58, 0.66, 0.78, 0.65]);
      drawReticle(this.hoverPos, outer, [0.95, 0.98, 1.0, 0.95], false);
    }

    for (const pin of this.pinnedProbes) {
      drawReticle(pin.pos, [0.96, 0.45, 0.82, 0.82], [0.98, 0.76, 0.30, 0.98], true);
    }
  }

  drawCanvas2DLabels(ctx, viewProj, width, height) {
    // Draw pinned probe badges
    ctx.save();
    ctx.font = "600 10.5px 'Cascadia Code', Consolas, monospace";
    for (const pin of this.pinnedProbes) {
      const s = projectWorldToScreen(pin.pos, viewProj, width, height);
      if (!s.visible) continue;
      const r = pin.result;
      const valText = r && r.neighborCount > 0
        ? `P=${fmtPressure(r.pressure)} · |v|=${fmtNum(r.speed, 2)}`
        : "Air";
      const label = `#${pin.id} ${valText}`;
      const tw = ctx.measureText(label).width;
      const bx = Math.round(s.x + 10);
      const by = Math.round(s.y - 18);
      const padX = 6, h = 18;

      ctx.fillStyle = "rgba(15, 22, 35, 0.88)";
      ctx.strokeStyle = "rgba(244, 114, 182, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw + padX * 2, h, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#f472b6";
      ctx.beginPath();
      ctx.arc(s.x, s.y, 3.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#f1f5f9";
      ctx.fillText(label, bx + padX, by + 12.5);
    }

    // Subtle inline pill next to mouse cursor when hovering in Probe Mode
    if (this.enabled && this.hoverScreen && this.hoverResult) {
      const r = this.hoverResult;
      const text = r.neighborCount > 0
        ? `P ${fmtPressure(r.pressure)} | |v| ${fmtNum(r.speed, 2)} m/s | C=${r.shepardSum.toFixed(2)}`
        : `Air (N=0)`;
      const tw = ctx.measureText(text).width;
      const padX = 7, h = 19;
      let bx = this.hoverScreen[0] + 16;
      let by = this.hoverScreen[1] - 26;
      if (bx + tw + padX * 2 > width - 8) bx = this.hoverScreen[0] - tw - padX * 2 - 14;
      if (by < 44) by = this.hoverScreen[1] + 18;
      ctx.fillStyle = "rgba(11, 16, 25, 0.88)";
      ctx.strokeStyle = r.completenessClass === "interior"
        ? "rgba(56, 189, 248, 0.8)"
        : (r.completenessClass === "surface" ? "rgba(245, 158, 11, 0.85)" : "rgba(100, 116, 139, 0.65)");
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(Math.round(bx), Math.round(by), Math.round(tw + padX * 2), h, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#e6edf7";
      ctx.fillText(text, Math.round(bx + padX), Math.round(by + 13));
    }
    ctx.restore();
  }

  renderReadoutUI() {
    const card = document.getElementById("probeCard");
    if (!card) return;
    const show = this.enabled || this.pinnedProbes.length > 0;
    card.classList.toggle("hidden", !show);

    const pinCountEl = document.getElementById("lblPinCount");
    if (pinCountEl) pinCountEl.textContent = `${this.pinnedProbes.length} pinned`;

    if (!show) return;

    const hoverBox = document.getElementById("probeHoverBody");
    if (hoverBox) {
      if (!this.enabled) {
        hoverBox.innerHTML = `<div class="probe-empty">Probe mode off · press <b>K</b> to hover-measure</div>`;
      } else if (!this.hoverResult) {
        hoverBox.innerHTML = `<div class="probe-empty">Move cursor over particles · Click to pin probe</div>`;
      } else {
        const r = this.hoverResult;
        const coords = r.dimensions === 2
          ? `(${fmtNum(r.pos[0], 4)}, ${fmtNum(r.pos[1], 4)}) m`
          : `(${fmtNum(r.pos[0], 4)}, ${fmtNum(r.pos[1], 4)}, ${fmtNum(r.pos[2], 4)}) m`;
        const velStr = r.neighborCount > 0
          ? (r.dimensions === 2
            ? `${fmtNum(r.speed, 3)} m/s (${fmtNum(r.velocity[0], 2)}, ${fmtNum(r.velocity[1], 2)})`
            : `${fmtNum(r.speed, 3)} m/s (${fmtNum(r.velocity[0], 2)}, ${fmtNum(r.velocity[1], 2)}, ${fmtNum(r.velocity[2], 2)})`)
          : "--";
        const vortLabel = r.dimensions === 2 ? "ωz" : "|ω|";
        hoverBox.innerHTML = `
          <div class="probe-head-row">
            <span class="mono probe-coords">${coords}</span>
            <span class="probe-badge probe-${r.completenessClass}">${r.completenessLabel}</span>
          </div>
          <div class="probe-grid mono">
            <div><span class="pk">P</span><span>${fmtPressure(r.pressure)}</span></div>
            <div><span class="pk">ρ</span><span>${r.neighborCount > 0 ? `${fmtNum(r.density, 2)} kg/m³` : "--"}</span></div>
            <div class="probe-wide"><span class="pk">v</span><span>${velStr}</span></div>
            <div><span class="pk">C(x)</span><span>${r.shepardSum.toFixed(3)}</span></div>
            <div><span class="pk">N_nbr</span><span>${r.neighborCount}</span></div>
            <div><span class="pk">∇·v</span><span>${r.neighborCount > 0 ? `${fmtNum(r.divergence, 2)} s⁻¹` : "--"}</span></div>
            <div><span class="pk">${vortLabel}</span><span>${r.neighborCount > 0 ? `${fmtNum(r.vorticity, 2)} s⁻¹` : "--"}</span></div>
          </div>
          <div class="probe-foot mono">${r.kernelType} · h=${fmtNum(r.h, 4)} · H=${fmtNum(r.H, 4)} · ${r.fluidOnly ? "Fluid" : "All"}</div>
        `;
      }
    }

    const pinsBox = document.getElementById("probePinsBody");
    if (pinsBox) {
      if (this.pinnedProbes.length === 0) {
        pinsBox.classList.add("hidden");
        pinsBox.innerHTML = "";
      } else {
        pinsBox.classList.remove("hidden");
        pinsBox.innerHTML = "";
        for (const pin of this.pinnedProbes) {
          const r = pin.result;
          const row = document.createElement("div");
          row.className = "probe-pin-row mono";
          const coord = r && r.dimensions === 2
            ? `(${fmtNum(pin.pos[0], 3)},${fmtNum(pin.pos[1], 3)})`
            : `(${fmtNum(pin.pos[0], 3)},${fmtNum(pin.pos[1], 3)},${fmtNum(pin.pos[2], 3)})`;
          const val = r && r.neighborCount > 0
            ? `P:${fmtPressure(r.pressure)} |v|:${fmtNum(r.speed, 2)} C:${r.shepardSum.toFixed(2)}`
            : "Air (N=0)";
          row.innerHTML = `<span class="pin-tag">#${pin.id}</span><span class="pin-info" title="${coord}">${val}</span><button class="pin-del" data-pin="${pin.id}" title="Remove pin">×</button>`;
          row.querySelector(".pin-del").addEventListener("click", (e) => {
            e.stopPropagation();
            this.removePin(pin.id);
          });
          pinsBox.appendChild(row);
        }
      }
    }
  }
}
