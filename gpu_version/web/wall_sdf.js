// SDF Wall Shape Extraction & Shepard-Normalized SPH Surface Interpolation
// Replaces dense Fixed-wall particle clouds (ptype == 2) with a compact 2D/3D
// signed-distance surface mesh and visualizes OutputVariables (Density/Rhop,
// Velocity, Pressure, Acceleration, Type, GroupMarker) directly on the wall
// surface via SPH kernel interpolation.

import { SPHV_HEADER_BYTES, resolveKernelParams, evaluateKernel } from "./kernel_probe.js";

const PARTICLE_STRIDE_F32 = 8; // 32 bytes per LiveParticleRecord
export const WALL_SDF_VERTEX_STRIDE_F32 = 8; // pos(3), normal(3), fieldVal(1), support(1)

// Compute pressure from density matching shaders.wgsl & kernel_probe.js
function computePressure(rho, ptype, eos, clonedWall) {
  const rho0 = Math.max(eos.rho0 || 1000.0, 1e-6);
  const c0 = eos.c0 || 35.0;
  const gamma = eos.gamma || 7.0;
  const pBg = eos.pBg || 0.0;
  const ratio = Math.max(rho / rho0, 0.01);
  let ratioPow;
  if (Math.abs(gamma - 7.0) < 1e-4) {
    const r2 = ratio * ratio;
    const r4 = r2 * r2;
    ratioPow = r4 * r2 * ratio;
  } else {
    ratioPow = Math.pow(ratio, gamma);
  }
  return (c0 * c0 * rho0 / gamma) * (ratioPow - 1.0) + pBg;
}

// Fast 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, O(n))
function edt1d(f, n, v, z, out) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const d = q - v[k];
    out[q] = d * d + f[v[k]];
  }
}

// Compute 2D Signed Distance Field (negative inside wall, positive outside)
function computeSdf2D(occ, nx, ny) {
  const N = nx * ny;
  const INF = 1e12;
  const dOut = new Float32Array(N);
  const dIn = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    dOut[i] = occ[i] ? 0 : INF;
    dIn[i] = occ[i] ? INF : 0;
  }
  const maxDim = Math.max(nx, ny);
  const f = new Float32Array(maxDim);
  const out = new Float32Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float32Array(maxDim + 1);

  for (const d of [dOut, dIn]) {
    // Pass X
    for (let y = 0; y < ny; y++) {
      const row = y * nx;
      for (let x = 0; x < nx; x++) f[x] = d[row + x];
      edt1d(f, nx, v, z, out);
      for (let x = 0; x < nx; x++) d[row + x] = out[x];
    }
    // Pass Y
    for (let x = 0; x < nx; x++) {
      for (let y = 0; y < ny; y++) f[y] = d[y * nx + x];
      edt1d(f, ny, v, z, out);
      for (let y = 0; y < ny; y++) d[y * nx + x] = out[y];
    }
  }

  const phi = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    phi[i] = Math.sqrt(dOut[i]) - Math.sqrt(dIn[i]);
  }
  return phi;
}

// Compute 3D Signed Distance Field (negative inside wall, positive outside)
function computeSdf3D(occ, nx, ny, nz) {
  const N = nx * ny * nz;
  const INF = 1e12;
  const dOut = new Float32Array(N);
  const dIn = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    dOut[i] = occ[i] ? 0 : INF;
    dIn[i] = occ[i] ? INF : 0;
  }
  const maxDim = Math.max(nx, ny, nz);
  const f = new Float32Array(maxDim);
  const out = new Float32Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float32Array(maxDim + 1);
  const strideZ = nx * ny;

  for (const d of [dOut, dIn]) {
    // Pass X
    for (let iz = 0; iz < nz; iz++) {
      const zOff = iz * strideZ;
      for (let iy = 0; iy < ny; iy++) {
        const row = zOff + iy * nx;
        for (let ix = 0; ix < nx; ix++) f[ix] = d[row + ix];
        edt1d(f, nx, v, z, out);
        for (let ix = 0; ix < nx; ix++) d[row + ix] = out[ix];
      }
    }
    // Pass Y
    for (let iz = 0; iz < nz; iz++) {
      const zOff = iz * strideZ;
      for (let ix = 0; ix < nx; ix++) {
        for (let iy = 0; iy < ny; iy++) f[iy] = d[zOff + iy * nx + ix];
        edt1d(f, ny, v, z, out);
        for (let iy = 0; iy < ny; iy++) d[zOff + iy * nx + ix] = out[iy];
      }
    }
    // Pass Z
    for (let iy = 0; iy < ny; iy++) {
      const yOff = iy * nx;
      for (let ix = 0; ix < nx; ix++) {
        const col = yOff + ix;
        for (let iz = 0; iz < nz; iz++) f[iz] = d[iz * strideZ + col];
        edt1d(f, nz, v, z, out);
        for (let iz = 0; iz < nz; iz++) d[iz * strideZ + col] = out[iz];
      }
    }
  }

  const phi = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    phi[i] = Math.sqrt(dOut[i]) - Math.sqrt(dIn[i]);
  }
  return phi;
}

// Extract compact 2D/3D SDF wall surface mesh from Fixed wall particles (ptype == 2)
export function extractWallSdfMesh(frame, simInit) {
  if (!frame || !frame.buffer || frame.particleCount <= 0) return null;

  const is3D = frame.dimensions === 3;
  const f32 = new Float32Array(frame.buffer, SPHV_HEADER_BYTES, frame.particleCount * PARTICLE_STRIDE_F32);
  const u32 = new Uint32Array(frame.buffer, SPHV_HEADER_BYTES, frame.particleCount * PARTICLE_STRIDE_F32);

  let wallCount = 0;
  let minX = Infinity, minY = Infinity, minZ = is3D ? Infinity : 0;
  let maxX = -Infinity, maxY = -Infinity, maxZ = is3D ? -Infinity : 0;

  for (let i = 0; i < frame.particleCount; i++) {
    const base = i * PARTICLE_STRIDE_F32;
    const ptype = u32[base + 7] & 0xff;
    if (ptype !== 2) continue;
    const px = f32[base];
    const py = f32[base + 1];
    const pz = is3D ? f32[base + 2] : 0;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
    wallCount++;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
    if (is3D) {
      if (pz < minZ) minZ = pz;
      if (pz > maxZ) maxZ = pz;
    }
  }

  if (wallCount === 0) return null;

  const c = (simInit && simInit.constants) || {};
  let cellSize = (Number.isFinite(c.dx) && c.dx > 0) ? c.dx : 0.02;

  const spanX = Math.max(maxX - minX, cellSize);
  const spanY = Math.max(maxY - minY, cellSize);
  const spanZ = is3D ? Math.max(maxZ - minZ, cellSize) : 0;

  // Keep grid memory bounded for very large domains
  const maxGridCells = is3D ? 1_200_000 : 250_000;
  if (is3D) {
    let nx = Math.ceil(spanX / cellSize) + 3;
    let ny = Math.ceil(spanY / cellSize) + 3;
    let nz = Math.ceil(spanZ / cellSize) + 3;
    while (nx * ny * nz > maxGridCells) {
      cellSize *= 1.25;
      nx = Math.ceil(spanX / cellSize) + 3;
      ny = Math.ceil(spanY / cellSize) + 3;
      nz = Math.ceil(spanZ / cellSize) + 3;
    }
  } else {
    let nx = Math.ceil(spanX / cellSize) + 3;
    let ny = Math.ceil(spanY / cellSize) + 3;
    while (nx * ny > maxGridCells) {
      cellSize *= 1.25;
      nx = Math.ceil(spanX / cellSize) + 3;
      ny = Math.ceil(spanY / cellSize) + 3;
    }
  }

  const invCell = 1.0 / cellSize;
  const origX = minX - 1.5 * cellSize;
  const origY = minY - 1.5 * cellSize;
  const origZ = is3D ? (minZ - 1.5 * cellSize) : 0;

  if (!is3D) {
    const nx = Math.ceil(spanX * invCell) + 3;
    const ny = Math.ceil(spanY * invCell) + 3;
    const occ = new Uint8Array(nx * ny);

    for (let i = 0; i < frame.particleCount; i++) {
      const base = i * PARTICLE_STRIDE_F32;
      if ((u32[base + 7] & 0xff) !== 2) continue;
      const ix = Math.floor((f32[base] - origX) * invCell);
      const iy = Math.floor((f32[base + 1] - origY) * invCell);
      if (ix >= 1 && ix < nx - 1 && iy >= 1 && iy < ny - 1) {
        occ[iy * nx + ix] = 1;
      }
    }

    const phi = computeSdf2D(occ, nx, ny);

    // Emit 2D quads: exposed boundary cells individually (for smooth SPH interpolation),
    // and greedy-merged rectangles for interior cells!
    const visited = new Uint8Array(nx * ny);
    const quads = []; // each quad: [x0, y0, x1, y1, nx, ny, isBoundary]

    for (let iy = 1; iy < ny - 1; iy++) {
      for (let ix = 1; ix < nx - 1; ix++) {
        const idx = iy * nx + ix;
        if (!occ[idx] || visited[idx]) continue;
        const isBoundary = !(occ[idx - 1] && occ[idx + 1] && occ[idx - nx] && occ[idx + nx]);
        if (isBoundary) {
          visited[idx] = 1;
          let gx = (phi[idx + 1] - phi[idx - 1]) * 0.5;
          let gy = (phi[idx + nx] - phi[idx - nx]) * 0.5;
          const gl = Math.hypot(gx, gy);
          if (gl > 1e-6) { gx /= gl; gy /= gl; } else { gx = 0; gy = 1; }
          quads.push([
            origX + ix * cellSize,
            origY + iy * cellSize,
            origX + (ix + 1) * cellSize,
            origY + (iy + 1) * cellSize,
            gx, gy, 1,
          ]);
        } else {
          // Greedy merge interior rectangle
          let w = 1;
          while (ix + w < nx - 1) {
            const j = iy * nx + (ix + w);
            if (!occ[j] || visited[j]) break;
            if (!(occ[j - 1] && occ[j + 1] && occ[j - nx] && occ[j + nx])) break;
            w++;
          }
          let h = 1;
          outer: while (iy + h < ny - 1) {
            for (let dx = 0; dx < w; dx++) {
              const j = (iy + h) * nx + (ix + dx);
              if (!occ[j] || visited[j]) break outer;
              if (!(occ[j - 1] && occ[j + 1] && occ[j - nx] && occ[j + nx])) break outer;
            }
            h++;
          }
          for (let dy = 0; dy < h; dy++) {
            for (let dx = 0; dx < w; dx++) {
              visited[(iy + dy) * nx + (ix + dx)] = 1;
            }
          }
          quads.push([
            origX + ix * cellSize,
            origY + iy * cellSize,
            origX + (ix + w) * cellSize,
            origY + (iy + h) * cellSize,
            0, 0, 0,
          ]);
        }
      }
    }

    const quadCount = quads.length;
    const vertexCount = quadCount * 6;
    const vertices = new Float32Array(vertexCount * WALL_SDF_VERTEX_STRIDE_F32);
    const quadIsBoundary = new Uint8Array(quadCount);
    let vOff = 0;
    const zLayer = -0.001 * cellSize; // slightly behind 2D fluid discs

    for (let q = 0; q < quadCount; q++) {
      const [x0, y0, x1, y1, gnx, gny, isB] = quads[q];
      quadIsBoundary[q] = isB;
      const pts = [
        [x0, y0], [x1, y0], [x1, y1],
        [x0, y0], [x1, y1], [x0, y1],
      ];
      for (let k = 0; k < 6; k++) {
        vertices[vOff]     = pts[k][0];
        vertices[vOff + 1] = pts[k][1];
        vertices[vOff + 2] = zLayer;
        vertices[vOff + 3] = gnx;
        vertices[vOff + 4] = gny;
        vertices[vOff + 5] = 1.0;
        vertices[vOff + 6] = 0.0; // fieldVal
        vertices[vOff + 7] = 0.0; // support
        vOff += WALL_SDF_VERTEX_STRIDE_F32;
      }
    }

    return {
      vertices,
      vertexCount,
      quadCount,
      wallParticleCount: wallCount,
      cellSize,
      dimensions: 2,
      is3D: false,
      quadIsBoundary,
    };
  }

  // 3D SDF surface extraction: exposed boundary faces with smooth SDF normals
  const nx = Math.ceil(spanX * invCell) + 3;
  const ny = Math.ceil(spanY * invCell) + 3;
  const nz = Math.ceil(spanZ * invCell) + 3;
  const strideZ = nx * ny;
  const occ = new Uint8Array(nx * ny * nz);

  for (let i = 0; i < frame.particleCount; i++) {
    const base = i * PARTICLE_STRIDE_F32;
    if ((u32[base + 7] & 0xff) !== 2) continue;
    const ix = Math.floor((f32[base] - origX) * invCell);
    const iy = Math.floor((f32[base + 1] - origY) * invCell);
    const iz = Math.floor((f32[base + 2] - origZ) * invCell);
    if (ix >= 1 && ix < nx - 1 && iy >= 1 && iy < ny - 1 && iz >= 1 && iz < nz - 1) {
      occ[iz * strideZ + iy * nx + ix] = 1;
    }
  }

  const phi = computeSdf3D(occ, nx, ny, nz);

  // Helper to sample smooth SDF gradient normal at cell (ix, iy, iz)
  const sdfNormal = (ix, iy, iz, fallbackX, fallbackY, fallbackZ) => {
    const idx = iz * strideZ + iy * nx + ix;
    let gx = (phi[idx + 1] - phi[idx - 1]) * 0.5;
    let gy = (phi[idx + nx] - phi[idx - nx]) * 0.5;
    let gz = (phi[idx + strideZ] - phi[idx - strideZ]) * 0.5;
    const gl = Math.hypot(gx, gy, gz);
    if (gl > 1e-6) {
      return [gx / gl, gy / gl, gz / gl];
    }
    return [fallbackX, fallbackY, fallbackZ];
  };

  // Count exposed faces first for exact typed-array allocation
  let faceCount = 0;
  for (let iz = 1; iz < nz - 1; iz++) {
    const zOff = iz * strideZ;
    for (let iy = 1; iy < ny - 1; iy++) {
      const row = zOff + iy * nx;
      for (let ix = 1; ix < nx - 1; ix++) {
        const idx = row + ix;
        if (!occ[idx]) continue;
        if (!occ[idx - 1]) faceCount++;
        if (!occ[idx + 1]) faceCount++;
        if (!occ[idx - nx]) faceCount++;
        if (!occ[idx + nx]) faceCount++;
        if (!occ[idx - strideZ]) faceCount++;
        if (!occ[idx + strideZ]) faceCount++;
      }
    }
  }

  const vertexCount = faceCount * 6;
  const vertices = new Float32Array(vertexCount * WALL_SDF_VERTEX_STRIDE_F32);
  let vOff = 0;

  const pushQuad = (p0, p1, p2, p3, n) => {
    const tri = [p0, p1, p2, p0, p2, p3];
    for (let k = 0; k < 6; k++) {
      const p = tri[k];
      vertices[vOff]     = p[0];
      vertices[vOff + 1] = p[1];
      vertices[vOff + 2] = p[2];
      vertices[vOff + 3] = n[0];
      vertices[vOff + 4] = n[1];
      vertices[vOff + 5] = n[2];
      vertices[vOff + 6] = 0.0;
      vertices[vOff + 7] = 0.0;
      vOff += WALL_SDF_VERTEX_STRIDE_F32;
    }
  };

  for (let iz = 1; iz < nz - 1; iz++) {
    const z0 = origZ + iz * cellSize;
    const z1 = z0 + cellSize;
    const zOff = iz * strideZ;
    for (let iy = 1; iy < ny - 1; iy++) {
      const y0 = origY + iy * cellSize;
      const y1 = y0 + cellSize;
      const row = zOff + iy * nx;
      for (let ix = 1; ix < nx - 1; ix++) {
        const idx = row + ix;
        if (!occ[idx]) continue;
        const x0 = origX + ix * cellSize;
        const x1 = x0 + cellSize;

        if (!occ[idx - 1]) {
          const n = sdfNormal(ix, iy, iz, -1, 0, 0);
          pushQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], n);
        }
        if (!occ[idx + 1]) {
          const n = sdfNormal(ix, iy, iz, 1, 0, 0);
          pushQuad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], n);
        }
        if (!occ[idx - nx]) {
          const n = sdfNormal(ix, iy, iz, 0, -1, 0);
          pushQuad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], n);
        }
        if (!occ[idx + nx]) {
          const n = sdfNormal(ix, iy, iz, 0, 1, 0);
          pushQuad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], n);
        }
        if (!occ[idx - strideZ]) {
          const n = sdfNormal(ix, iy, iz, 0, 0, -1);
          pushQuad([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], n);
        }
        if (!occ[idx + strideZ]) {
          const n = sdfNormal(ix, iy, iz, 0, 0, 1);
          pushQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], n);
        }
      }
    }
  }

  return {
    vertices,
    vertexCount,
    quadCount: faceCount,
    wallParticleCount: wallCount,
    cellSize,
    dimensions: 3,
    is3D: true,
    quadIsBoundary: null,
  };
}

// Shepard-normalized SPH interpolation of the active OutputVariable onto the SDF wall surface
export function interpolateWallSdfFields(mesh, frame, simInit, colorField, opts = {}) {
  if (!mesh || !frame || !frame.buffer || frame.particleCount <= 0) return;

  const verts = mesh.vertices;
  const quadCount = mesh.quadCount;
  if (quadCount <= 0) return;

  const neutralOnly = Boolean(opts.neutralWalls);
  if (neutralOnly && colorField < 7) {
    // Clear support so shader renders clean neutral architectural SDF walls
    for (let i = 0; i < mesh.vertexCount; i++) {
      verts[i * WALL_SDF_VERTEX_STRIDE_F32 + 7] = 0.0;
    }
    return;
  }

  // Categorical Type (7) or GroupMarker (8): Fixed wall is Type 2
  if (colorField === 7) {
    for (let i = 0; i < mesh.vertexCount; i++) {
      verts[i * WALL_SDF_VERTEX_STRIDE_F32 + 6] = 2.0;
      verts[i * WALL_SDF_VERTEX_STRIDE_F32 + 7] = 1.0;
    }
    return;
  }

  const kp = resolveKernelParams(simInit, frame.dimensions, 1.0);
  const H = kp.H;
  const H2 = H * H;
  const invH = 1.0 / H;
  const is3D = mesh.is3D;
  const clonedWall = (frame.fieldMask & 32) !== 0;
  const hasAcc = (frame.fieldMask & 64) !== 0;
  const hasDirectPressure = (frame.fieldMask & 128) !== 0;
  const eos = {
    rho0: kp.rho0,
    c0: kp.c0,
    gamma: kp.gamma,
    pBg: kp.pBg,
  };

  const f32 = new Float32Array(frame.buffer, SPHV_HEADER_BYTES, frame.particleCount * PARTICLE_STRIDE_F32);
  const u32 = new Uint32Array(frame.buffer, SPHV_HEADER_BYTES, frame.particleCount * PARTICLE_STRIDE_F32);
  const accOffset = SPHV_HEADER_BYTES + frame.particleCount * 32 + (frame.gridCellCount || 0) * 16;
  const accF32 = (hasAcc && accOffset + frame.particleCount * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, accOffset, frame.particleCount)
    : null;
  const prsOffset = accOffset + (hasAcc ? frame.particleCount * 4 : 0);
  const prsF32 = (hasDirectPressure && prsOffset + frame.particleCount * 4 <= frame.buffer.byteLength)
    ? new Float32Array(frame.buffer, prsOffset, frame.particleCount)
    : null;

  // Build compact spatial hash over Fluid particles (and Moving/Floating if needed)
  const tableSize = 1 << 16; // 65536 buckets
  const tableMask = tableSize - 1;
  const head = new Int32Array(tableSize);
  head.fill(-1);
  const next = new Int32Array(frame.particleCount);
  const hashCell = (cx, cy, cz) => (((cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)) & tableMask);

  for (let i = 0; i < frame.particleCount; i++) {
    const base = i * PARTICLE_STRIDE_F32;
    const ptype = u32[base + 7] & 0xff;
    // Interpolate from fluid particles (ptype == 1) so wall shows the fluid field at the interface
    if (ptype !== 1) continue;
    const px = f32[base];
    const py = f32[base + 1];
    const pz = is3D ? f32[base + 2] : 0;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
    const cx = Math.floor(px * invH);
    const cy = Math.floor(py * invH);
    const cz = is3D ? Math.floor(pz * invH) : 0;
    const h = hashCell(cx, cy, cz);
    next[i] = head[h];
    head[h] = i;
  }

  const m0 = kp.m0;
  const sampleOffset = 0.5 * mesh.cellSize;

  // Evaluate Shepard-normalized SPH interpolation per quad center (6 vertices share the quad)
  for (let q = 0; q < quadCount; q++) {
    const baseV = q * 6 * WALL_SDF_VERTEX_STRIDE_F32;
    if (mesh.quadIsBoundary && !mesh.quadIsBoundary[q]) {
      for (let k = 0; k < 6; k++) {
        verts[baseV + k * WALL_SDF_VERTEX_STRIDE_F32 + 7] = 0.0;
      }
      continue;
    }

    // Quad center from vertices 0 and 2 (diagonal corners)
    const cxPos = 0.5 * (verts[baseV] + verts[baseV + 2 * WALL_SDF_VERTEX_STRIDE_F32]);
    const cyPos = 0.5 * (verts[baseV + 1] + verts[baseV + 2 * WALL_SDF_VERTEX_STRIDE_F32 + 1]);
    const czPos = is3D ? 0.5 * (verts[baseV + 2] + verts[baseV + 2 * WALL_SDF_VERTEX_STRIDE_F32 + 2]) : 0;
    const nx = verts[baseV + 3];
    const ny = verts[baseV + 4];
    const nz = is3D ? verts[baseV + 5] : 0;

    // Sample point slightly offset along outward SDF normal into the fluid interface
    const sx = cxPos + sampleOffset * nx;
    const sy = cyPos + sampleOffset * ny;
    const sz = is3D ? (czPos + sampleOffset * nz) : 0;

    const icx = Math.floor(sx * invH);
    const icy = Math.floor(sy * invH);
    const icz = is3D ? Math.floor(sz * invH) : 0;

    let sumW = 0.0;
    let sumVal = 0.0;
    const dzMin = is3D ? -1 : 0;
    const dzMax = is3D ? 1 : 0;

    for (let dz = dzMin; dz <= dzMax; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          let p = head[hashCell(icx + dx, icy + dy, icz + dz)];
          while (p !== -1) {
            const pb = p * PARTICLE_STRIDE_F32;
            const rx = sx - f32[pb];
            const ry = sy - f32[pb + 1];
            const rz = is3D ? (sz - f32[pb + 2]) : 0;
            const r2 = rx * rx + ry * ry + rz * rz;
            if (r2 < H2) {
              const r = Math.sqrt(r2);
              const { W } = evaluateKernel(kp, r);
              if (W > 0) {
                const rho = f32[pb + 3];
                const vol = m0 / Math.max(rho, 1e-3);
                const wv = vol * W;
                let val = 0.0;
                if (colorField === 0) {
                  val = Math.hypot(f32[pb + 4], f32[pb + 5], is3D ? f32[pb + 6] : 0);
                } else if (colorField === 1) {
                  val = prsF32 ? prsF32[p] : computePressure(rho, 1, eos, clonedWall);
                } else if (colorField === 2) {
                  val = rho;
                } else if (colorField === 3) {
                  val = f32[pb + 4];
                } else if (colorField === 4) {
                  val = f32[pb + 5];
                } else if (colorField === 5) {
                  val = f32[pb + 6];
                } else if (colorField === 6) {
                  val = is3D ? f32[pb + 2] : f32[pb + 1];
                } else if (colorField === 8) {
                  val = (u32[pb + 7] >> 8) & 0xffff;
                } else if (colorField === 9) {
                  val = accF32 ? accF32[p] : 0.0;
                }
                sumW += wv;
                sumVal += wv * val;
              }
            }
            p = next[p];
          }
        }
      }
    }

    const fieldVal = sumW > 1e-6 ? (sumVal / sumW) : 0.0;
    const support = sumW > 1e-6 ? Math.min(1.0, sumW * 2.0) : 0.0;
    for (let k = 0; k < 6; k++) {
      verts[baseV + k * WALL_SDF_VERTEX_STRIDE_F32 + 6] = fieldVal;
      verts[baseV + k * WALL_SDF_VERTEX_STRIDE_F32 + 7] = support;
    }
  }
}
