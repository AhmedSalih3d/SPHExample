// Raw facets stay outside the JSON case, undo history, and sweep parameter picker.
const BuilderSTL = (() => {
  async function declaredScale(file, isOBJ) {
    // STL headers and OBJ comments may carry exporter-specific unit declarations.
    const header = await file.slice(0, isOBJ ? 65536 : 80).text();
    const metadata = isOBJ ? header.split(/\r?\n/).filter(line => /^\s*#/.test(line)).join("\n") : header;
    const metres = new Map([
      ...["m", "meter", "meters", "metre", "metres"].map(unit => [unit, 1]),
      ...["mm", "millimeter", "millimeters", "millimetre", "millimetres"].map(unit => [unit, 0.001]),
      ...["cm", "centimeter", "centimeters", "centimetre", "centimetres"].map(unit => [unit, 0.01]),
      ...["in", "inch", "inches"].map(unit => [unit, 0.0254]),
      ...["ft", "foot", "feet"].map(unit => [unit, 0.3048]),
    ]);
    const scales = new Set();
    for (const match of metadata.matchAll(/\bunits?\s*[:=]\s*([a-z]+)\b/gi)) {
      const scale = metres.get(match[1].toLowerCase());
      if (scale === undefined) return null;
      scales.add(scale);
    }
    return scales.size === 1 ? scales.values().next().value : null;
  }
  function triangulatedOBJ(source) {
    const vertices = [], faces = [];
    for (const [index, raw] of source.split(/\r?\n/).entries()) {
      const [tag, ...fields] = raw.split("#", 1)[0].trim().split(/\s+/);
      if (tag === "v") {
        const point = fields.slice(0, 3).map(Number);
        if (point.length !== 3 || !point.every(x => Number.isFinite(Math.fround(x)))) {
          throw Error("Invalid OBJ vertex on line " + (index + 1));
        }
        vertices.push(point);
      } else if (tag === "f") {
        if (fields.length !== 3) throw Error("Export the OBJ with triangulated faces before importing.");
        faces.push(fields.map(field => {
          const value = Number(field.split("/")[0]);
          const id = value < 0 ? vertices.length + value : value - 1;
          if (!Number.isInteger(value) || id < 0 || !vertices[id]) {
            throw Error("Invalid OBJ face index on line " + (index + 1));
          }
          return vertices[id];
        }));
      }
    }
    if (!faces.length) throw Error("The OBJ contains no triangle faces.");
    const buffer = new ArrayBuffer(84 + faces.length * 50);
    const view = new DataView(buffer);
    view.setUint32(80, faces.length, true);
    faces.forEach((face, i) => face.flat().forEach((value, j) => {
      view.setFloat32(84 + i*50 + 12 + j*4, value, true);
    }));
    return new Blob([buffer], { type: "application/octet-stream" });
  }
  const meshes = new Map();
  const transformed = new WeakMap();

  function store(data, path = data.path) {
    const raw = atob(data.trianglesF32LE);
    if (!raw.length || raw.length !== data.triangleCount * 36) throw Error("Incomplete STL preview");
    const bytes = Uint8Array.from(raw, c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    const vertices = new Float32Array(bytes.buffer);
    for (let i = 0; i < vertices.length; i++) vertices[i] = view.getFloat32(i * 4, true);
    meshes.set(path, vertices);
  }

  function geometry(s) {
    const raw = meshes.get(s.path);
    if (!raw) return null;
    const key = [s.scale, s.rx, s.ry, s.rz, s.tx, s.ty, s.tz].join(",");
    const cached = transformed.get(s);
    if (cached?.raw === raw && cached.key === key) return cached;
    const [rx, ry, rz] = [s.rx, s.ry, s.rz].map(a => (Number(a) || 0) * Math.PI / 180);
    const cx = Math.cos(rx), cy = Math.cos(ry), cz = Math.cos(rz);
    const sx = Math.sin(rx), sy = Math.sin(ry), sz = Math.sin(rz);
    const scale = Number(s.scale) || 1;
    const [tx, ty, tz] = [s.tx, s.ty, s.tz].map(v => Number(v) || 0);
    const xyz = new Float64Array(raw.length);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < raw.length; i += 3) {
      // Same order as build_shape_from_spec: scale, X/Y/Z rotations, translation.
      const x = raw[i] * scale, y = raw[i+1] * scale, z = raw[i+2] * scale;
      const y1 = cx*y - sx*z, z1 = sx*y + cx*z;
      const x2 = cy*x + sy*z1;
      xyz[i] = cz*x2 - sz*y1 + tx;
      xyz[i+1] = sz*x2 + cz*y1 + ty;
      xyz[i+2] = cy*z1 - sy*x + tz;
      for (let k = 0; k < 3; k++) {
        min[k] = Math.min(min[k], xyz[i+k]);
        max[k] = Math.max(max[k], xyz[i+k]);
      }
    }
    const result = { key, raw, xyz, min, max };
    transformed.set(s, result);
    return result;
  }

  function contains(s, h, v, horizontal = 0, vertical = 1) {
    const mesh = geometry(s);
    if (!mesh) return false;
    const { xyz, min, max } = mesh;
    if (h < min[horizontal] || h > max[horizontal] || v < min[vertical] || v > max[vertical]) return false;
    for (let i = 0; i < xyz.length; i += 9) {
      const ax = xyz[i+horizontal] - h, ay = xyz[i+vertical] - v;
      const bx = xyz[i+3+horizontal] - h, by = xyz[i+3+vertical] - v;
      const cx = xyz[i+6+horizontal] - h, cy = xyz[i+6+vertical] - v;
      const a = ax*by - ay*bx, b = bx*cy - by*cx, c = cx*ay - cy*ax;
      if (a+b+c !== 0 && (Math.min(a,b,c) >= 0 || Math.max(a,b,c) <= 0)) return true;
    }
    return false;
  }

  function draw(ctx, shapes, project, mode, selectedId) {
    if (mode === "off") return;
    const faces = [];
    for (const shape of shapes) {
      if (shape.kind !== "stl") continue;
      const mesh = geometry(shape);
      if (!mesh) continue;
      const p = mesh.xyz;
      const hue = shape.id === selectedId ? 182 : 207;
      for (let i = 0; i < p.length; i += 9) {
        const a = project(p[i], p[i+1], p[i+2]);
        const b = project(p[i+3], p[i+4], p[i+5]);
        const c = project(p[i+6], p[i+7], p[i+8]);
        if (!a || !b || !c) continue;
        const ux = p[i+3]-p[i], uy = p[i+4]-p[i+1], uz = p[i+5]-p[i+2];
        const vx = p[i+6]-p[i], vy = p[i+7]-p[i+1], vz = p[i+8]-p[i+2];
        const nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx;
        const light = Math.abs(0.35*nx - 0.45*ny + 0.82*nz) / (Math.hypot(nx,ny,nz) || 1);
        faces.push({ a, b, c, depth: a.depth + b.depth + c.depth, hue, light });
      }
    }
    if (!faces.length) return;
    ctx.save();
    const wire = mode === "wire";
    if (!wire) faces.sort((a, b) => b.depth - a.depth);
    ctx.lineJoin = "round";
    ctx.lineWidth = wire ? 0.75 : 0.55;
    for (const { a, b, c, hue, light } of faces) {
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.lineTo(c.x, c.y);
      ctx.closePath();
      ctx.strokeStyle = wire ? `hsla(${hue},85%,74%,0.55)` : `hsl(${hue},58%,${30 + 48*light}%)`;
      if (!wire) {
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fill();
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  return { store, geometry, contains, draw, triangulatedOBJ, declaredScale, has: path => meshes.has(path) };
})();
