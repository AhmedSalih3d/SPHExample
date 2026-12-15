"use strict";

// Keep handles a constant size in CSS pixels, independent of the camera zoom.
function createBuilderGizmo({ state, ctx, bounds, project, translate, rotate, scale,
                              snapStep, redraw, refresh, pushUndo, editable = () => true }) {
  let drag = null;
  const colors = ["#ff7878", "#68e5a5", "#66b8ff"];
  const ring = 47;
  const scaleReach = 100;
  const box = [-45, 45];

  function targets() {
    const { shapes, probes } = state.spec;
    const all = state.gizmoScope === "all";
    return [...shapes.filter(s => editable(s) && (all || state.selection?.ids?.includes(s.id) || (state.selection?.kind === "shape" && state.selection.id === s.id))),
      ...probes.filter(p => all || (state.selection?.kind === "probe" && state.selection.id === p.id))];
  }

  function localBasis(shape) {
    const radians = Math.PI / 180;
    const [rx, ry, rz] = shape.kind === "stl"
      ? [shape.rx, shape.ry, shape.rz].map(value => (Number(value) || 0) * radians)
      : [0, 0, Number(shape.angle) || 0];
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const cz = Math.cos(rz), sz = Math.sin(rz);
    // Columns of Rz * Ry * Rx, matching the STL preview.
    return [
      [cz*cy, sz*cy, -sy],
      [cz*sy*sx - sz*cx, sz*sy*sx + cz*cx, cy*sx],
      [cz*sy*cx + sz*sx, sz*sy*cx - cz*sx, cy*cx],
    ];
  }

  function center(items) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const s of items) {
      const b = s.kind ? bounds(s) : { minX: s.x, maxX: s.x, minY: s.y, maxY: s.y, zMin: s.z ?? 0, zMax: s.z ?? 0 };
      [b.minX, b.minY, b.zMin].forEach((v, i) => { lo[i] = Math.min(lo[i], v); });
      [b.maxX, b.maxY, b.zMax].forEach((v, i) => { hi[i] = Math.max(hi[i], v); });
    }
    const p = lo.map((v, i) => (v + hi[i]) / 2);
    if (state.transformPivot) [p[0], p[1]] = [state.transformPivot.x, state.transformPivot.y];
    return p;
  }

  function layout(pane) {
    if (state.tool !== "select" || state.gizmoScope === "off" || state.transformOp || state.draft) return;
    const items = drag?.items || targets();
    if (!items.length) return;
    const pivot = drag ? drag.pivot.map((v, i) => v + drag.delta[i]) : center(items);
    if (!pivot.every(Number.isFinite)) return;
    const origin = project(pane, pivot);
    if (!origin) return;
    const plane = pane.kind === "xz" ? [0, 2] : pane.kind === "yz" ? [1, 2] : [0, 1];
    const local = state.gizmoCoordinates === "local" && items.length === 1 &&
      ["rectangle", "regular_polygon", "stl"].includes(items[0].kind);
    const basis = local ? localBasis(items[0]) : [[1,0,0], [0,1,0], [0,0,1]];
    const axes = [];
    for (const i of pane.kind === "3d" || (local && items[0].kind === "stl") ? [0, 1, 2] : plane) {
      const step = (origin.depth || 1) * 0.0001;
      const direction = basis[i];
      const q = project(pane, pivot.map((v, j) => v + step*direction[j]));
      if (!q) continue;
      const dx = q.x - origin.x, dy = q.y - origin.y;
      const len = Math.hypot(dx, dy);
      if (len > 1e-8) axes.push({ i, direction, x: dx / len, y: dy / len, pixels: len / step });
    }
    // Extruded profiles must remain vertical. Only meshes and points can tilt.
    const canRotate = plane[1] === 1 || items.every(s => !s.kind || s.kind === "stl");
    const canStretch = !local && items.some(s => s.kind) && !items.some(s => s.kind === "stl");
    const planeAxes = plane.map(i => {
      const q = project(pane, pivot.map((v,j) => v + (i === j ? 0.0001 : 0)));
      const x = (q?.x - origin.x) / 0.0001, y = (q?.y - origin.y) / 0.0001;
      return { x, y };
    });
    return { items, pivot, origin, axes, plane, planeAxes, local, canRotate, canStretch };
  }

  function draw(pane) {
    const g = layout(pane);
    if (!g) return;
    ctx.save();
    ctx.translate(g.origin.x, g.origin.y);
    ctx.lineWidth = 2.5;
    ctx.shadowColor = "#020617";
    ctx.shadowBlur = 4;
    if (g.canRotate) {
      ctx.strokeStyle = drag?.mode === "rotate" ? "#fff" : "#fbbf24";
      ctx.beginPath();
      ctx.arc(0, 0, ring, Math.PI - 0.45, Math.PI + 0.45);
      ctx.stroke();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.arc(-ring, 0, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const { i, x, y } of g.axes) {
      ctx.strokeStyle = ctx.fillStyle = colors[i];
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(59*x, 59*y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(72*x, 72*y);
      ctx.lineTo(57*x - 6*y, 57*y + 6*x);
      ctx.lineTo(57*x + 6*y, 57*y - 6*x);
      ctx.fill();
      ctx.fillText((g.local ? "Local " : "") + "XYZ"[i], 81*x, 81*y);
      if (g.canStretch) ctx.fillRect(scaleReach*x - 6, scaleReach*y - 6, 12, 12);
    }
    ctx.strokeStyle = "#c4b5fd";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(...box);
    ctx.stroke();
    ctx.fillStyle = "#c4b5fd";
    ctx.fillRect(box[0] - 6, box[1] - 6, 12, 12);
    ctx.fillStyle = "#fff";
    ctx.beginPath();
    ctx.arc(0, 0, 7, 0, Math.PI * 2);
    ctx.fill();
    if (drag?.label) {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(-70, 67, 140, 21);
      ctx.fillStyle = "#fff";
      ctx.fillText(drag.label, 0, 78);
    }
    ctx.restore();
  }

  function start(pane, pos) {
    const g = layout(pane);
    if (!g) return false;
    const x = pos.x - g.origin.x, y = pos.y - g.origin.y;
    const r = Math.hypot(x, y);
    const handle = g.canStretch && g.axes.find(a => Math.hypot(x - scaleReach*a.x, y - scaleReach*a.y) <= 10);
    const axis = handle || g.axes.find(a => Math.abs(x*a.y - y*a.x) < 7 && x*a.x + y*a.y > 0 && r <= 75);
    let mode;
    if (r <= 10) mode = "move";
    else if (Math.hypot(x - box[0], y - box[1]) <= 11) mode = "scale";
    else if (handle) mode = "stretch";
    else if (axis) mode = "axis";
    else if (g.canRotate && Math.hypot(x + ring, y) <= 9) mode = "rotate";
    else return false;
    drag = { ...g, mode, axis, pos, r, angle: Math.atan2(-y, x), delta: [0, 0, 0],
      originals: structuredClone(g.items) };
    return true;
  }

  // Compose a world-space tilt with the STL's local X, Y, Z Euler rotations.
  function tilt(s, a, b, rad, heading = 0) {
    const e = [s.rx, s.ry, s.rz].map(v => (Number(v) || 0) * Math.PI / 180);
    const rows = [[1,0,0], [0,1,0], [0,0,1]];
    function turn(i, j, t) {
      const c = Math.cos(t), sn = Math.sin(t);
      const u = rows[i], v = rows[j];
      rows[i] = u.map((x, k) => c*x - sn*v[k]);
      rows[j] = v.map((y, k) => sn*u[k] + c*y);
    }
    turn(1, 2, e[0]); turn(2, 0, e[1]); turn(0, 1, e[2]);
    // Align the horizontal guide with X, tilt, then restore its heading.
    turn(0, 1, -heading);
    turn(a, b, rad);
    turn(0, 1, heading);
    const [x, y, z] = rows;
    const cy = Math.hypot(x[0], y[0]);
    const deg = 180 / Math.PI;
    s.rx = cy < 1e-9 ? 0 : Math.atan2(z[1], z[2]) * deg;
    s.ry = Math.atan2(-z[0], cy) * deg;
    s.rz = (cy < 1e-9 ? Math.atan2(-x[1], y[1]) : Math.atan2(y[0], x[0])) * deg;
  }

  function restore() {
    drag.items.forEach((s, i) => {
      for (const key of Object.keys(s)) if (!(key in drag.originals[i])) delete s[key];
      Object.assign(s, drag.originals[i]);
    });
  }

  function move(pos, shift) {
    const d = drag;
    const dx = pos.x - d.pos.x, dy = pos.y - d.pos.y;
    if (!d.moved && Math.hypot(dx, dy) < 2) return;
    d.moved = true;
    const [a, b] = d.plane;
    const [px, py, pz] = d.pivot;
    const x = pos.x - d.origin.x, y = pos.y - d.origin.y;
    const delta = d.delta;
    let rad = 0, factor = 1;
    if (d.mode === "rotate") {
      rad = Math.atan2(-y, x) - d.angle;
      rad = Math.atan2(Math.sin(rad), Math.cos(rad));
      if (shift) rad = Math.round(rad * 12 / Math.PI) * Math.PI / 12;
      d.label = (rad * 180 / Math.PI).toFixed(1) + "°";
    } else if (d.mode === "scale" || d.mode === "stretch") {
      factor = d.mode === "stretch" ? 1 + (dx*d.axis.x + dy*d.axis.y) / scaleReach : Math.hypot(x, y) / d.r;
      if (shift) factor = Math.round(factor * 20) / 20;
      factor = Math.max(0.05, Math.min(20, factor));
      d.label = "× " + factor.toFixed(2);
      if (d.mode === "stretch") d.label = "XYZ"[d.axis.i] + " " + d.label;
    } else {
      const step = shift ? 0 : snapStep();
      const snap = value => step ? Math.round(value / step) * step : value;
      if (d.mode === "axis") {
        const u = d.axis;
        const distance = snap((dx*u.x + dy*u.y) / u.pixels);
        u.direction.forEach((value,i) => { delta[i] = value * distance; });
      } else if (d.local) {
        const [u,v] = d.planeAxes;
        const det = u.x*v.y - u.y*v.x;
        if (!Number.isFinite(det) || Math.abs(det) < 0.01) return;
        delta[a] = snap((dx*v.y - dy*v.x) / det);
        delta[b] = snap((dy*u.x - dx*u.y) / det);
      } else {
        const u = d.axes.find(t => t.i === a), v = d.axes.find(t => t.i === b);
        if (!u || !v) return;
        const det = u.x*v.y - u.y*v.x;
        if (Math.abs(det) < 0.01) return;
        delta[a] = snap((dx*v.y - dy*v.x) / (det*u.pixels));
        delta[b] = snap((dy*u.x - dx*u.y) / (det*v.pixels));
      }
      d.label = Math.hypot(...delta).toFixed(4) + " m";
    }
    restore();
    const is3D = Number(state.spec.dimensions) === 3;
    const [sx, sy, sz] = [0, 1, 2].map(i => d.mode === "stretch" && i !== d.axis.i ? 1 : factor);
    const zAt = z => pz + (z - pz)*sz + delta[2];
    d.items.forEach((s, i) => {
      const orig = d.originals[i];
      if (!s.kind || s.kind === "stl") {
        const keys = s.kind ? ["tx", "ty", "tz"] : ["x", "y", "z"];
        if (d.mode === "stretch") {
          const j = d.axis.i;
          s[keys[j]] = d.pivot[j] + ((orig[keys[j]] ?? 0) - d.pivot[j])*factor;
          return;
        }
        const p = keys.map((k, j) => ((Number(orig[k]) || 0) - d.pivot[j])*factor);
        const c = Math.cos(rad), sn = Math.sin(rad);
        [p[a], p[b]] = [c*p[a] - sn*p[b], sn*p[a] + c*p[b]];
        keys.forEach((k, j) => {
          if (j < 2 || is3D) s[k] = d.pivot[j] + p[j] + delta[j];
        });
        if (s.kind) {
          if (factor !== 1) s.scale = (Number(orig.scale) || 1)*factor;
          if (rad && b === 1) s.rz = (Number(orig.rz) || 0) + rad*180/Math.PI;
          else if (rad) tilt(s, a, b, rad);
        } else if (s.radius != null) s.radius = orig.radius*factor;
      } else {
        if (rad) rotate(s, orig, rad, px, py);
        else if (sx !== 1 || sy !== 1) {
          scale(s, orig, sx, sy, px, py);
          if (d.mode === "stretch" && orig.kind === "polyline") s.thickness = orig.thickness;
        }
        else if (delta[0] || delta[1]) translate(s, delta[0], delta[1]);
        if (is3D && (delta[2] || sz !== 1)) {
          s.zMin = zAt(orig.zMin ?? 0);
          s.zMax = zAt(orig.zMax ?? 0.4);
        }
        if (orig.waterLevel != null && (is3D ? sz !== 1 || delta[2] : sy !== 1 || delta[1]))
          s.waterLevel = is3D ? zAt(orig.waterLevel) : py + (orig.waterLevel - py)*sy + delta[1];
      }
    });
    redraw();
  }

  function finish(commit) {
    if (!drag) return;
    const d = drag;
    const changed = commit && d.moved && JSON.stringify(d.items) !== JSON.stringify(d.originals);
    const result = changed && d.items.map(s => ({ ...s }));
    restore();
    drag = null;
    if (changed) {
      pushUndo();
      d.items.forEach((s, i) => Object.assign(s, result[i]));
      refresh();
    } else redraw();
  }
  return { draw, start, move, finish, tilt, get active() { return !!drag; } };
}
