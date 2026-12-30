"use strict";

(() => {
  // ---------------------------------------------------------------------------
  // Constants & Color Palettes
  // ---------------------------------------------------------------------------
  const RULER_LEFT = 42;
  const RULER_BOTTOM = 24;

  const TYPE_COLORS = {
    Fixed:    { fill: "rgba(148, 163, 184, 0.24)", highlightFill: "rgba(148, 163, 184, 0.46)", stroke: "#94a3b8", dot: "#94a3b8", code: 2 },
    Fluid:    { fill: "rgba(56, 189, 248, 0.22)",  highlightFill: "rgba(56, 189, 248, 0.44)",  stroke: "#38bdf8", dot: "#38bdf8", code: 1 },
    Moving:   { fill: "rgba(245, 158, 11, 0.24)",  highlightFill: "rgba(245, 158, 11, 0.48)",  stroke: "#f59e0b", dot: "#f59e0b", code: 3 },
    Floating: { fill: "rgba(244, 63, 94, 0.25)",   highlightFill: "rgba(244, 63, 94, 0.48)",   stroke: "#f43f5e", dot: "#f43f5e", code: 4 },
  };
  const TYPE_CODE_TO_COLOR = {
    1: "#38bdf8", // Fluid
    2: "#94a3b8", // Fixed
    3: "#f59e0b", // Moving
    4: "#f43f5e", // Floating
    5: "#c084fc", // Frozen
  };
  const GROUP_PALETTE = [
    "#38bdf8", "#94a3b8", "#f59e0b", "#f43f5e", "#22c55e",
    "#a855f7", "#2dd4bf", "#fb7185", "#facc15", "#60a5fa",
  ];
  const PROBE_COLORS = {
    pressure: "#c084fc",
    velocity: "#22d3ee",
    water_column: "#4ade80",
  };

  // Compact Turbo colormap LUT (16 stops, interpolated linearly)
  const TURBO_STOPS = [
    [48, 18, 59], [68, 84, 196], [66, 148, 255], [26, 200, 224],
    [35, 232, 148], [134, 248, 70], [220, 228, 36], [254, 168, 32],
    [239, 90, 17], [186, 30, 5], [122, 4, 3],
  ];

  function turboColor(t) {
    const c = Math.max(0, Math.min(1, t));
    const scaled = c * (TURBO_STOPS.length - 1);
    const i0 = Math.floor(scaled);
    const i1 = Math.min(TURBO_STOPS.length - 1, i0 + 1);
    const f = scaled - i0;
    const a = TURBO_STOPS[i0];
    const b = TURBO_STOPS[i1];
    const r = Math.round(a[0] + (b[0] - a[0]) * f);
    const g = Math.round(a[1] + (b[1] - a[1]) * f);
    const bl = Math.round(a[2] + (b[2] - a[2]) * f);
    return `rgb(${r},${g},${bl})`;
  }

  // ---------------------------------------------------------------------------
  // Application State
  // ---------------------------------------------------------------------------
  const state = {
    spec: makeDefaultSpec(),
    templates: [],
    discretization: null,
    discretizing: false,
    discretizeMs: 0,
    discretizeAbort: null,
    discretizeTimer: null,
    dxScaleAnchor: null,
    lastScriptFilename: "CustomSPHCase.jl",
    lastScriptText: "",

    tool: "select", // select | rectangle | polygon | polyline | circle | probe
    selection: null, // Single shape/probe by id, or a group in selection order.
    box: null,
    hover: null,

    // Camera (world meters -> screen pixels; +Y goes UP)
    cam: {
      cx: 0.8,
      cy: 0.5,
      scale: 320, // pixels per meter
    },
    // 3D Multi-View & Elevation / Orbit Cameras
    viewMode: "xy", // "xy" | "xz" | "yz" | "3d" | "split"
    camXZ: { cx: 0.8, cy: 0.25, scale: 320 },
    camYZ: { cx: 0.4, cy: 0.25, scale: 320 },
    orbit: {
      target: [0.8, 0.4, 0.2],
      yaw: -0.68,
      pitch: 0.48,
      dist: 2.6,
      fov: 42,
    },
    orbitDrag: null,
    elevDrag: null,
    defaultZMin: 0.0,
    defaultZMax: 0.4,
    defaultProbeZ: 0.1,

    // Display & grid options
    snapEnabled: true,
    snapMode: "dx",
    autoDiscretize: true,
    colorMode: "type", // type | group | pressure | completeness
    showOutlines: true,
    showParticles: true,
    showGhosts: true,
    showProbes: true,
    highlightShapes: false,
    dotSize: 3.0,

    // Interactive drawing / dragging
    spaceDown: false,
    panning: false,
    panStart: null,
    dragOp: null, // { kind, ... }
    draft: null,  // active shape being drawn
    transformPivot: null, // { x, y } | null (null => shape bbox center)
    transformOp: null, // { kind: "rotate"|"scale"|"scale_xy"|"pick_pivot", ... } | null
    pieMenu: { open: false, x: 0, y: 0, wx: 0, wy: 0 },
    cursorWorld: { x: 0, y: 0 },
    cursorSnapped: { x: 0, y: 0 },
    cursorInCanvas: false,

    // CAD drawing tool options
    filletRadius: 0.08,
    filletSegments: 8,
    chamferDist: 0.08,
    cutoutKind: "rect", // "rect" | "circle"
    regPolySides: 6,
    arcSweepDeg: 90,
    arcSegments: 24,
    measureLine: null, // { x0, y0, x1, y1 } | null
    measureSnap: "grid",

    // Undo/Redo history
    undoStack: [],
    redoStack: [],

    // Live run status polling
    statusPollTimer: null,
    liveRunning: false,
  };

  function defaultIsphSpec() {
    return {
      rtol: 1e-3,
      maxiter: 150,
      free_surface: false,
      free_surface_detection: "kernel_sum",
      free_surface_threshold: 0.75,
      free_surface_lambda_low: 0.20,
      free_surface_lambda_high: 0.75,
      density_invariant: false,
      density_relaxation: 0.01,
      boundary_pressure_bc: "neumann",
      pressure_gradient: "symmetric",
      preconditioner: "auto",
      pcg_check_every: 8,
      kernel_gradient_renormalization: false,
      renormalization_min_eigenvalue: 0.25,
      shifting_strength: 0.5,
      max_shift_fraction: 0.05,
    };
  }

  function ensureIsphSpec(sp = state.spec) {
    const d = defaultIsphSpec();
    if (!sp.isph || typeof sp.isph !== "object") {
      sp.isph = d;
      return sp.isph;
    }
    const isph = sp.isph;
    if (isph.rtol == null) isph.rtol = d.rtol;
    if (isph.maxiter == null) isph.maxiter = isph.maxIter ?? d.maxiter;
    if (isph.free_surface == null) isph.free_surface = Boolean(isph.freeSurface ?? d.free_surface);
    if (isph.free_surface_detection == null) isph.free_surface_detection = isph.freeSurfaceDetection ?? d.free_surface_detection;
    if (isph.free_surface_threshold == null) isph.free_surface_threshold = isph.freeSurfaceThreshold ?? d.free_surface_threshold;
    if (isph.free_surface_lambda_low == null) isph.free_surface_lambda_low = isph.freeSurfaceLambdaLow ?? d.free_surface_lambda_low;
    if (isph.free_surface_lambda_high == null) isph.free_surface_lambda_high = isph.freeSurfaceLambdaHigh ?? d.free_surface_lambda_high;
    if (isph.density_invariant == null) isph.density_invariant = Boolean(isph.densityInvariant ?? isph.free_surface);
    if (isph.density_relaxation == null) isph.density_relaxation = isph.densityRelaxation ?? d.density_relaxation;
    if (isph.boundary_pressure_bc == null) isph.boundary_pressure_bc = isph.boundaryPressureBC ?? isph.boundaryPressureBc ?? d.boundary_pressure_bc;
    if (isph.pressure_gradient == null) isph.pressure_gradient = isph.pressureGradient ?? d.pressure_gradient;
    if (isph.preconditioner == null) isph.preconditioner = d.preconditioner;
    if (isph.pcg_check_every == null) isph.pcg_check_every = isph.pcgCheckEvery ?? d.pcg_check_every;
    if (isph.kernel_gradient_renormalization == null) isph.kernel_gradient_renormalization = Boolean(isph.kernelGradientRenormalization ?? d.kernel_gradient_renormalization);
    if (isph.renormalization_min_eigenvalue == null) isph.renormalization_min_eigenvalue = isph.renormalizationMinEigenvalue ?? d.renormalization_min_eigenvalue;
    if (isph.shifting_strength == null) isph.shifting_strength = isph.shiftingStrength ?? d.shifting_strength;
    if (isph.max_shift_fraction == null) isph.max_shift_fraction = isph.maxShiftFraction ?? d.max_shift_fraction;
    return isph;
  }

  function setTimeStepping(mode) {
    if (mode === "ISPHTimeStepping") {
      // Remember the inactive integrator across solver changes and undo/redo.
      state.spec.wcsphTimeStepping = $("selTimeStepping").value;
      ensureIsphSpec();
    }
    state.spec.timeStepping = mode;
  }

  function makeDefaultSpec() {
    return {
      simulationName: "DamBreak2D",
      dimensions: 2,
      floatType: "Float32",
      dx: 0.02,
      simulationTime: 1.6,
      outputTimes: 0.01,
      saveLocation: "",
      constants: {
        rho0: 1000.0,
        g: 9.81,
        c0: 35.0,
        gamma: 7.0,
        CFL: 0.2,
        deltaPhi: 0.1,
        backgroundPressure: 0.0,
      },
      kernel: { type: "WendlandC2", hMode: "factor", hFactor: 1.3, h: null },
      boundaryMode: "SimpleMDBC",
      viscosity: {
        type: "ArtificialViscosity",
        alpha: 0.02,
        boundaryFactor: 1.0,
        nu0Mode: "nu0",
        nu0: 1e-6,
        reynolds: 100.0,
        characteristicVelocity: 1.0,
        characteristicLength: 1.0,
        smagorinsky: 0.12,
        blin: 0.0066,
      },
      densityDiffusion: { type: "LinearDensityDiffusion" },
      shiftingMode: "NoShifting",
      timeStepping: "SymplecticTimeStepping",
      isph: defaultIsphSpec(),
      gpu: {
        dualGPU: false,
        cellSubdivision: 1,
        xCellSubdivision: 4,
        rebuildSkin: 0.0,
        useGraph: true,
        doublePosition: false,
        originShift: true,
        tensileInstabilityControl: false,
        boundaryForces: false,
        timestepDiagnosticsEvery: 0,
        exportSingleVTKHDF: true,
        exportGridCells: false,
        outputVariables: ["Velocity", "Pressure", "Density", "Type", "GroupMarker"],
      },
      shapes: [
        {
          id: "tank", name: "Tank", type: "Fixed", groupMarker: 1, kind: "polyline",
          points: [[0.0, 1.0], [0.0, 0.0], [1.6, 0.0], [1.6, 1.0]],
          thickness: 0.06, side: "right", closed: false,
          sampling: "lattice", includeSurface: true, offset: 0.0,
          zMin: 0.0, zMax: 0.4, hydrostatic: false, waterLevel: null,
        },
        {
          id: "water", name: "WaterColumn", type: "Fluid", groupMarker: 2, kind: "rectangle",
          x: 0.0, y: 0.0, width: 0.6, height: 0.3, angle: 0.0, centered: false,
          sampling: "lattice", includeSurface: false, offset: 0.0,
          zMin: 0.0, zMax: 0.4, hydrostatic: true, waterLevel: null,
        },
      ],
      probes: [
        { id: "p1", name: "P1_Wall", probeType: "pressure", x: 1.56, y: 0.06, z: 0.0, radius: null },
        { id: "h1", name: "H1_Mid", probeType: "water_column", x: 0.9, y: 0.0, z: 0.0, radius: null },
      ],
    };
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function makeId(prefix) {
    return `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
  }

  function roundCoord(v) {
    return Math.round(v * 1e6) / 1e6;
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let i = 0;
    let val = bytes;
    while (val >= 1024 && i < units.length - 1) {
      val /= 1024;
      i++;
    }
    return `${val.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function formatNumber(n) {
    if (n === null || n === undefined || !Number.isFinite(n)) return "--";
    return Math.round(n).toLocaleString("en-US");
  }

  // ---------------------------------------------------------------------------
  // DOM References
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const canvas = $("gridCanvas");
  const ctx = canvas.getContext("2d");
  let gizmo;
  const canvasStage = $("canvasStage");

  // ---------------------------------------------------------------------------
  // Toast Notifications
  // ---------------------------------------------------------------------------
  function showToast(htmlMsg, level = "info", durationMs = 4500) {
    const container = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast toast-${level}`;
    el.innerHTML = `<div>${htmlMsg}</div><button class="act-btn" title="Dismiss">✕</button>`;
    const closeBtn = el.querySelector("button");
    const dismiss = () => {
      if (el.parentNode) el.parentNode.removeChild(el);
    };
    closeBtn.addEventListener("click", dismiss);
    container.appendChild(el);
    if (durationMs > 0) setTimeout(dismiss, durationMs);
    return el;
  }

  // ---------------------------------------------------------------------------
  // Undo / Redo
  // ---------------------------------------------------------------------------
  function pushUndo() {
    state.undoStack.push(deepClone(state.spec));
    if (state.undoStack.length > 60) state.undoStack.shift();
    state.redoStack.length = 0;
    updateUndoButtons();
  }

  function updateUndoButtons() {
    $("btnUndo").disabled = state.undoStack.length === 0;
    $("btnRedo").disabled = state.redoStack.length === 0;
  }

  function performUndo() {
    if (state.undoStack.length === 0) return;
    state.redoStack.push(deepClone(state.spec));
    state.spec = state.undoStack.pop();
    syncAllUIFromSpec();
    updateUndoButtons();
    renderCanvas();
    scheduleDiscretize();
  }

  function performRedo() {
    if (state.redoStack.length === 0) return;
    state.undoStack.push(deepClone(state.spec));
    state.spec = state.redoStack.pop();
    syncAllUIFromSpec();
    updateUndoButtons();
    renderCanvas();
    scheduleDiscretize();
  }

  // ---------------------------------------------------------------------------
  // Coordinate Transforms & Snapping
  // ---------------------------------------------------------------------------
  let viewWidth = 800;
  let viewHeight = 600;

  function resizeCanvas() {
    const rect = canvasStage.getBoundingClientRect();
    viewWidth = Math.max(100, Math.floor(rect.width));
    viewHeight = Math.max(100, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(viewWidth * dpr);
    canvas.height = Math.round(viewHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    renderCanvasNow();
  }

  function activeViewMode() {
    return Number(state.spec.dimensions) === 3 ? state.viewMode : "xy";
  }

  function getPaneRects() {
    const mode = activeViewMode();
    if (mode === "split") {
      const splitX = Math.floor(viewWidth * 0.52);
      const splitY = Math.floor(viewHeight * 0.54);
      return [
        { kind: "xy", x: 0, y: 0, w: splitX, h: viewHeight },
        { kind: "3d", x: splitX, y: 0, w: viewWidth - splitX, h: splitY },
        { kind: "xz", x: splitX, y: splitY, w: viewWidth - splitX, h: viewHeight - splitY },
      ];
    }
    return [{ kind: mode, x: 0, y: 0, w: viewWidth, h: viewHeight }];
  }

  function getXYPaneRect() {
    const panes = getPaneRects();
    return panes.find((p) => p.kind === "xy") || { kind: "xy", x: 0, y: 0, w: viewWidth, h: viewHeight };
  }

  function paneAt(sx, sy) {
    const panes = getPaneRects();
    for (const p of panes) {
      if (sx >= p.x && sx <= p.x + p.w && sy >= p.y && sy <= p.y + p.h) return p;
    }
    return panes[0];
  }

  function plotCenter() {
    const p = getXYPaneRect();
    return {
      ox: p.x + RULER_LEFT + (p.w - RULER_LEFT) * 0.5,
      oy: p.y + (p.h - RULER_BOTTOM) * 0.5,
    };
  }

  function worldToScreen(wx, wy) {
    const { ox, oy } = plotCenter();
    return {
      x: ox + (wx - state.cam.cx) * state.cam.scale,
      y: oy - (wy - state.cam.cy) * state.cam.scale,
    };
  }

  function screenToWorld(sx, sy) {
    const { ox, oy } = plotCenter();
    return {
      x: state.cam.cx + (sx - ox) / state.cam.scale,
      y: state.cam.cy - (sy - oy) / state.cam.scale,
    };
  }

  function currentSnapStep() {
    if (!state.snapEnabled || state.snapMode === "0") return 0;
    const dx = Math.max(1e-5, Number(state.spec.dx) || 0.02);
    if (state.snapMode === "dx") return dx;
    if (state.snapMode === "0.5dx") return 0.5 * dx;
    const v = parseFloat(state.snapMode);
    return Number.isFinite(v) && v > 0 ? v : 0;
  }

  function snapWorld(wx, wy) {
    const step = currentSnapStep();
    if (!step) return { x: roundCoord(wx), y: roundCoord(wy) };
    return {
      x: roundCoord(Math.round(wx / step) * step),
      y: roundCoord(Math.round(wy / step) * step),
    };
  }

  // Use one target resolver for hover, press, drag and release. A pixel
  // tolerance keeps geometry easy to acquire at different zoom levels.
  function visibleGuides() {
    const lines = state.spec.constructionLines;
    if (!Array.isArray(lines) || !$("showGuides").checked) return [];
    return lines.filter(g => g && [g.x0,g.y0,g.x1,g.y1].every(Number.isFinite) &&
      Math.hypot(g.x1-g.x0, g.y1-g.y0) > 1e-10);
  }

  function drawGuide(g, draft = false) {
    const a = worldToScreen(g.x0, g.y0), b = worldToScreen(g.x1, g.y1);
    const length = Math.hypot(b.x-a.x, b.y-a.y);
    if (!length) return;
    const dx = (b.x-a.x)/length, dy = (b.y-a.y)/length;
    const t = (viewWidth/2-a.x)*dx + (viewHeight/2-a.y)*dy;
    const span = Math.hypot(viewWidth, viewHeight);
    ctx.save();
    ctx.strokeStyle = draft ? "#facc15" : "#67e8f9";
    ctx.setLineDash([9, 5, 2, 5]);
    ctx.beginPath();
    ctx.moveTo(a.x+(t-span)*dx, a.y+(t-span)*dy);
    ctx.lineTo(a.x+(t+span)*dx, a.y+(t+span)*dy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeRect(a.x-3, a.y-3, 6, 6);
    ctx.restore();
  }

  function measurePoint(x, y, bypass = false, mode = state.measureSnap) {
    if (bypass || mode === "free") return { x, y };
    const geometry = mode === "geometry" || mode === "both";
    const guides = state.tool === "measure" && !geometry ? [] : visibleGuides();
    if (geometry || guides.length) {
      const tolerance = 9 / state.cam.scale;
      let point = null, edge = null;
      const nearby = [];
      const draft = state.draft;
      const origin = draft?.points?.at(-1) ?? (draft && [draft.x0 ?? draft.cx, draft.y0 ?? draft.cy]);
      function consider(px, py, target) {
        const distance = Math.hypot(x - px, y - py);
        if (distance <= tolerance && (!point || distance < point.distance)) {
          point = { x: px, y: py, target, distance };
        }
      }
      function segment(a, b, guide = false) {
        if (!guide) consider(a[0], a[1], "Vertex");
        if (!guide) consider((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, "Midpoint");
        const hit = guide ? { qx: a[0], qy: a[1], dist: Math.hypot(x - a[0], y - a[1]) }
                          : distToSegment(x, y, a[0], a[1], b[0], b[1]);
        if (hit.dist > tolerance) return;
        // Only nearby segments can intersect within the pixel tolerance.
        const ux = b[0] - a[0], uy = b[1] - a[1];
        for (const [q, vx, vy, infinite] of nearby) {
          const det = ux * vy - uy * vx;
          if (Math.abs(det) < 1e-14) continue;
          const dx = q[0] - a[0], dy = q[1] - a[1];
          const t = (dx * vy - dy * vx) / det, u = (dx * uy - dy * ux) / det;
          if ((guide || (t > 0 && t < 1)) && (infinite || (u > 0 && u < 1))) consider(a[0] + t * ux, a[1] + t * uy, "Intersection");
        }
        nearby.push([a, ux, uy, guide]);
        if (origin) {
          const t = ((origin[0] - a[0]) * ux + (origin[1] - a[1]) * uy) / (ux * ux + uy * uy);
          if (guide || (t > 0 && t < 1)) consider(a[0] + t * ux, a[1] + t * uy, "Perpendicular");
        }
        if (!edge || hit.dist < edge.distance) {
          edge = { x: hit.qx, y: hit.qy, target: guide ? "Guide" : "Edge", distance: hit.dist };
        }
      }
      for (const {x0, y0, x1, y1} of guides) {
        const length = Math.hypot(x1-x0, y1-y0);
        const ux = (x1-x0)/length, uy = (y1-y0)/length;
        const t = (x-x0)*ux + (y-y0)*uy;
        const px = x0+t*ux, py = y0+t*uy;
        segment([px, py], [px+ux, py+uy], true);
        consider(x0, y0, "Anchor");
      }
      if (geometry) for (const s of state.spec.shapes) {
        if (!visibleRegion(s)) continue;
        if (s.kind === "polyline" && s.points?.length) {
          for (const [i, pt] of s.points.entries()) {
            consider(...pt, "Vertex");
            if (i) segment(s.points[i - 1], pt);
          }
        }
        if (s.kind === "circle" || s.kind === "regular_polygon") consider(s.cx, s.cy, "Center");
        if (s.kind === "circle") {
          // Project onto the real circle, independent of preview tessellation.
          const dx = x - s.cx, dy = y - s.cy;
          const r = Math.hypot(dx, dy), distance = Math.abs(r - s.radius);
          if (r > 0 && distance <= tolerance && (!edge || distance < edge.distance)) {
            edge = { x: s.cx + dx*s.radius/r, y: s.cy + dy*s.radius/r, target: "Circle", distance };
          }
          continue;
        }
        for (const ring of shapePreviewRings(s)) {
          for (let i = 0; i < ring.length; i++) segment(ring[i], ring[(i + 1) % ring.length]);
        }
      }
      if (geometry && state.showProbes) {
        for (const p of state.spec.probes) consider(p.x, p.y, "Probe");
      }
      if (point || edge) return point || edge;
    }
    if (mode !== "geometry" && currentSnapStep()) return { ...snapWorld(x, y), target: "Grid" };
    return { x, y };
  }

  function updateSnapStatus() {
    const step = currentSnapStep();
    $("stSnap").textContent = step > 0 ? `Snap: ${step < 0.01 ? step.toFixed(4) : step.toFixed(3).replace(/0+$/, "").replace(/\.$/, "")} m` : "Snap: Off";
  }

  function fitToGeometry() {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    const expand = (x, y) => {
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    };
    const expandZ = (z) => {
      if (!Number.isFinite(z)) return;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    };

    if (state.spec.inlet?.mode === "ports") {
      for (const side of ["in","out"]) {
        const { front, back } = portGeometry(state.spec.inlet,side);
        for (const [x,y,z] of [...front,...back]) {
          expand(x,y);
          expandZ(z);
        }
      }
    }

    for (const s of state.spec.shapes) {
      if (s.kind === "stl") {
        const bounds = shapeAxisBounds(s);
        expand(bounds.minX, bounds.minY);
        expand(bounds.maxX, bounds.maxY);
        expandZ(bounds.zMin);
        expandZ(bounds.zMax);
        continue;
      }
      const rings = shapePreviewRings(s);
      for (const ring of rings) {
        for (const pt of ring) expand(pt[0], pt[1]);
      }
      expandZ(Number(s.zMin ?? 0));
      expandZ(Number(s.zMax ?? 0.4));
    }
    for (const p of state.spec.probes) {
      expand(p.x, p.y);
      expandZ(Number(p.z ?? 0));
    }

    if (!Number.isFinite(minX)) {
      minX = 0; minY = 0; maxX = Number(state.spec.dimensions) === 3 ? 2.0 : 4.0; maxY = Number(state.spec.dimensions) === 3 ? 1.0 : 3.0;
    }
    if (!Number.isFinite(minZ)) {
      minZ = 0; maxZ = 0.8;
    }
    const spanX = Math.max(maxX - minX, 0.25);
    const spanY = Math.max(maxY - minY, 0.25);
    const spanZ = Math.max(maxZ - minZ, 0.25);

    const xyPane = getXYPaneRect();
    const padW = Math.max(80, xyPane.w - RULER_LEFT - 40);
    const padH = Math.max(80, xyPane.h - RULER_BOTTOM - 50);
    state.cam.cx = 0.5 * (minX + maxX);
    state.cam.cy = 0.5 * (minY + maxY);
    state.cam.scale = Math.max(12, Math.min(4000, Math.min(padW / (spanX * 1.28), padH / (spanY * 1.28))));

    // Fit X-Z and Y-Z elevation cameras
    const panes = getPaneRects();
    const xzPane = panes.find((p) => p.kind === "xz") || { w: viewWidth, h: viewHeight };
    const xzW = Math.max(80, xzPane.w - RULER_LEFT - 36);
    const xzH = Math.max(80, xzPane.h - RULER_BOTTOM - 40);
    state.camXZ.cx = 0.5 * (minX + maxX);
    state.camXZ.cy = 0.5 * (minZ + maxZ);
    state.camXZ.scale = Math.max(12, Math.min(4000, Math.min(xzW / (spanX * 1.3), xzH / (spanZ * 1.35))));

    const yzW = Math.max(80, viewWidth - RULER_LEFT - 36);
    const yzH = Math.max(80, viewHeight - RULER_BOTTOM - 40);
    state.camYZ.cx = 0.5 * (minY + maxY);
    state.camYZ.cy = 0.5 * (minZ + maxZ);
    state.camYZ.scale = Math.max(12, Math.min(4000, Math.min(yzW / (spanY * 1.3), yzH / (spanZ * 1.35))));

    // Fit 3D orbit camera
    state.orbit.target = [0.5 * (minX + maxX), 0.5 * (minY + maxY), 0.5 * (minZ + maxZ)];
    const diag = Math.hypot(spanX, spanY, spanZ);
    state.orbit.dist = Math.max(0.4, diag * 1.45);

    renderCanvas();
  }

  // ---------------------------------------------------------------------------
  // 2D Geometry & Mitred Polyline Wall Preview Helpers
  // ---------------------------------------------------------------------------
  const pendingMeshes = new Map();
  async function loadMeshPreview(s) {
    const path = s.path;
    if (!path || BuilderSTL.has(path)) return;
    if (!pendingMeshes.has(path)) {
      pendingMeshes.set(path, fetch("/api/builder/upload_stl", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      }).then(async response => {
        const data = await response.json();
        if (!response.ok) throw Error(data.error || "Could not read STL");
        BuilderSTL.store(data, path);
        return data;
      }).finally(() => pendingMeshes.delete(path)));
    }
    try {
      const data = await pendingMeshes.get(path);
      if (!state.spec.shapes.includes(s) || s.path !== path) return;
      s.stlBounds = data.bounds;
      s.triangleCount = data.triangleCount;
      renderInspector();
      fitToGeometry();
    } catch (err) {
      if (s.path === path && state.spec.shapes.includes(s)) showToast(escapeHtml(err.message), "error");
    }
  }

  function drawMeshes(project) {
    BuilderSTL.draw(ctx, state.spec.shapes, project, $("stlDisplay").value, state.selection?.id);
  }

  function shapePreviewRings(s) {
    if (s.kind === "stl") {
      return [];
    }
    if (s.kind === "rectangle") {
      const x = Number(s.x) || 0;
      const y = Number(s.y) || 0;
      const w = Math.max(1e-6, Number(s.width) || 0.1);
      const h = Math.max(1e-6, Number(s.height) || 0.1);
      const ang = Number(s.angle) || 0;
      const anchorX = x, anchorY = y;
      const x0 = s.centered ? x - w / 2 : x;
      const y0 = s.centered ? y - h / 2 : y;
      const pts = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]];
      if (Math.abs(ang) > 1e-9) {
        const c = Math.cos(ang), sn = Math.sin(ang);
        return [pts.map(([px, py]) => [
          anchorX + c * (px - anchorX) - sn * (py - anchorY),
          anchorY + sn * (px - anchorX) + c * (py - anchorY),
        ])];
      }
      return [pts];
    }
    if (s.kind === "circle") {
      const cx = Number(s.cx) || 0;
      const cy = Number(s.cy) || 0;
      const r = Math.max(1e-6, Number(s.radius) || 0.1);
      const segs = Math.max(12, Math.min(96, Number(s.segments || s.n) || 48));
      const pts = [];
      for (let i = 0; i < segs; i++) {
        const a = (2 * Math.PI * i) / segs;
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      return [pts];
    }
    if (s.kind === "regular_polygon") {
      const cx = Number(s.cx) || 0;
      const cy = Number(s.cy) || 0;
      const r = Math.max(1e-6, Number(s.radius) || 0.1);
      const sides = Math.max(3, Number(s.sides) || 6);
      const ang = Number(s.angle) || 0;
      const pts = [];
      for (let i = 0; i < sides; i++) {
        const a = ang + (2 * Math.PI * i) / sides;
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      return [pts];
    }
    if (s.kind === "polygon") {
      const verts = Array.isArray(s.vertices) ? s.vertices : [];
      if (verts.length < 2) return [];
      const rings = [verts];
      if (Array.isArray(s.holes)) {
        for (const h of s.holes) {
          if (Array.isArray(h) && h.length >= 3) rings.push(h);
        }
      }
      return rings;
    }
    if (s.kind === "polyline") {
      return computePolylineWallRings(s.points || [], Number(s.thickness) || 0.04, s.side || "right", Boolean(s.closed));
    }
    return [];
  }

  function signedArea2D(ring) {
    let a = 0;
    for (let i = 0; i < ring.length; i++) {
      const p = ring[i];
      const q = ring[(i + 1) % ring.length];
      a += p[0] * q[1] - q[0] * p[1];
    }
    return 0.5 * a;
  }

  function offsetPathJS(pts, dist, closed) {
    const n = pts.length;
    if (n < 2) return pts.slice();
    if (Math.abs(dist) < 1e-12) return pts.map((p) => [p[0], p[1]]);
    const edgeCount = closed ? n : n - 1;
    const dirs = [];
    for (let i = 0; i < edgeCount; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % n];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const len = Math.hypot(dx, dy) || 1;
      dirs.push([dx / len, dy / len]);
    }
    const leftN = (u) => [-u[1], u[0]];
    const out = [];
    for (let i = 0; i < n; i++) {
      if (!closed && i === 0) {
        const nm = leftN(dirs[0]);
        out.push([pts[0][0] + dist * nm[0], pts[0][1] + dist * nm[1]]);
      } else if (!closed && i === n - 1) {
        const nm = leftN(dirs[edgeCount - 1]);
        out.push([pts[n - 1][0] + dist * nm[0], pts[n - 1][1] + dist * nm[1]]);
      } else {
        const u1 = dirs[(i - 1 + edgeCount) % edgeCount];
        const u2 = dirs[i];
        const n1 = leftN(u1), n2 = leftN(u2);
        const denom = 1 + n1[0] * n2[0] + n1[1] * n2[1];
        if (denom < 1e-4) {
          out.push([pts[i][0] + dist * n1[0], pts[i][1] + dist * n1[1]]);
        } else {
          const mx = (n1[0] + n2[0]) / denom;
          const my = (n1[1] + n2[1]) / denom;
          const mlen = Math.hypot(mx, my);
          if (mlen > 4.0) {
            out.push([pts[i][0] + dist * n1[0], pts[i][1] + dist * n1[1]]);
            out.push([pts[i][0] + dist * n2[0], pts[i][1] + dist * n2[1]]);
          } else {
            out.push([pts[i][0] + dist * mx, pts[i][1] + dist * my]);
          }
        }
      }
    }
    return out;
  }

  function computePolylineWallRings(rawPts, thickness, side, closed) {
    if (!Array.isArray(rawPts) || rawPts.length < 2) return [];
    const pts = [];
    for (const p of rawPts) {
      if (!pts.length || Math.hypot(p[0] - pts[pts.length - 1][0], p[1] - pts[pts.length - 1][1]) > 1e-9) {
        pts.push([Number(p[0]), Number(p[1])]);
      }
    }
    if (pts.length < (closed ? 3 : 2)) return [];
    const t = Math.max(1e-5, thickness);
    const s = String(side || "right").toLowerCase();

    if (closed) {
      const ccw = signedArea2D(pts) >= 0;
      let dLo = 0, dHi = 0;
      if (s === "outward") {
        dLo = 0; dHi = ccw ? -t : t;
      } else if (s === "inward") {
        dLo = 0; dHi = ccw ? t : -t;
      } else if (s === "left") {
        dLo = 0; dHi = t;
      } else if (s === "right") {
        dLo = -t; dHi = 0;
      } else {
        dLo = -t / 2; dHi = t / 2;
      }
      const rA = offsetPathJS(pts, dLo, true);
      const rB = offsetPathJS(pts, dHi, true);
      return Math.abs(signedArea2D(rA)) >= Math.abs(signedArea2D(rB)) ? [rA, rB] : [rB, rA];
    } else {
      let dLo = -t, dHi = 0;
      if (s === "left") { dLo = 0; dHi = t; }
      else if (s === "both" || s === "center") { dLo = -t / 2; dHi = t / 2; }
      const right = offsetPathJS(pts, dLo, false);
      const left = offsetPathJS(pts, dHi, false);
      return [right.concat(left.slice().reverse())];
    }
  }

  function pointInRing(px, py, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const xi = ring[i][0], yi = ring[i][1];
      const xj = ring[j][0], yj = ring[j][1];
      if (((yi > py) !== (yj > py)) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }

  function pointInShape(wx, wy, s) {
    if (s.kind === "stl") return $("stlDisplay").value !== "off" && BuilderSTL.contains(s, wx, wy);
    const rings = shapePreviewRings(s);
    if (!rings.length) return false;
    const inOuter = pointInRing(wx, wy, rings[0]);
    if (!inOuter) return false;
    for (let k = 1; k < rings.length; k++) {
      if (pointInRing(wx, wy, rings[k])) return false;
    }
    return true;
  }

  function distToSegment(px, py, ax, ay, bx, by) {
    const abx = bx - ax, aby = by - ay;
    const ab2 = abx * abx + aby * aby;
    const t = ab2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby) / ab2)) : 0;
    const qx = ax + t * abx, qy = ay + t * aby;
    return { dist: Math.hypot(px - qx, py - qy), qx, qy, t };
  }

  function resizeRectangle(s, original, index, cursor, minimum) {
    // Project the pointer into the local frame about the stationary corner.
    const [x, y] = shapePreviewRings(original)[0][(index + 2) % 4];
    const c = Math.cos(original.angle || 0), sn = Math.sin(original.angle || 0);
    const u = c * (cursor.x - x) + sn * (cursor.y - y);
    const v = c * (cursor.y - y) - sn * (cursor.x - x);
    s.width = roundCoord(Math.max(minimum, Math.abs(u)));
    s.height = roundCoord(Math.max(minimum, Math.abs(v)));
    const du = (u < 0 ? -1 : 0) * s.width + (s.centered ? s.width / 2 : 0);
    const dv = (v < 0 ? -1 : 0) * s.height + (s.centered ? s.height / 2 : 0);
    s.x = roundCoord(x + c * du - sn * dv);
    s.y = roundCoord(y + sn * du + c * dv);
  }

  function getShapeHandles(s) {
    if (s.kind === "rectangle") {
      return shapePreviewRings(s)[0].map(([wx, wy], i) => ({
        key: ["bl", "br", "tr", "tl"][i], wx, wy, idx: i,
      }));
    }
    if (s.kind === "circle" || s.kind === "regular_polygon") {
      const cx = Number(s.cx) || 0, cy = Number(s.cy) || 0, r = Number(s.radius) || 0.1;
      return [
        { key: "center", wx: cx, wy: cy },
        { key: "radius", wx: cx + r, wy: cy },
      ];
    }
    if (s.kind === "polygon") {
      return (s.vertices || []).map((v, idx) => ({ key: `v_${idx}`, idx, wx: v[0], wy: v[1] }));
    }
    if (s.kind === "polyline") {
      return (s.points || []).map((v, idx) => ({ key: `p_${idx}`, idx, wx: v[0], wy: v[1] }));
    }
    return [];
  }

  function hitTestHandle(sx, sy) {
    if (!state.selection || state.selection.kind !== "shape") return null;
    const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
    if (!s) return null;
    const handles = getShapeHandles(s);
    for (const h of handles) {
      const pt = worldToScreen(h.wx, h.wy);
      if (Math.hypot(sx - pt.x, sy - pt.y) <= 9) {
        return { shape: s, handle: h };
      }
    }
    return null;
  }

  function hitTestProbe(sx, sy) {
    if (!state.showProbes) return null;
    for (let i = state.spec.probes.length - 1; i >= 0; i--) {
      const pr = state.spec.probes[i];
      const pt = worldToScreen(pr.x, pr.y);
      if (Math.hypot(sx - pt.x, sy - pt.y) <= 10) return pr;
    }
    return null;
  }

  function hitTestShape(wx, wy) {
    // Check in reverse render order so topmost visual region is picked
    for (let i = state.spec.shapes.length - 1; i >= 0; i--) {
      const s = state.spec.shapes[i];
      if (!editable(s)) continue;
      if (pointInShape(wx, wy, s)) return s;
    }
    return null;
  }

  function translateShape(s, dx, dy) {
    if (s.kind === "rectangle") {
      s.x = roundCoord(s.x + dx);
      s.y = roundCoord(s.y + dy);
    } else if (s.kind === "circle" || s.kind === "regular_polygon") {
      s.cx = roundCoord(s.cx + dx);
      s.cy = roundCoord(s.cy + dy);
    } else if (s.kind === "polygon") {
      s.vertices = s.vertices.map(([x, y]) => [roundCoord(x + dx), roundCoord(y + dy)]);
      if (Array.isArray(s.holes)) {
        s.holes = s.holes.map((h) => h.map(([x, y]) => [roundCoord(x + dx), roundCoord(y + dy)]));
      }
    } else if (s.kind === "polyline") {
      s.points = s.points.map(([x, y]) => [roundCoord(x + dx), roundCoord(y + dy)]);
    } else if (s.kind === "stl") {
      s.tx = roundCoord((Number(s.tx) || 0) + dx);
      s.ty = roundCoord((Number(s.ty) || 0) + dy);
    }
  }

  // ---------------------------------------------------------------------------
  // CAD Geometry Operations (Fillet, Chamfer, Cut-Out Holes, Mirror, Rotate, Offset)
  // ---------------------------------------------------------------------------
  function convertShapeToPolygon(s) {
    if (s.kind === "polygon") return s;
    const rings = shapePreviewRings(s);
    if (!rings.length || rings[0].length < 3) return null;
    s.kind = "polygon";
    s.vertices = rings[0].map(([x, y]) => [roundCoord(x), roundCoord(y)]);
    delete s.x; delete s.y; delete s.width; delete s.height; delete s.centered;
    delete s.cx; delete s.cy; delete s.radius; delete s.sides; delete s.n; delete s.segments; delete s.angle;
    return s;
  }

  function filletPoints(pts, indices, radius, segments, closed) {
    const n = pts.length;
    if (n < 3 || radius <= 1e-9) return pts.map((p) => [p[0], p[1]]);
    const idxSet = new Set(indices);
    const segs = Math.max(2, Math.min(32, Math.round(segments) || 8));
    const out = [];
    for (let i = 0; i < n; i++) {
      const isCorner = closed || (i > 0 && i < n - 1);
      if (!isCorner || !idxSet.has(i)) {
        out.push([roundCoord(pts[i][0]), roundCoord(pts[i][1])]);
        continue;
      }
      const pPrev = pts[(i - 1 + n) % n];
      const pCurr = pts[i];
      const pNext = pts[(i + 1) % n];
      const v1x = pPrev[0] - pCurr[0], v1y = pPrev[1] - pCurr[1];
      const v2x = pNext[0] - pCurr[0], v2y = pNext[1] - pCurr[1];
      const l1 = Math.hypot(v1x, v1y), l2 = Math.hypot(v2x, v2y);
      if (l1 < 1e-9 || l2 < 1e-9) {
        out.push([roundCoord(pCurr[0]), roundCoord(pCurr[1])]);
        continue;
      }
      const u1x = v1x / l1, u1y = v1y / l1;
      const u2x = v2x / l2, u2y = v2y / l2;
      const dot = Math.max(-1, Math.min(1, u1x * u2x + u1y * u2y));
      const angle = Math.acos(dot);
      if (angle < 1e-3 || Math.PI - angle < 1e-3) {
        out.push([roundCoord(pCurr[0]), roundCoord(pCurr[1])]);
        continue;
      }
      const half = angle * 0.5;
      const tanHalf = Math.tan(half);
      const maxT = 0.45 * Math.min(l1, l2);
      const t = Math.min(radius / tanHalf, maxT);
      const rEff = t * tanHalf;
      const t1x = pCurr[0] + u1x * t, t1y = pCurr[1] + u1y * t;
      const t2x = pCurr[0] + u2x * t, t2y = pCurr[1] + u2y * t;
      // Bisector direction
      let bx = u1x + u2x, by = u1y + u2y;
      const bl = Math.hypot(bx, by);
      if (bl < 1e-9) {
        out.push([roundCoord(pCurr[0]), roundCoord(pCurr[1])]);
        continue;
      }
      bx /= bl; by /= bl;
      const centerDist = rEff / Math.sin(half);
      const cx = pCurr[0] + bx * centerDist;
      const cy = pCurr[1] + by * centerDist;
      const a1 = Math.atan2(t1y - cy, t1x - cx);
      const a2 = Math.atan2(t2y - cy, t2x - cx);
      let da = a2 - a1;
      while (da > Math.PI) da -= 2 * Math.PI;
      while (da < -Math.PI) da += 2 * Math.PI;
      for (let k = 0; k <= segs; k++) {
        const a = a1 + (da * k) / segs;
        out.push([roundCoord(cx + rEff * Math.cos(a)), roundCoord(cy + rEff * Math.sin(a))]);
      }
    }
    return out;
  }

  function chamferPoints(pts, indices, dist, closed) {
    const n = pts.length;
    if (n < 3 || dist <= 1e-9) return pts.map((p) => [p[0], p[1]]);
    const idxSet = new Set(indices);
    const out = [];
    for (let i = 0; i < n; i++) {
      const isCorner = closed || (i > 0 && i < n - 1);
      if (!isCorner || !idxSet.has(i)) {
        out.push([roundCoord(pts[i][0]), roundCoord(pts[i][1])]);
        continue;
      }
      const pPrev = pts[(i - 1 + n) % n];
      const pCurr = pts[i];
      const pNext = pts[(i + 1) % n];
      const v1x = pPrev[0] - pCurr[0], v1y = pPrev[1] - pCurr[1];
      const v2x = pNext[0] - pCurr[0], v2y = pNext[1] - pCurr[1];
      const l1 = Math.hypot(v1x, v1y), l2 = Math.hypot(v2x, v2y);
      if (l1 < 1e-9 || l2 < 1e-9) {
        out.push([roundCoord(pCurr[0]), roundCoord(pCurr[1])]);
        continue;
      }
      const d = Math.min(dist, 0.45 * Math.min(l1, l2));
      out.push([roundCoord(pCurr[0] + (v1x / l1) * d), roundCoord(pCurr[1] + (v1y / l1) * d)]);
      out.push([roundCoord(pCurr[0] + (v2x / l2) * d), roundCoord(pCurr[1] + (v2y / l2) * d)]);
    }
    return out;
  }

  function applyCornerOpToShape(s, indices, opKind) {
    if (s.kind === "rectangle" || s.kind === "regular_polygon") {
      convertShapeToPolygon(s);
    }
    if (s.kind === "polygon") {
      const idxs = indices === "all" ? s.vertices.map((_, i) => i) : indices;
      s.vertices = opKind === "fillet"
        ? filletPoints(s.vertices, idxs, state.filletRadius, state.filletSegments, true)
        : chamferPoints(s.vertices, idxs, state.chamferDist, true);
      return true;
    }
    if (s.kind === "polyline") {
      const closed = Boolean(s.closed);
      const idxs = indices === "all" ? s.points.map((_, i) => i) : indices;
      s.points = opKind === "fillet"
        ? filletPoints(s.points, idxs, state.filletRadius, state.filletSegments, closed)
        : chamferPoints(s.points, idxs, state.chamferDist, closed);
      return true;
    }
    return false;
  }

  function applyCornerOpAtPoint(sx, sy, wx, wy, opKind) {
    // 1. Check nearest vertex of any polygon, polyline, rectangle, or regular_polygon within 14px
    let best = null;
    for (let si = state.spec.shapes.length - 1; si >= 0; si--) {
      const s = state.spec.shapes[si];
      if (!editable(s)) continue;
      let pts = null;
      let closed = true;
      if (s.kind === "polygon") pts = s.vertices;
      else if (s.kind === "polyline") { pts = s.points; closed = Boolean(s.closed); }
      else if (s.kind === "rectangle" || s.kind === "regular_polygon") {
        const rings = shapePreviewRings(s);
        if (rings.length) pts = rings[0];
      }
      if (!pts || pts.length < 3) continue;
      for (let i = 0; i < pts.length; i++) {
        if (!closed && (i === 0 || i === pts.length - 1)) continue;
        const p = worldToScreen(pts[i][0], pts[i][1]);
        const d = Math.hypot(sx - p.x, sy - p.y);
        if (d <= 16 && (!best || d < best.dist)) {
          best = { shape: s, idx: i, dist: d };
        }
      }
    }
    if (best) {
      pushUndo();
      applyCornerOpToShape(best.shape, [best.idx], opKind);
      state.selection = { kind: "shape", id: best.shape.id };
      refreshAfterGeometryEdit();
      showToast(`${opKind === "fillet" ? "Filleted" : "Chamfered"} corner #${best.idx + 1} of <b>${escapeHtml(best.shape.name)}</b>.`, "ok", 2200);
      return true;
    }
    // 2. If clicked inside a rectangle/polygon/regular_polygon, fillet/chamfer all its corners
    const hit = hitTestShape(wx, wy);
    if (hit && (hit.kind === "rectangle" || hit.kind === "polygon" || hit.kind === "regular_polygon")) {
      pushUndo();
      applyCornerOpToShape(hit, "all", opKind);
      state.selection = { kind: "shape", id: hit.id };
      refreshAfterGeometryEdit();
      showToast(`${opKind === "fillet" ? "Filleted" : "Chamfered"} all corners of <b>${escapeHtml(hit.name)}</b>.`, "ok", 2200);
      return true;
    }
    showToast(`Click a corner vertex (or inside a rectangle/polygon) to ${opKind}.`, "info", 2400);
    return false;
  }

  function addHoleToShape(targetShape, holeRing) {
    if (!targetShape || !editable(targetShape) || !Array.isArray(holeRing) || holeRing.length < 3) return false;
    if (targetShape.kind === "polyline") {
      showToast("Cut-outs cannot be punched into a Polyline Wall (use a Rectangle, Circle, or Polygon).", "warn", 3200);
      return false;
    }
    const rings = shapePreviewRings(targetShape);
    if (!rings.length) return false;
    const outer = rings[0];
    for (const pt of holeRing) {
      if (!pointInRing(pt[0], pt[1], outer)) {
        showToast("Cut-out must lie completely inside the target shape.", "warn", 3200);
        return false;
      }
    }
    pushUndo();
    if (targetShape.kind !== "polygon") convertShapeToPolygon(targetShape);
    if (!Array.isArray(targetShape.holes)) targetShape.holes = [];
    targetShape.holes.push(holeRing.map(([x, y]) => [roundCoord(x), roundCoord(y)]));
    state.selection = { kind: "shape", id: targetShape.id };
    refreshAfterGeometryEdit();
    showToast(`Added cut-out hole #${targetShape.holes.length} to <b>${escapeHtml(targetShape.name)}</b>.`, "ok", 2400);
    return true;
  }

  function shapeBBoxCenter(s) {
    const rings = shapePreviewRings(s);
    if (!rings.length || !rings[0].length) return [0, 0];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of rings[0]) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    return [0.5 * (minX + maxX), 0.5 * (minY + maxY)];
  }

  function mirrorShape(s, axis) {
    const [cx, cy] = shapeBBoxCenter(s);
    const flipPt = ([x, y]) => axis === "x"
      ? [roundCoord(2 * cx - x), roundCoord(y)]
      : [roundCoord(x), roundCoord(2 * cy - y)];
    pushUndo();
    if (s.kind === "rectangle") {
      s.angle = roundCoord(-(Number(s.angle) || 0));
    } else if (s.kind === "regular_polygon") {
      s.angle = roundCoord(-(Number(s.angle) || 0));
    } else if (s.kind === "polygon") {
      s.vertices = s.vertices.map(flipPt).reverse();
      if (Array.isArray(s.holes)) {
        s.holes = s.holes.map((h) => h.map(flipPt).reverse());
      }
    } else if (s.kind === "polyline") {
      s.points = s.points.map(flipPt);
      if (s.side === "left") s.side = "right";
      else if (s.side === "right") s.side = "left";
    }
    refreshAfterGeometryEdit();
  }

  function rotateShape(s, deg) {
    const rad = (deg * Math.PI) / 180;
    const [cx, cy] = shapeBBoxCenter(s);
    const c = Math.cos(rad), sn = Math.sin(rad);
    const rotPt = ([x, y]) => [
      roundCoord(cx + c * (x - cx) - sn * (y - cy)),
      roundCoord(cy + sn * (x - cx) + c * (y - cy)),
    ];
    pushUndo();
    if (s.kind === "rectangle") {
      s.angle = roundCoord((Number(s.angle) || 0) + rad);
    } else if (s.kind === "regular_polygon") {
      s.angle = roundCoord((Number(s.angle) || 0) + rad);
    } else if (s.kind === "polygon") {
      s.vertices = s.vertices.map(rotPt);
      if (Array.isArray(s.holes)) {
        s.holes = s.holes.map((h) => h.map(rotPt));
      }
    } else if (s.kind === "polyline") {
      s.points = s.points.map(rotPt);
    }
    refreshAfterGeometryEdit();
  }

  function offsetShape(s, dist) {
    if (Math.abs(dist) < 1e-9) return;
    pushUndo();
    if (s.kind === "rectangle") {
      const nw = Number(s.width) + 2 * dist;
      const nh = Number(s.height) + 2 * dist;
      if (nw > 1e-4 && nh > 1e-4) {
        if (!s.centered) {
          s.x = roundCoord(Number(s.x) - dist);
          s.y = roundCoord(Number(s.y) - dist);
        }
        s.width = roundCoord(nw);
        s.height = roundCoord(nh);
      }
    } else if (s.kind === "circle" || s.kind === "regular_polygon") {
      const nr = Number(s.radius) + dist;
      if (nr > 1e-4) s.radius = roundCoord(nr);
    } else if (s.kind === "polygon") {
      const area = signedArea2D(s.vertices);
      const signedDist = area >= 0 ? -dist : dist;
      const next = offsetPathJS(s.vertices, signedDist, true);
      if (next.length >= 3) s.vertices = next.map(([x, y]) => [roundCoord(x), roundCoord(y)]);
    } else if (s.kind === "polyline") {
      const nt = Number(s.thickness) + dist;
      if (nt > 1e-4) s.thickness = roundCoord(nt);
    }
    refreshAfterGeometryEdit();
  }

  function duplicateShape(s) {
    pushUndo();
    const clone = deepClone(s);
    clone.id = makeId(clone.kind);
    clone.name = `${s.name}_copy`;
    const step = Math.max(2 * (Number(state.spec.dx) || 0.02), 0.04);
    translateShape(clone, step, step);
    state.spec.shapes.push(clone);
    state.selection = { kind: "shape", id: clone.id };
    refreshAfterGeometryEdit();
  }

  // ---------------------------------------------------------------------------
  // Interactive Pivot Transforms & Viewport Radial Pie Menu
  // ---------------------------------------------------------------------------
  function getSelectedShape() {
    if (!state.selection || state.selection.kind !== "shape") return null;
    return state.spec.shapes.find((sh) => sh.id === state.selection.id) || null;
  }

  function getActivePivot(s) {
    if (state.transformPivot) {
      return [state.transformPivot.x, state.transformPivot.y];
    }
    return s ? shapeBBoxCenter(s) : [0, 0];
  }

  function applyRotateShapeAround(s, orig, rad, px, py) {
    const c = Math.cos(rad), sn = Math.sin(rad);
    const rotPt = ([x, y]) => [
      roundCoord(px + c * (x - px) - sn * (y - py)),
      roundCoord(py + sn * (x - px) + c * (y - py)),
    ];
    if (orig.kind === "rectangle") {
      const [nx, ny] = rotPt([Number(orig.x) || 0, Number(orig.y) || 0]);
      s.x = nx;
      s.y = ny;
      s.angle = roundCoord((Number(orig.angle) || 0) + rad);
    } else if (orig.kind === "circle") {
      const [nx, ny] = rotPt([Number(orig.cx) || 0, Number(orig.cy) || 0]);
      s.cx = nx;
      s.cy = ny;
    } else if (orig.kind === "regular_polygon") {
      const [nx, ny] = rotPt([Number(orig.cx) || 0, Number(orig.cy) || 0]);
      s.cx = nx;
      s.cy = ny;
      s.angle = roundCoord((Number(orig.angle) || 0) + rad);
    } else if (orig.kind === "polygon") {
      s.vertices = orig.vertices.map(rotPt);
      if (Array.isArray(orig.holes)) {
        s.holes = orig.holes.map((h) => h.map(rotPt));
      }
    } else if (orig.kind === "polyline") {
      s.points = orig.points.map(rotPt);
    }
  }

  function applyScaleShapeAround(s, orig, sx, sy, px, py) {
    const scPt = ([x, y]) => [
      roundCoord(px + sx * (x - px)),
      roundCoord(py + sy * (y - py)),
    ];
    const uniform = Math.abs(sx - sy) < 1e-6;
    if (orig.kind === "rectangle") {
      const ang = Number(orig.angle) || 0;
      if (uniform || Math.abs(ang) < 1e-6) {
        const [nx, ny] = scPt([Number(orig.x) || 0, Number(orig.y) || 0]);
        s.kind = "rectangle";
        s.x = nx;
        s.y = ny;
        s.width = Math.max(1e-4, roundCoord((Number(orig.width) || 0.1) * sx));
        s.height = Math.max(1e-4, roundCoord((Number(orig.height) || 0.1) * sy));
        s.angle = ang;
        s.centered = !!orig.centered;
      } else {
        const tmp = deepClone(orig);
        convertShapeToPolygon(tmp);
        s.kind = "polygon";
        s.vertices = tmp.vertices.map(scPt);
        if (Array.isArray(tmp.holes)) s.holes = tmp.holes.map((h) => h.map(scPt));
      }
    } else if (orig.kind === "circle") {
      if (uniform) {
        const [nx, ny] = scPt([Number(orig.cx) || 0, Number(orig.cy) || 0]);
        s.kind = "circle";
        s.cx = nx;
        s.cy = ny;
        s.radius = Math.max(1e-4, roundCoord((Number(orig.radius) || 0.1) * sx));
      } else {
        const tmp = deepClone(orig);
        convertShapeToPolygon(tmp);
        s.kind = "polygon";
        s.vertices = tmp.vertices.map(scPt);
      }
    } else if (orig.kind === "regular_polygon") {
      if (uniform) {
        const [nx, ny] = scPt([Number(orig.cx) || 0, Number(orig.cy) || 0]);
        s.kind = "regular_polygon";
        s.cx = nx;
        s.cy = ny;
        s.radius = Math.max(1e-4, roundCoord((Number(orig.radius) || 0.1) * sx));
        s.sides = orig.sides;
        s.angle = orig.angle;
      } else {
        const tmp = deepClone(orig);
        convertShapeToPolygon(tmp);
        s.kind = "polygon";
        s.vertices = tmp.vertices.map(scPt);
      }
    } else if (orig.kind === "polygon") {
      s.vertices = orig.vertices.map(scPt);
      if (Array.isArray(orig.holes)) {
        s.holes = orig.holes.map((h) => h.map(scPt));
      }
    } else if (orig.kind === "polyline") {
      s.points = orig.points.map(scPt);
      s.thickness = Math.max(1e-4, roundCoord((Number(orig.thickness) || 0.04) * 0.5 * (sx + sy)));
    }
  }

  function mirrorShapeAround(s, axis, px, py) {
    const flipPt = ([x, y]) => axis === "x"
      ? [roundCoord(2 * px - x), roundCoord(y)]
      : [roundCoord(x), roundCoord(2 * py - y)];
    pushUndo();
    if (s.kind === "rectangle") {
      const [nx, ny] = flipPt([Number(s.x) || 0, Number(s.y) || 0]);
      if (!s.centered && axis === "x" && Math.abs(Number(s.angle) || 0) < 1e-6) {
        s.x = roundCoord(nx - (Number(s.width) || 0));
      } else {
        s.x = nx;
        s.y = ny;
      }
      s.angle = roundCoord(-(Number(s.angle) || 0));
    } else if (s.kind === "circle" || s.kind === "regular_polygon") {
      const [nx, ny] = flipPt([Number(s.cx) || 0, Number(s.cy) || 0]);
      s.cx = nx;
      s.cy = ny;
      if (s.kind === "regular_polygon") s.angle = roundCoord(-(Number(s.angle) || 0));
    } else if (s.kind === "polygon") {
      s.vertices = s.vertices.map(flipPt).reverse();
      if (Array.isArray(s.holes)) s.holes = s.holes.map((h) => h.map(flipPt).reverse());
    } else if (s.kind === "polyline") {
      s.points = s.points.map(flipPt);
      if (s.side === "left") s.side = "right";
      else if (s.side === "right") s.side = "left";
    }
    refreshAfterGeometryEdit();
  }

  function closePieMenu() {
    const el = $("pieMenu");
    if (el) el.classList.add("hidden");
    state.pieMenu.open = false;
  }

  function pieSlicePath(cx, cy, rIn, rOut, a0, a1) {
    const x0 = cx + rOut * Math.cos(a0), y0 = cy + rOut * Math.sin(a0);
    const x1 = cx + rOut * Math.cos(a1), y1 = cy + rOut * Math.sin(a1);
    const x2 = cx + rIn * Math.cos(a1), y2 = cy + rIn * Math.sin(a1);
    const x3 = cx + rIn * Math.cos(a0), y3 = cy + rIn * Math.sin(a0);
    const large = (a1 - a0) > Math.PI ? 1 : 0;
    return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${rOut} ${rOut} 0 ${large} 1 ${x1.toFixed(2)} ${y1.toFixed(2)} L ${x2.toFixed(2)} ${y2.toFixed(2)} A ${rIn} ${rIn} 0 ${large} 0 ${x3.toFixed(2)} ${y3.toFixed(2)} Z`;
  }

  function openPieMenu(sx, sy, wx, wy) {
    const el = $("pieMenu");
    const stage = $("canvasStage");
    if (!el || !stage) return;
    const rect = stage.getBoundingClientRect();
    const pad = 132;
    const cx = Math.max(pad, Math.min(rect.width - pad, sx));
    const cy = Math.max(pad, Math.min(rect.height - pad, sy));
    state.pieMenu = { open: true, x: cx, y: cy, wx, wy };

    const sel = getSelectedShape();
    const hasSel = !!sel;
    const hasPivot = !!state.transformPivot;
    const items = [
      { id: "rotate",    icon: "↻", label: "Rotate",    disabled: !hasSel, accent: false },
      { id: "scale",     icon: "⤢", label: "Scale",     disabled: !hasSel, accent: false },
      { id: "scale_xy",  icon: "⇔", label: "Scale X/Y", disabled: !hasSel, accent: false },
      { id: "pick_pivot",icon: "⌖", label: "Set Pivot", disabled: false,   accent: true  },
      { id: "mirror_x",  icon: "⇆", label: "Mirror X",  disabled: !hasSel, accent: false },
      { id: "duplicate", icon: "⧉", label: "Duplicate", disabled: !hasSel, accent: false },
      { id: "toggle_axes", icon: "⊕", label: state.gizmoCoordinates === "local" ? "World Axes" : "Local Axes", disabled: false, accent: true },
    ];

    const N = items.length;
    const step = (2 * Math.PI) / N;
    const gap = 0.045;
    const C = 122, rIn = 38, rOut = 114, rMid = 77;
    let svg = `<svg class="pie-menu-svg" viewBox="0 0 244 244">`;
    items.forEach((it, i) => {
      const mid = -Math.PI / 2 + i * step;
      const a0 = mid - step / 2 + gap / 2;
      const a1 = mid + step / 2 - gap / 2;
      const lx = C + rMid * Math.cos(mid);
      const ly = C + rMid * Math.sin(mid);
      const cls = `pie-slice${it.disabled ? " disabled" : ""}${it.accent ? " accent" : ""}`;
      svg += `<g class="${cls}" data-action="${it.id}">` +
             `<path d="${pieSlicePath(C, C, rIn, rOut, a0, a1)}"/>` +
             `<text class="pie-slice-icon" x="${lx.toFixed(1)}" y="${(ly - 8).toFixed(1)}">${it.icon}</text>` +
             `<text class="pie-slice-label" x="${lx.toFixed(1)}" y="${(ly + 11).toFixed(1)}">${it.label}</text>` +
             `</g>`;
    });
    svg += `<g class="pie-hub${hasPivot ? " has-pivot" : ""}" data-action="${hasPivot ? "reset_pivot" : "close"}">` +
           `<circle cx="${C}" cy="${C}" r="33"/>` +
           `<text x="${C}" y="${C - (hasPivot ? 5 : 0)}">${hasPivot ? "Reset" : "Close"}</text>` +
           (hasPivot ? `<text x="${C}" y="${C + 7}">Pivot</text>` : "") +
           `</g></svg>`;

    el.innerHTML = svg;
    el.style.left = `${cx}px`;
    el.style.top = `${cy}px`;
    el.classList.remove("hidden");

    el.querySelectorAll("[data-action]").forEach((node) => {
      node.addEventListener("mousedown", (ev) => ev.stopPropagation());
      node.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (node.classList.contains("disabled")) return;
        const action = node.getAttribute("data-action");
        closePieMenu();
        handlePieAction(action);
      });
    });
  }

  function handlePieAction(action) {
    if (action === "close") return;
    if (action === "toggle_axes") {
      setGizmoCoordinates(state.gizmoCoordinates === "local" ? "world" : "local");
      return;
    }
    if (action === "reset_pivot") {
      state.transformPivot = null;
      showToast("Transform pivot reset to shape center.", "info", 2000);
      renderCanvas();
      return;
    }
    if (action === "pick_pivot") {
      state.transformOp = { kind: "pick_pivot", currentLabel: "Click to set pivot" };
      canvas.style.cursor = "crosshair";
      renderCanvas();
      return;
    }
    const s = getSelectedShape();
    if (!s) {
      showToast("Select a shape first.", "warn", 2200);
      return;
    }
    if (action === "duplicate") {
      duplicateShape(s);
      return;
    }
    if (action === "mirror_x") {
      const [px, py] = getActivePivot(s);
      mirrorShapeAround(s, "x", px, py);
      return;
    }
    if (action === "rotate" || action === "scale" || action === "scale_xy") {
      startInteractiveTransform(action, s);
    }
  }

  function startInteractiveTransform(kind, s) {
    const [px, py] = getActivePivot(s);
    const wx = state.cursorInCanvas ? state.cursorWorld.x : state.pieMenu.wx;
    const wy = state.cursorInCanvas ? state.cursorWorld.y : state.pieMenu.wy;
    const dx = wx - px, dy = wy - py;
    const startDist = Math.max(Math.hypot(dx, dy), 1e-3);
    state.transformOp = {
      kind,
      shape: s,
      origShape: deepClone(s),
      pivot: [px, py],
      startAngle: Math.atan2(dy, dx),
      startDist,
      startPointer: [wx, wy],
      startDx: Math.abs(dx) > 1e-3 ? dx : 0.1,
      startDy: Math.abs(dy) > 1e-3 ? dy : 0.1,
      currentLabel: kind === "grab" ? "0.000 m" : kind === "rotate" ? "↻ 0.0°" : "⤢ ×1.00",
    };
    canvas.style.cursor = "crosshair";
    renderCanvas();
  }

  function updateInteractiveTransform(wx, wy, shiftKey, altKey) {
    const op = state.transformOp;
    if (!op) return;
    if (op.kind === "pick_pivot") {
      renderCanvas();
      return;
    }
    const [px, py] = op.pivot;
    const dx = wx - px, dy = wy - py;
    if (op.kind === "grab") {
      let x = wx - op.startPointer[0], y = wy - op.startPointer[1];
      if (altKey) {
        if (Math.abs(x) >= Math.abs(y)) y = 0;
        else x = 0;
      }
      const step = currentSnapStep();
      if (step) [x, y] = [x, y].map(value => Math.round(value / step) * step);
      Object.assign(op.shape, deepClone(op.origShape));
      translateShape(op.shape, x, y);
      op.currentLabel = Math.hypot(x, y).toFixed(3) + " m";
    } else if (op.kind === "rotate") {
      let rad = Math.atan2(dy, dx) - op.startAngle;
      if (altKey) {
        const heading = Number(op.origShape.angle) || 0;
        rad = Math.round((heading + rad) / (Math.PI / 2)) * (Math.PI / 2) - heading;
      } else if (shiftKey) {
        const step = (15 * Math.PI) / 180;
        rad = Math.round(rad / step) * step;
      }
      applyRotateShapeAround(op.shape, op.origShape, rad, px, py);
      const deg = ((rad * 180) / Math.PI).toFixed(1);
      op.currentLabel = `↻ ${Number(deg) >= 0 ? "+" : ""}${deg}°${shiftKey ? " (15° snap)" : ""}`;
    } else if (op.kind === "scale") {
      const dist = Math.hypot(dx, dy);
      let factor = Math.max(0.05, Math.min(20, dist / op.startDist));
      if (shiftKey) factor = Math.max(0.05, Math.round(factor * 20) / 20);
      applyScaleShapeAround(op.shape, op.origShape, factor, factor, px, py);
      op.currentLabel = `⤢ ×${factor.toFixed(2)}${shiftKey ? " (0.05 snap)" : ""}`;
    } else if (op.kind === "scale_xy") {
      let sx = Math.max(0.05, Math.min(20, Math.abs(dx) / Math.max(Math.abs(op.startDx), 0.05)));
      let sy = Math.max(0.05, Math.min(20, Math.abs(dy) / Math.max(Math.abs(op.startDy), 0.05)));
      if (shiftKey) {
        sx = Math.max(0.05, Math.round(sx * 20) / 20);
        sy = Math.max(0.05, Math.round(sy * 20) / 20);
      }
      applyScaleShapeAround(op.shape, op.origShape, sx, sy, px, py);
      op.currentLabel = `⇔ ${sx.toFixed(2)}×, ${sy.toFixed(2)}×`;
    }
    renderCanvas();
  }

  function commitInteractiveTransform() {
    const op = state.transformOp;
    if (!op) return;
    state.transformOp = null;
    canvas.style.cursor = "";
    if (op.kind === "pick_pivot") return;
    // Push original state onto undo stack, then refresh
    const currentSnapshot = deepClone(op.shape);
    Object.assign(op.shape, op.origShape);
    pushUndo();
    for (const k of Object.keys(op.shape)) delete op.shape[k];
    Object.assign(op.shape, currentSnapshot);
    refreshAfterGeometryEdit();
  }

  function cancelInteractiveTransform() {
    const op = state.transformOp;
    if (!op) return;
    state.transformOp = null;
    canvas.style.cursor = "";
    if (op.kind !== "pick_pivot" && op.shape && op.origShape) {
      for (const k of Object.keys(op.shape)) delete op.shape[k];
      Object.assign(op.shape, op.origShape);
    }
    renderCanvas();
  }

  function drawTransformOverlay() {
    const op = state.transformOp;
    const pivot = op && op.pivot
      ? op.pivot
      : (state.transformPivot ? [state.transformPivot.x, state.transformPivot.y] : null);

    if (pivot) {
      const sp = worldToScreen(pivot[0], pivot[1]);
      ctx.save();
      ctx.strokeStyle = "#fbbf24";
      ctx.fillStyle = "rgba(251, 191, 36, 0.22)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(sp.x - 11, sp.y); ctx.lineTo(sp.x + 11, sp.y);
      ctx.moveTo(sp.x, sp.y - 11); ctx.lineTo(sp.x, sp.y + 11);
      ctx.stroke();
      ctx.fillStyle = "#fde68a";
      ctx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("PIVOT", sp.x + 10, sp.y - 8);
      ctx.restore();
    }

    if (op && state.cursorInCanvas) {
      if (op.kind === "pick_pivot") {
        const sc = worldToScreen(state.cursorSnapped.x, state.cursorSnapped.y);
        ctx.save();
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(sc.x, sc.y, 8, 0, Math.PI * 2);
        ctx.moveTo(sc.x - 12, sc.y); ctx.lineTo(sc.x + 12, sc.y);
        ctx.moveTo(sc.x, sc.y - 12); ctx.lineTo(sc.x, sc.y + 12);
        ctx.stroke();
        drawCallout(sc.x + 14, sc.y - 14, `Pivot (${state.cursorSnapped.x.toFixed(3)}, ${state.cursorSnapped.y.toFixed(3)})`);
        ctx.restore();
      } else if (op.pivot) {
        const sp = worldToScreen(op.pivot[0], op.pivot[1]);
        const sc = worldToScreen(state.cursorWorld.x, state.cursorWorld.y);
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(sp.x, sp.y);
        ctx.lineTo(sc.x, sc.y);
        ctx.stroke();
        ctx.setLineDash([]);
        drawCallout(sc.x + 14, sc.y - 14, op.currentLabel);
        ctx.restore();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Canvas2D High-DPI Rendering
  // ---------------------------------------------------------------------------
  function niceGridStep(pxPerMeter) {
    const targetPx = 75;
    const raw = targetPx / pxPerMeter;
    const exp = Math.floor(Math.log10(raw));
    const base = Math.pow(10, exp);
    const frac = raw / base;
    let nice = 1;
    if (frac <= 1.5) nice = 1;
    else if (frac <= 3.5) nice = 2;
    else if (frac <= 7.5) nice = 5;
    else nice = 10;
    return nice * base;
  }

  function fmtAxisTick(val, step) {
    const dec = step < 0.01 ? 3 : step < 0.1 ? 2 : step < 1 ? 1 : 0;
    const clean = Math.abs(val) < 1e-10 ? 0 : val;
    return clean.toFixed(dec);
  }

  function portGeometry(f, side) {
    const three = Number(state.spec.dimensions) === 3;
    const dx = state.spec.dx;
    const angle = f[side+"Angle"] * Math.PI / 180;
    const tilt = three ? f[side+"Tilt"] * Math.PI / 180 : 0;
    const a = Math.cos(angle), s = Math.sin(angle), b = Math.cos(tilt), t = Math.sin(tilt);
    const center = [f[side+"X"], f[side+"Y"], three ? f[side+"Z"] : 0];
    const normal = [a*b, s*b, t], lateral = [-s,a,0];
    const up = three ? [-a*t,-s*t,b] : lateral;
    const half = key => (portIntervals(f[side+key],dx) + 1)*dx/2;
    const h = half("Span"), w = three ? half("Width") : 0;
    const depth = side === "in" ? -(f.inletLayers-1)*dx : (f.outletLayers-1)*dx;
    const point = (i,j,k) => center.map((v,d) => v + i*h*up[d] + j*w*lateral[d] + k*normal[d]);
    const corners = three ? [[-1,-1],[1,-1],[1,1],[-1,1]] : [[-1,0],[1,0]];
    const face = k => corners.map(([i,j]) => point(i,j,k));
    return { center, normal, front: face(0), back: face(depth) };
  }

  function drawPorts(pane, f) {
    const basis = pane.kind === "3d" ? makeOrbitBasis() : null;
    function project([x,y,z]) {
      if (basis) return project3D(pane,basis,x,y,z);
      if (pane.kind === "xy") return worldToScreen(x,y);
      return elevWorldToScreen(pane,pane.kind[0],pane.kind === "xz" ? x : y,z);
    }
    for (const side of ["in","out"]) {
      const {center,normal,front,back} = portGeometry(f,side);
      const c = project(center), tip = project(center.map((v,i) => v + state.spec.dx*normal[i]));
      const face = front.map(project), end = back.map(project);
      if (![c,tip,...face,...end].every(p => p && Number.isFinite(p.x+p.y))) continue;
      ctx.save();
      ctx.strokeStyle = ctx.fillStyle = side === "in" ? "#38bdf8" : "#fb923c";
      function line(points) {
        ctx.beginPath();
        ctx.moveTo(points[0].x,points[0].y);
        for (const p of points.slice(1)) ctx.lineTo(p.x,p.y);
        if (points.length > 2) ctx.closePath();
        ctx.stroke();
      }
      ctx.setLineDash([4,3]);
      ctx.lineWidth = 1.5;
      line(end);
      face.forEach((p,i) => line([p,end[i]]));
      ctx.setLineDash([]);
      ctx.lineWidth = 3;
      line(face);
      ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "center";
      ctx.shadowColor = "#080f1c";
      ctx.shadowBlur = 4;
      ctx.fillText(side.toUpperCase(),c.x,c.y-12);
      ctx.translate(c.x,c.y);
      if (Math.hypot(tip.x-c.x,tip.y-c.y) > 1e-6) {
        ctx.rotate(Math.atan2(tip.y-c.y,tip.x-c.x));
        ctx.beginPath();
        ctx.moveTo(0,0); ctx.lineTo(32,0); ctx.moveTo(24,-6);
        ctx.lineTo(32,0); ctx.lineTo(24,6); ctx.stroke();
      }
      ctx.beginPath(); ctx.arc(0,0,4,0,2*Math.PI); ctx.fill();
      ctx.restore();
    }
  }

  function drawInletBounds(pane) {
    const f = state.spec.inlet;
    if (f?.mode === "ports") return drawPorts(pane,f);
    if (!f || f.mode === "off" || !["xy", "xz"].includes(pane.kind)) return;
    const project = pane.kind === "xy" ? worldToScreen : (x, z) => elevWorldToScreen(pane, "x", x, z);
    function segment(x0, y0, x1, y1, incoming) {
      if (![x0, y0, x1, y1].every(Number.isFinite)) return;
      const a = project(x0, y0), b = project(x1, y1);
      ctx.strokeStyle = ctx.fillStyle = incoming ? "#38bdf8" : "#fb923c";
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.fillText(incoming ? "IN" : "OUT", (a.x + b.x)/2, Math.min(a.y, b.y) - 7);
    }
    ctx.save();
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.textAlign = "center";
    ctx.font = "bold 11px sans-serif";
    if (f.mode === "spinning") {
      const xy = pane.kind === "xy";
      const hub = project(f.hubX, xy ? f.hubY : f.hubZ);
      if (xy && f.armRadius > 0) {
        ctx.strokeStyle = "#38bdf8";
        ctx.setLineDash([4, 5]);
        ctx.beginPath();
        ctx.arc(hub.x, hub.y, f.armRadius * state.cam.scale, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      const tilt = f.elevation * Math.PI / 180;
      const length = Math.max(f.diameter, 3 * state.spec.dx);
      for (let i = 0; i < Math.min(f.nozzles, 256); i++) {
        const angle = f.phase * Math.PI / 180 + i * 2 * Math.PI / f.nozzles;
        const c = Math.cos(angle), s = Math.sin(angle);
        const x = f.hubX + f.armRadius * c, y = f.hubY + f.armRadius * s;
        segment(x, xy ? y : f.hubZ, x + length * c * Math.cos(tilt),
          xy ? y + length * s * Math.cos(tilt) : f.hubZ + length * Math.sin(tilt), true);
      }
    } else if (f.mode === "jet") {
      segment(f.nozzleMin, f.height, f.nozzleMax, f.height, true);
      for (const x of [f.left, f.right]) segment(x, 0, x, f.outletHeight, false);
    } else {
      const plan = Number(state.spec.dimensions) === 3 && pane.kind === "xy";
      const [lo, hi] = plan ? [f.yMin, f.yMax] : [f.firstHeight, f.level];
      segment(f.left, lo, f.left, hi, true);
      segment(f.right, lo, f.right, hi, false);
    }
    ctx.restore();
  }

  function drawPeriodicBounds(pane) {
    const cfg = state.spec.periodicity;
    if (!cfg || cfg.mode === "off" || pane.kind === "3d") return;
    const axes = pane.kind;
    const plot = (u, v) => axes === "xy" ? worldToScreen(u, v) : elevWorldToScreen(pane, axes[0], u, v);
    ctx.save();
    ctx.strokeStyle = "#2dd4bf";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (const axis of axes) {
      if (cfg.mode !== "box" && cfg.mode !== axis) continue;
      const row = cfg[axis];
      for (const value of [row?.min, row?.max]) {
        if (!Number.isFinite(value)) continue;
        if (axis === axes[0]) {
          const { x } = plot(value, 0);
          ctx.moveTo(x, pane.y);
          ctx.lineTo(x, pane.y + pane.h - RULER_BOTTOM);
        } else {
          const { y } = plot(0, value);
          ctx.moveTo(pane.x + RULER_LEFT, y);
          ctx.lineTo(pane.x + pane.w, y);
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function layerOf(s) {
    return state.spec.layers?.find(l => l.id === s.layer);
  }

  function visibleRegion(s) {
    return !s.hidden && !layerOf(s)?.hidden;
  }

  function editable(s) {
    return visibleRegion(s) && !s.locked && !layerOf(s)?.locked;
  }

  // Cache visibility-filtered arrays when static (no motion tracks) so panning/zooming
  // with hidden regions never copies 80k-element arrays on every frame.
  const _visiblePointsCache = new WeakMap();

  // Owners refer to the region order at discretization, not mutable group markers.
  function displayPoints(data, summaries, visible, tracks, frame, ghosts = false) {
    if (!data?.owner?.length) return data;
    const ids = summaries.map(s => s.id);
    const include = ids.map(id => visible.has(id));
    const allVisible = include.every(Boolean);
    if (allVisible && !tracks) return data;

    if (!tracks) {
      const visKey = include.map(v => (v ? "1" : "0")).join("") + ":" + (data.completeness ? "1" : "0") + ":" + data.owner.length;
      let entry = _visiblePointsCache.get(data);
      if (entry && entry.key === visKey) return entry.result;
      const keep = [];
      for (let i = 0; i < data.owner.length; i++) {
        if (include[data.owner[i] - 1]) keep.push(i);
      }
      const result = {};
      for (const [k, v] of Object.entries(data)) {
        if (!Array.isArray(v)) result[k] = v;
        else {
          const out = new Array(keep.length);
          for (let j = 0; j < keep.length; j++) out[j] = v[keep[j]];
          result[k] = out;
        }
      }
      _visiblePointsCache.set(data, { key: visKey, result });
      return result;
    }

    const poses = ids.map(id => tracks?.[id]?.[frame]);
    const keep = [];
    if (!allVisible) {
      for (let i = 0; i < data.owner.length; i++) {
        if (include[data.owner[i]-1]) keep.push(i);
      }
    }
    const result = {};
    for (const [k,v] of Object.entries(data)) {
      if (!Array.isArray(v)) result[k] = v;
      else if (!allVisible) {
        const out = new Array(keep.length);
        for (let j = 0; j < keep.length; j++) out[j] = v[keep[j]];
        result[k] = out;
      }
      else result[k] = /^[pg]?[xyz]$/.test(k) ? v.slice() : v;
    }
    for (const prefix of ghosts ? ["p","g"] : [""]) {
      const xs = result[prefix+"x"], ys = result[prefix+"y"], zs = result[prefix+"z"];
      for (let i = 0; i < result.owner.length; i++) {
        const pose = poses[result.owner[i]-1];
        if (!pose) continue;
        const x = xs[i], y = ys[i], z = zs[i];
        if (pose.length === 6) {
          xs[i] = pose[0]+pose[2]*x+pose[4]*y;
          ys[i] = pose[1]+pose[3]*x+pose[5]*y;
        } else {
          xs[i] = pose[0]+pose[3]*x+pose[6]*y+pose[9]*z;
          ys[i] = pose[1]+pose[4]*x+pose[7]*y+pose[10]*z;
          zs[i] = pose[2]+pose[5]*x+pose[8]*y+pose[11]*z;
        }
      }
    }
    return result;
  }

  let _renderRafId = 0;
  let _inspectorRafId = 0;
  let _pendingProbeListSync = false;
  let _supportRafId = 0;
  let _pendingSupportArgs = null;

  function renderCanvas() {
    if (_renderRafId) return;
    _renderRafId = requestAnimationFrame(() => {
      _renderRafId = 0;
      renderCanvasNow();
    });
  }

  function scheduleInspectorRender(withProbes = false) {
    if (withProbes) _pendingProbeListSync = true;
    if (_inspectorRafId) return;
    _inspectorRafId = requestAnimationFrame(() => {
      _inspectorRafId = 0;
      const doProbes = _pendingProbeListSync;
      _pendingProbeListSync = false;
      if (doProbes) renderProbeList();
      renderInspector();
    });
  }

  function scheduleInspectSupport(pos, world) {
    _pendingSupportArgs = { pos, world };
    if (_supportRafId) return;
    _supportRafId = requestAnimationFrame(() => {
      _supportRafId = 0;
      const args = _pendingSupportArgs;
      _pendingSupportArgs = null;
      if (args && state.colorMode === "completeness") {
        inspectSupport(args.pos, args.world);
      }
    });
  }

  function renderCanvasNow() {
    const { spec, discretization:d } = state;
    const tracks = timeline.active ? timeline.tracks : null;
    if (!tracks && spec.shapes.every(visibleRegion)) return renderScene();
    const shapes = spec.shapes.filter(visibleRegion);
    const visible = new Set(shapes.map(s => s.id));
    const simT = Number(spec.simulationTime);
    const frame = simT > 0 ? Math.max(0, Math.min(600, Math.round(600 * timeline.time / simT))) : 0;
    try {
      // During playback the moving particle cloud replaces its initial outline.
      state.spec = { ...spec, shapes:shapes.filter(s => !tracks?.[s.id]) };
      if (d) state.discretization = { ...d,
        particles:displayPoints(d.particles, d.regionSummaries, visible, tracks, frame),
        ghosts:displayPoints(d.ghosts, d.regionSummaries, visible, tracks, frame, true) };
      renderScene();
    } finally {
      state.spec = spec;
      state.discretization = d;
    }
  }

  function renderScene() {
    ctx.clearRect(0, 0, viewWidth, viewHeight);
    ctx.fillStyle = "#090e17";
    ctx.fillRect(0, 0, viewWidth, viewHeight);

    const panes = getPaneRects();
    for (const pane of panes) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pane.x, pane.y, pane.w, pane.h);
      ctx.clip();
      if (pane.kind === "xy") {
        renderXYPane(pane);
      } else if (pane.kind === "xz") {
        renderElevationPane(pane, "x");
      } else if (pane.kind === "yz") {
        renderElevationPane(pane, "y");
      } else if (pane.kind === "3d") {
        renderOrbit3DPane(pane);
      }
      drawPeriodicBounds(pane);
      drawInletBounds(pane);
      gizmo?.draw(pane);
      ctx.restore();
    }

    // Split-pane dividers
    if (panes.length > 1) {
      const splitX = panes[0].w;
      const splitY = panes[1].h;
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(splitX + 0.5, 0);
      ctx.lineTo(splitX + 0.5, viewHeight);
      ctx.moveTo(splitX, splitY + 0.5);
      ctx.lineTo(viewWidth, splitY + 0.5);
      ctx.stroke();
    }
  }

  function renderXYPane(pane) {
    const plotW = pane.w - RULER_LEFT;
    const plotH = pane.h - RULER_BOTTOM;

    ctx.save();
    ctx.beginPath();
    ctx.rect(pane.x + RULER_LEFT, pane.y, plotW, plotH);
    ctx.clip();

    // 1. Adaptive Gridlines
    const major = niceGridStep(state.cam.scale);
    const minor = major / 5;
    const tl = screenToWorld(pane.x + RULER_LEFT, pane.y);
    const br = screenToWorld(pane.x + pane.w, pane.y + plotH);

    // Minor grid
    if (minor * state.cam.scale >= 8) {
      ctx.strokeStyle = "rgba(35, 48, 71, 0.36)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      const xStart = Math.floor(tl.x / minor) * minor;
      for (let x = xStart; x <= br.x + minor; x += minor) {
        const sx = Math.round(worldToScreen(x, 0).x) + 0.5;
        ctx.moveTo(sx, pane.y); ctx.lineTo(sx, pane.y + plotH);
      }
      const yStart = Math.floor(br.y / minor) * minor;
      for (let y = yStart; y <= tl.y + minor; y += minor) {
        const sy = Math.round(worldToScreen(0, y).y) + 0.5;
        ctx.moveTo(pane.x + RULER_LEFT, sy); ctx.lineTo(pane.x + pane.w, sy);
      }
      ctx.stroke();
    }

    // Major grid
    ctx.strokeStyle = "rgba(51, 69, 98, 0.62)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    const xM0 = Math.floor(tl.x / major) * major;
    for (let x = xM0; x <= br.x + major; x += major) {
      const sx = Math.round(worldToScreen(x, 0).x) + 0.5;
      ctx.moveTo(sx, 0); ctx.lineTo(sx, plotH);
    }
    const yM0 = Math.floor(br.y / major) * major;
    for (let y = yM0; y <= tl.y + major; y += major) {
      const sy = Math.round(worldToScreen(0, y).y) + 0.5;
      ctx.moveTo(RULER_LEFT, sy); ctx.lineTo(viewWidth, sy);
    }
    ctx.stroke();

    // Origin axes crosshair
    const orig = worldToScreen(0, 0);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.42)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(RULER_LEFT, Math.round(orig.y) + 0.5);
    ctx.lineTo(viewWidth, Math.round(orig.y) + 0.5);
    ctx.moveTo(Math.round(orig.x) + 0.5, 0);
    ctx.lineTo(Math.round(orig.x) + 0.5, plotH);
    ctx.stroke();

    // 2 & 3. Shape Outlines & Exact Julia Discretized Particles Overlay
    const drawAllShapes = () => {
      if (state.showOutlines || state.highlightShapes) {
        for (const s of state.spec.shapes) {
          const isSel = regionSelected(s.id);
          drawShape(s, isSel);
        }
      }
    };
    const drawAllParticles = () => {
      if (state.showParticles && state.discretization && state.discretization.particles) {
        if (state.highlightShapes) {
          ctx.save();
          ctx.globalAlpha = 0.22;
          drawDiscretizedParticles(state.discretization.particles);
          ctx.restore();
        } else {
          drawDiscretizedParticles(state.discretization.particles);
        }
      }
    };
    if (state.highlightShapes) {
      drawAllParticles();
      drawAllShapes();
    } else {
      drawAllShapes();
      drawAllParticles();
    }

    drawMeshes((x, y, z) => ({ ...worldToScreen(x, y), depth: -z }));

    // 4. mDBC Ghost Points & Normal Vectors
    if (state.showGhosts && state.discretization && state.discretization.ghosts) {
      ctx.save();
      if (state.colorMode === "completeness" || state.draft || state.dragOp || state.transformOp || gizmo?.active ||
          (state.tool !== "select" && state.tool !== "measure")) ctx.globalAlpha = 0.18;
      drawGhostNormals(state.discretization.ghosts);
      ctx.restore();
    }

    // 5. Measurement Probes
    if (state.showProbes) {
      for (const pr of state.spec.probes) {
        const isSel = state.selection && state.selection.kind === "probe" && state.selection.id === pr.id;
        drawProbe(pr, isSel);
      }
    }

    // 6. Selected Shape Edit Handles
    if (state.selection && state.selection.kind === "shape") {
      const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
      if (s) {
        drawShapeHandles(s);
        if (state.dragOp?.kind === "handle") {
          const pt = worldToScreen(state.cursorSnapped.x, state.cursorSnapped.y);
          const size = s.kind === "rectangle" ? `${s.width.toFixed(3)} × ${s.height.toFixed(3)} m`
            : s.radius ? `r = ${s.radius.toFixed(3)} m` : `(${state.cursorSnapped.x.toFixed(3)}, ${state.cursorSnapped.y.toFixed(3)}) m`;
          drawCallout(pt.x, pt.y - 24, size);
        }
      }
    }

    drawZones();
    drawJointAnchors();
    visibleGuides().forEach((g, i) => drawGuide(g,
      state.tool === "select" && state.selection && $("guideReference").selectedIndex === i));
    if (state.draft?.kind === "guide") drawGuide(state.draft, true);
    // Keep the last measurement visible after releasing the mouse.
    if (state.draft || state.measureLine || state.tool === "fillet" || state.tool === "chamfer") {
      drawDraftOverlay();
    }

    if (state.box) {
      const { start, end } = state.box;
      ctx.fillStyle = "rgba(56,189,248,.12)";
      ctx.strokeStyle = "#38bdf8";
      ctx.fillRect(start.x, start.y, end.x - start.x, end.y - start.y);
      ctx.strokeRect(start.x, start.y, end.x - start.x, end.y - start.y);
    }

    // 7b. Transform Pivot & Interactive Transform Overlay
    if (state.transformPivot || state.transformOp) {
      drawTransformOverlay();
    }

    // 8. Snap Cursor Reticle (when using a drawing tool)
    if (state.cursorInCanvas && state.tool !== "select" && !state.panning) {
      const sc = worldToScreen(state.cursorSnapped.x, state.cursorSnapped.y);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sc.x - 7, sc.y); ctx.lineTo(sc.x + 7, sc.y);
      ctx.moveTo(sc.x, sc.y - 7); ctx.lineTo(sc.x, sc.y + 7);
      ctx.stroke();
      if (state.cursorSnapped.target && (state.tool === "measure" || state.cursorSnapped.target !== "Grid")) {
        ctx.strokeStyle = state.cursorSnapped.target === "Grid" ? "#38bdf8" : "#4ade80";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sc.x, sc.y, 6, 0, Math.PI * 2);
        ctx.stroke();
        // Keep the snap badge on the opposite side of the cursor from the ruler label.
        const line = state.tool === "measure" && (state.draft || state.measureLine);
        const below = !line || worldToScreen(0, (line.y0 + line.y1) / 2).y - 18 <= sc.y;
        drawCallout(sc.x + 42, sc.y + (below ? 24 : -24), state.cursorSnapped.target);
      }
    }

    ctx.restore();

    // 9. World Axis Rulers (Left Y, Bottom X)
    drawRulers(major, tl, br, plotW, plotH);
  }

  function drawShape(s, isSel) {
    const rings = shapePreviewRings(s);
    if (!rings.length) return;
    const style = TYPE_COLORS[s.type] || TYPE_COLORS.Fixed;

    ctx.save();
    ctx.beginPath();
    for (const ring of rings) {
      if (!ring.length) continue;
      const p0 = worldToScreen(ring[0][0], ring[0][1]);
      ctx.moveTo(p0.x, p0.y);
      for (let i = 1; i < ring.length; i++) {
        const p = worldToScreen(ring[i][0], ring[i][1]);
        ctx.lineTo(p.x, p.y);
      }
      ctx.closePath();
    }
    ctx.fillStyle = state.highlightShapes ? style.highlightFill : style.fill;
    ctx.fill("evenodd");
    ctx.strokeStyle = isSel ? "#ffffff" : style.stroke;
    ctx.lineWidth = state.highlightShapes ? (isSel ? 2.8 : 2.0) : (isSel ? 2.2 : 1.4);
    if (state.highlightShapes) {
      ctx.shadowColor = isSel ? "#ffffff" : style.stroke;
      ctx.shadowBlur = isSel ? 10 : 4;
    }
    if (s.type === "Moving") ctx.setLineDash([6, 4]);
    else if (s.type === "Floating") ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.shadowBlur = 0;

    // Draw polyline spine subtly when selected
    if (isSel && s.kind === "polyline" && Array.isArray(s.points) && s.points.length >= 2) {
      ctx.beginPath();
      const sp0 = worldToScreen(s.points[0][0], s.points[0][1]);
      ctx.moveTo(sp0.x, sp0.y);
      for (let i = 1; i < s.points.length; i++) {
        const sp = worldToScreen(s.points[i][0], s.points[i][1]);
        ctx.lineTo(sp.x, sp.y);
      }
      if (s.closed) ctx.closePath();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Label near centroid / bounding box center
    let sumX = 0, sumY = 0, cnt = 0;
    for (const pt of rings[0]) { sumX += pt[0]; sumY += pt[1]; cnt++; }
    if (cnt > 0) {
      const c = worldToScreen(sumX / cnt, sumY / cnt);
      ctx.font = "600 11px 'Segoe UI', system-ui, sans-serif";
      const label = state.spec.dimensions === 3
        ? `${s.name} [z:${Number(s.zMin ?? 0).toFixed(2)}..${Number(s.zMax ?? 0.4).toFixed(2)}]`
        : s.name;
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(9, 14, 23, 0.72)";
      ctx.fillRect(c.x - tw / 2 - 4, c.y - 8, tw + 8, 16);
      ctx.fillStyle = isSel ? "#ffffff" : "#cbd5e1";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, c.x, c.y);
    }
    ctx.restore();
  }

  function drawShapeHandles(s) {
    const handles = getShapeHandles(s);
    ctx.save();
    for (const h of handles) {
      const p = worldToScreen(h.wx, h.wy);
      ctx.fillStyle = h.key === "radius" ? "#f59e0b" : "#38bdf8";
      ctx.strokeStyle = "#0b1019";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  // Fixed scale shared by the plan, elevations, orbit and legend. Only the
  // colors saturate. Statistics and readouts retain the actual kernel sums.
  const supportStops = [
    [255, 75, 110], [255, 139, 72], [255, 222, 98], [39, 222, 187], [149, 124, 255],
  ];
  const supportColors = Array.from({ length: 81 }, (_, bin) => {
    const i = Math.min(3, Math.floor(bin / 20)), fraction = bin / 20 - i;
    const rgb = supportStops[i].map((v, j) => Math.round(v + fraction * (supportStops[i + 1][j] - v)));
    return `rgb(${rgb.join(",")})`;
  });

  function supportColor(value) {
    return supportColors[Math.max(0, Math.min(80, Math.round(value * 100) - 40))];
  }

  function updateSupportLegend(d, status = "") {
    const active = state.colorMode === "completeness";
    const pts = d?.particles, values = pts?.completeness;
    const ready = active && state.showParticles && values?.length && values.length === pts.x.length;
    $("supportInfo").classList.toggle("hidden", !active);
    $("supportLegend").classList.toggle("hidden", !ready);
    if (!active) return;
    $("supportStatus").textContent = !state.showParticles ? "Enable Particles to see the heatmap." :
      status || (d?.previewSkipped ? "Preview limit exceeded." : !d?.totalParticles ? "No particles." :
      !ready ? "Discretize to calculate Cᵢ." : `${formatNumber(values.length)} samples · All neighbours`);
    if (!ready) return;
    $("supportRamp").style.background = `linear-gradient(90deg, ${supportStops.map(rgb => "rgb(" + rgb.join(",") + ")").join(",")})`;
    let min = Infinity, max = -Infinity, sum = 0, count = 0;
    for (let i = 0; i < values.length; i++) {
      if (pts.type[i] !== TYPE_COLORS.Fluid.code) continue;
      min = Math.min(min, values[i]);
      max = Math.max(max, values[i]);
      sum += values[i];
      count++;
    }
    $("supportStats").textContent = count
      ? `Fluid · Min ${min.toFixed(3)} · Mean ${(sum/count).toFixed(3)} · Max ${max.toFixed(3)}`
      : "No fluid in preview";
    $("supportHover").textContent = "Hover over a particle in X-Y";
  }

  function inspectSupport(pos, world) {
    const pts = state.discretization?.particles;
    if (!pts?.completeness || !state.showParticles) return;
    if (timeline.active) { $("supportHover").textContent = "Reset Motion to Inspect Initial Support"; return; }
    const visible = new Set(state.spec.shapes.filter(visibleRegion).map(s => s.id));
    const include = state.discretization.regionSummaries.map(s => visible.has(s.id));
    let nearest = -1, best = (Math.max(6, state.dotSize / 2) / state.cam.scale) ** 2;
    if (state.cursorInCanvas && paneAt(pos.x, pos.y).kind === "xy") {
      for (let i = 0; i < pts.x.length; i++) {
        if (pts.owner && !include[pts.owner[i]-1]) continue;
        const d2 = (pts.x[i] - world.x) ** 2 + (pts.y[i] - world.y) ** 2;
        if (d2 <= best) { best = d2; nearest = i; }
      }
    }
    const label = nearest < 0 ? "Hover over a particle in X-Y" :
      `Cᵢ = ${pts.completeness[nearest].toFixed(5)} · Group ${pts.group[nearest]}`;
    if ($("supportHover").textContent !== label) $("supportHover").textContent = label;
  }

  // WeakMap-backed color bucket cache shared by XY, XZ, YZ, and 3D Orbit panes.
  // Eliminates per-frame Map allocations, pressure min/max scans, and per-particle
  // ctx.fillStyle string parsing.
  const _particleBucketCache = new WeakMap();

  function getParticleBuckets(pts, colorMode, stride = 1) {
    const xs = pts.x;
    const n = xs ? xs.length : 0;
    if (n === 0) return null;
    const hasComp = Boolean(pts.completeness && pts.completeness.length === n);
    if (colorMode === "completeness" && !hasComp) return null;

    const key = `${colorMode}:${stride}:${hasComp ? 1 : 0}:${n}`;
    let map = _particleBucketCache.get(pts);
    if (!map) {
      map = new Map();
      _particleBucketCache.set(pts, map);
    }
    const hit = map.get(key);
    if (hit) return hit;

    const buckets = [];
    let pMin = 0, pMax = 1;

    if (colorMode === "type" || colorMode === "completeness") {
      const types = pts.type || [];
      const comp = pts.completeness;
      const tmp = new Map();
      for (let i = 0; i < n; i += stride) {
        const col = colorMode === "completeness"
          ? supportColor(comp[i])
          : (TYPE_CODE_TO_COLOR[types[i]] || "#cbd5e1");
        let arr = tmp.get(col);
        if (!arr) { arr = []; tmp.set(col, arr); }
        arr.push(i);
      }
      for (const [color, arr] of tmp) {
        buckets.push({ color, indices: Int32Array.from(arr) });
      }
    } else if (colorMode === "group") {
      const groups = pts.group || [];
      const tmp = new Map();
      for (let i = 0; i < n; i += stride) {
        const g = Math.abs(groups[i] || 0) % GROUP_PALETTE.length;
        const col = GROUP_PALETTE[g];
        let arr = tmp.get(col);
        if (!arr) { arr = []; tmp.set(col, arr); }
        arr.push(i);
      }
      for (const [color, arr] of tmp) {
        buckets.push({ color, indices: Int32Array.from(arr) });
      }
    } else if (colorMode === "pressure") {
      const pressures = pts.pressure || [];
      pMin = Infinity; pMax = -Infinity;
      for (let i = 0; i < n; i++) {
        const p = pressures[i];
        if (p < pMin) pMin = p;
        if (p > pMax) pMax = p;
      }
      if (!Number.isFinite(pMin) || pMax <= pMin + 1e-9) { pMin = 0; pMax = 1; }
      const BINS = 24;
      const tmp = Array.from({ length: BINS }, () => []);
      const invSpan = 1 / (pMax - pMin);
      for (let i = 0; i < n; i += stride) {
        const b = Math.max(0, Math.min(BINS - 1, Math.floor((pressures[i] - pMin) * invSpan * (BINS - 1))));
        tmp[b].push(i);
      }
      for (let b = 0; b < BINS; b++) {
        if (tmp[b].length) {
          buckets.push({ color: turboColor(b / (BINS - 1)), indices: Int32Array.from(tmp[b]) });
        }
      }
    }

    const entry = { buckets, pMin, pMax };
    map.set(key, entry);
    return entry;
  }

  function drawDiscretizedParticles(pts) {
    const xs = pts.x || [];
    const ys = pts.y || [];
    const n = xs.length;
    if (n === 0) return;

    const cached = getParticleBuckets(pts, state.colorMode, 1);
    if (!cached) return;

    if (state.colorMode === "pressure") {
      const { pMin, pMax } = cached;
      const maxTxt = pMax >= 1000 ? `${(pMax / 1000).toFixed(1)}k` : pMax.toFixed(0);
      const midVal = (pMin + pMax) * 0.5;
      const midTxt = midVal >= 1000 ? `${(midVal * 0.001).toFixed(1)}k` : midVal.toFixed(0);
      const minTxt = pMin.toFixed(0);
      if ($("pLegMax").textContent !== maxTxt) $("pLegMax").textContent = maxTxt;
      if ($("pLegMid").textContent !== midTxt) $("pLegMid").textContent = midTxt;
      if ($("pLegMin").textContent !== minTxt) $("pLegMin").textContent = minTxt;
    }

    const r = state.dotSize;
    const half = r * 0.5;
    const { ox, oy } = plotCenter();
    const cx = state.cam.cx, cy = state.cam.cy, sc = state.cam.scale;
    const minSx = RULER_LEFT - r, maxSx = viewWidth + r, minSy = -r, maxSy = viewHeight;

    for (let b = 0; b < cached.buckets.length; b++) {
      const bucket = cached.buckets[b];
      const idxs = bucket.indices;
      ctx.fillStyle = bucket.color;
      for (let k = 0; k < idxs.length; k++) {
        const i = idxs[k];
        const sx = ox + (xs[i] - cx) * sc;
        const sy = oy - (ys[i] - cy) * sc;
        if (sx < minSx || sx > maxSx || sy < minSy || sy > maxSy) continue;
        ctx.fillRect(sx - half, sy - half, r, r);
      }
    }
  }

  function drawGhostNormals(ghosts) {
    const px = ghosts.px || [], py = ghosts.py || [];
    const gx = ghosts.gx || [], gy = ghosts.gy || [];
    const n = px.length;
    if (n === 0) return;
    const { ox, oy } = plotCenter();
    const cx = state.cam.cx, cy = state.cam.cy, sc = state.cam.scale;

    ctx.save();
    ctx.strokeStyle = "rgba(45, 212, 191, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const sx1 = ox + (px[i] - cx) * sc;
      const sy1 = oy - (py[i] - cy) * sc;
      const sx2 = ox + (gx[i] - cx) * sc;
      const sy2 = oy - (gy[i] - cy) * sc;
      ctx.moveTo(sx1, sy1);
      ctx.lineTo(sx2, sy2);
    }
    ctx.stroke();

    ctx.fillStyle = "rgba(45, 212, 191, 0.9)";
    for (let i = 0; i < n; i++) {
      const sx2 = ox + (gx[i] - cx) * sc;
      const sy2 = oy - (gy[i] - cy) * sc;
      ctx.fillRect(sx2 - 1.3, sy2 - 1.3, 2.6, 2.6);
    }
    ctx.restore();
  }

  function drawProbe(pr, isSel) {
    const p = worldToScreen(pr.x, pr.y);
    const col = PROBE_COLORS[pr.probeType] || "#c084fc";
    ctx.save();
    if (pr.probeType === "water_column") {
      // Vertical gauge ray upwards
      ctx.strokeStyle = isSel ? "#ffffff" : "rgba(74, 222, 128, 0.55)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x, Math.max(0, p.y - 90));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // Diamond marker
    const s = isSel ? 7.5 : 6;
    ctx.fillStyle = col;
    ctx.strokeStyle = isSel ? "#ffffff" : "#090e17";
    ctx.lineWidth = isSel ? 2 : 1.5;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y - s);
    ctx.lineTo(p.x + s, p.y);
    ctx.lineTo(p.x, p.y + s);
    ctx.lineTo(p.x - s, p.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.font = "700 10.5px 'Cascadia Code', monospace";
    const tw = ctx.measureText(pr.name).width;
    ctx.fillStyle = "rgba(9, 14, 23, 0.82)";
    ctx.fillRect(p.x + 8, p.y - 8, tw + 6, 15);
    ctx.fillStyle = col;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(pr.name, p.x + 11, p.y);
    ctx.restore();
  }

  function drawCallout(sx, sy, text) {
    ctx.save();
    ctx.font = "600 11px 'Cascadia Code', monospace";
    const tw = ctx.measureText(text).width;
    const pane = getXYPaneRect();
    sx = Math.max(tw / 2 + 50, Math.min(pane.w - tw / 2 - 9, sx));
    sy = Math.max(12, Math.min(pane.h - 36, sy));
    ctx.fillStyle = "rgba(15, 22, 35, 0.92)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(sx - tw / 2 - 6, sy - 10, tw + 12, 20, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e0f2fe";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, sx, sy);
    ctx.restore();
  }

  function drawDraftOverlay() {
    // Highlight clickable corner vertices when Fillet or Chamfer tool is active
    if (state.tool === "fillet" || state.tool === "chamfer") {
      ctx.save();
      for (const s of state.spec.shapes) {
        let pts = null;
        let closed = true;
        if (s.kind === "polygon") pts = s.vertices;
        else if (s.kind === "polyline") { pts = s.points; closed = Boolean(s.closed); }
        else if (s.kind === "rectangle" || s.kind === "regular_polygon") {
          const rings = shapePreviewRings(s);
          if (rings.length) pts = rings[0];
        }
        if (!pts || pts.length < 3) continue;
        for (let i = 0; i < pts.length; i++) {
          if (!closed && (i === 0 || i === pts.length - 1)) continue;
          const vp = worldToScreen(pts[i][0], pts[i][1]);
          ctx.fillStyle = state.tool === "fillet" ? "rgba(56, 189, 248, 0.9)" : "rgba(245, 158, 11, 0.9)";
          ctx.strokeStyle = "#0b1120";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(vp.x, vp.y, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Draw persistent measure ruler if present
    if (state.measureLine && (!state.draft || state.draft.kind !== "measure")) {
      const m = state.measureLine;
      const a = worldToScreen(m.x0, m.y0);
      const b = worldToScreen(m.x1, m.y1);
      const dx = m.x1 - m.x0, dy = m.y1 - m.y0;
      const dist = Math.hypot(dx, dy);
      const deg = (Math.atan2(dy, dx) * 180) / Math.PI;
      ctx.save();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#facc15";
      ctx.beginPath(); ctx.arc(a.x, a.y, 4, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(b.x, b.y, 4, 0, Math.PI * 2); ctx.fill();
      drawCallout((a.x + b.x) * 0.5, (a.y + b.y) * 0.5 - 18,
        `L=${dist.toFixed(4)}m  Δx=${dx.toFixed(3)}  Δy=${dy.toFixed(3)}  ${deg.toFixed(1)}°`);
      ctx.restore();
    }

    const d = state.draft;
    if (!d) return;
    ctx.save();
    if (d.kind === "rectangle" || (d.kind === "cutout" && d.cutoutKind === "rect")) {
      const x0 = Math.min(d.x0, d.x1), y0 = Math.min(d.y0, d.y1);
      const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
      const a = worldToScreen(x0, y0 + h);
      const b = worldToScreen(x0 + w, y0);
      const isCut = d.kind === "cutout";
      ctx.fillStyle = isCut ? "rgba(244, 63, 94, 0.22)" : "rgba(56, 189, 248, 0.18)";
      ctx.strokeStyle = isCut ? "#f43f5e" : "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.save();
      ctx.translate(a.x, b.y);
      ctx.rotate(-rectangleAngle());
      ctx.fillRect(0, 0, b.x - a.x, a.y - b.y);
      ctx.strokeRect(0, 0, b.x - a.x, a.y - b.y);
      ctx.restore();
      ctx.setLineDash([]);
      const angle = rectangleAngle();
      const label = worldToScreen(x0 + Math.cos(angle) * w / 2 - Math.sin(angle) * h,
        y0 + Math.sin(angle) * w / 2 + Math.cos(angle) * h);
      drawCallout(label.x, label.y - 16, `${isCut ? "Cut-Out " : ""}${w.toFixed(3)} × ${h.toFixed(3)} m`);
    } else if (d.kind === "circle" || (d.kind === "cutout" && d.cutoutKind === "circle")) {
      const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
      const c = worldToScreen(d.cx, d.cy);
      const rp = r * state.cam.scale;
      const isCut = d.kind === "cutout";
      ctx.fillStyle = isCut ? "rgba(244, 63, 94, 0.22)" : "rgba(56, 189, 248, 0.18)";
      ctx.strokeStyle = isCut ? "#f43f5e" : "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(c.x, c.y, rp, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      const edge = worldToScreen(d.x1, d.y1);
      ctx.beginPath();
      ctx.moveTo(c.x, c.y); ctx.lineTo(edge.x, edge.y);
      ctx.stroke();
      ctx.setLineDash([]);
      drawCallout((c.x + edge.x) * 0.5, (c.y + edge.y) * 0.5 - 16, `${isCut ? "Cut-Out " : ""}r = ${r.toFixed(3)} m`);
    } else if (d.kind === "regular_polygon") {
      const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
      const ang0 = Math.atan2(d.y1 - d.cy, d.x1 - d.cx);
      const sides = Math.max(3, Math.round(state.regPolySides) || 6);
      ctx.beginPath();
      for (let i = 0; i < sides; i++) {
        const a = ang0 + (2 * Math.PI * i) / sides;
        const p = worldToScreen(d.cx + r * Math.cos(a), d.cy + r * Math.sin(a));
        if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      const c = worldToScreen(d.cx, d.cy);
      drawCallout(c.x, c.y - 16, `${sides}-gon r = ${r.toFixed(3)} m`);
    } else if (d.kind === "arc") {
      const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
      const ang0 = Math.atan2(d.y1 - d.cy, d.x1 - d.cx);
      const sweep = ((Number(state.arcSweepDeg) || 90) * Math.PI) / 180;
      const segs = Math.max(4, Math.round(state.arcSegments) || 24);
      const pts = [];
      for (let i = 0; i <= segs; i++) {
        const a = ang0 + (sweep * i) / segs;
        pts.push([d.cx + r * Math.cos(a), d.cy + r * Math.sin(a)]);
      }
      if (pts.length >= 2 && r > 1e-6) {
        const thick = 3 * (Number(state.spec.dx) || 0.02);
        const side = $("selDrawWallSide").value || "right";
        const rings = computePolylineWallRings(pts, thick, side, false);
        if (rings.length) {
          ctx.beginPath();
          const p0 = worldToScreen(rings[0][0][0], rings[0][0][1]);
          ctx.moveTo(p0.x, p0.y);
          for (let i = 1; i < rings[0].length; i++) {
            const p = worldToScreen(rings[0][i][0], rings[0][i][1]);
            ctx.lineTo(p.x, p.y);
          }
          ctx.closePath();
          ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
          ctx.fill();
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
      const c = worldToScreen(d.cx, d.cy);
      drawCallout(c.x, c.y - 16, `Arc r=${r.toFixed(3)}m, ${state.arcSweepDeg}°`);
    } else if (d.kind === "guide" || d.kind === "measure") {
      const a = worldToScreen(d.x0, d.y0);
      const b = worldToScreen(d.x1, d.y1);
      const dx = d.x1 - d.x0, dy = d.y1 - d.y0;
      const dist = Math.hypot(dx, dy);
      const deg = (Math.atan2(dy, dx) * 180) / Math.PI;
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.setLineDash([]);
      drawCallout((a.x + b.x) * 0.5, (a.y + b.y) * 0.5 - 18,
        `L=${dist.toFixed(4)}m  Δx=${dx.toFixed(3)}  Δy=${dy.toFixed(3)}  ${deg.toFixed(1)}°`);
    } else if (d.kind === "polygon" || d.kind === "polyline") {
      const closing = d.kind === "polyline" && state.cursorInCanvas &&
        nearDraftStart(d, worldToScreen(state.cursorWorld.x, state.cursorWorld.y));
      const pts = closing ? d.points : d.points.concat([[state.cursorSnapped.x, state.cursorSnapped.y]]);
      if (d.kind === "polyline" && pts.length >= 2) {
        const thick = 3 * (Number(state.spec.dx) || 0.02);
        const side = $("selDrawWallSide").value || "right";
        const rings = computePolylineWallRings(pts, thick, side, closing);
        if (rings.length) {
          ctx.beginPath();
          for (const ring of rings) {
            ring.forEach(([x, y], i) => {
              const p = worldToScreen(x, y);
              if (i === 0) ctx.moveTo(p.x, p.y);
              else ctx.lineTo(p.x, p.y);
            });
            ctx.closePath();
          }
          ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
          ctx.fill("evenodd");
          ctx.strokeStyle = "#94a3b8";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }
      ctx.beginPath();
      const s0 = worldToScreen(pts[0][0], pts[0][1]);
      ctx.moveTo(s0.x, s0.y);
      for (let i = 1; i < pts.length; i++) {
        const sp = worldToScreen(pts[i][0], pts[i][1]);
        ctx.lineTo(sp.x, sp.y);
      }
      if (d.kind === "polygon" && pts.length >= 3) {
        ctx.closePath();
        ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
        ctx.fill();
      }
      if (closing) ctx.closePath();
      ctx.strokeStyle = closing ? "#34d399" : "#38bdf8";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      for (let i = 0; i < d.points.length; i++) {
        const vp = worldToScreen(d.points[i][0], d.points[i][1]);
        ctx.fillStyle = i === 0 ? "#22c55e" : "#38bdf8";
        ctx.beginPath();
        ctx.arc(vp.x, vp.y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (pts.length >= 2) {
        const prev = pts[pts.length - 2];
        const curr = pts[pts.length - 1];
        const segLen = Math.hypot(curr[0] - prev[0], curr[1] - prev[1]);
        const mid = worldToScreen(0.5 * (prev[0] + curr[0]), 0.5 * (prev[1] + curr[1]));
        const angle = Math.atan2(curr[1] - prev[1], curr[0] - prev[0]) * 180 / Math.PI;
        if (segLen > 1e-6) drawCallout(mid.x, mid.y - 16, `L = ${segLen.toFixed(3)} m · ${angle.toFixed(1)}°`);
      }
    }
    ctx.restore();
  }

  function drawRulers(major, tl, br, plotW, plotH) {
    // Left Y ruler
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(0, 0, RULER_LEFT, plotH);
    ctx.strokeStyle = "#233047";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(RULER_LEFT - 0.5, 0);
    ctx.lineTo(RULER_LEFT - 0.5, plotH);
    ctx.stroke();

    ctx.fillStyle = "#8ea0bb";
    ctx.font = "10px 'Cascadia Code', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yStart = Math.floor(br.y / major) * major;
    for (let y = yStart; y <= tl.y + major; y += major) {
      const sy = worldToScreen(0, y).y;
      if (sy < 6 || sy > plotH - 6) continue;
      ctx.strokeStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(RULER_LEFT - 5, Math.round(sy) + 0.5);
      ctx.lineTo(RULER_LEFT, Math.round(sy) + 0.5);
      ctx.stroke();
      ctx.fillText(fmtAxisTick(y, major), RULER_LEFT - 7, sy);
    }

    // Bottom X ruler
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(0, plotH, viewWidth, RULER_BOTTOM);
    ctx.strokeStyle = "#233047";
    ctx.beginPath();
    ctx.moveTo(0, plotH + 0.5);
    ctx.lineTo(viewWidth, plotH + 0.5);
    ctx.stroke();

    ctx.fillStyle = "#8ea0bb";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xStart = Math.floor(tl.x / major) * major;
    for (let x = xStart; x <= br.x + major; x += major) {
      const sx = worldToScreen(x, 0).x;
      if (sx < RULER_LEFT + 14 || sx > viewWidth - 14) continue;
      ctx.strokeStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(Math.round(sx) + 0.5, plotH);
      ctx.lineTo(Math.round(sx) + 0.5, plotH + 5);
      ctx.stroke();
      ctx.fillText(fmtAxisTick(x, major), sx, plotH + 7);
    }

    // Corner axis tag
    ctx.fillStyle = "#0b1019";
    ctx.fillRect(0, plotH, RULER_LEFT, RULER_BOTTOM);
    ctx.strokeStyle = "#233047";
    ctx.strokeRect(0.5, plotH + 0.5, RULER_LEFT - 1, RULER_BOTTOM - 1);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "700 9.5px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("X/Y m", RULER_LEFT * 0.5, plotH + RULER_BOTTOM * 0.5);
  }

  // ---------------------------------------------------------------------------
  // 3D Elevation Views (X-Z Front & Y-Z Side) and 3D Perspective Orbit View
  // ---------------------------------------------------------------------------
  function elevCamFor(axisH) {
    return axisH === "x" ? state.camXZ : state.camYZ;
  }

  function elevWorldToScreen(pane, axisH, wh, wz) {
    const cam = elevCamFor(axisH);
    const ox = pane.x + RULER_LEFT + (pane.w - RULER_LEFT) * 0.5;
    const oy = pane.y + (pane.h - RULER_BOTTOM) * 0.5;
    return {
      x: ox + (wh - cam.cx) * cam.scale,
      y: oy - (wz - cam.cy) * cam.scale,
    };
  }

  function elevScreenToWorld(pane, axisH, sx, sy) {
    const cam = elevCamFor(axisH);
    const ox = pane.x + RULER_LEFT + (pane.w - RULER_LEFT) * 0.5;
    const oy = pane.y + (pane.h - RULER_BOTTOM) * 0.5;
    return {
      h: cam.cx + (sx - ox) / cam.scale,
      z: cam.cy - (sy - oy) / cam.scale,
    };
  }

  function shapeAxisBounds(s) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    const rings = shapePreviewRings(s);
    for (const ring of rings) {
      for (const pt of ring) {
        if (pt[0] < minX) minX = pt[0];
        if (pt[0] > maxX) maxX = pt[0];
        if (pt[1] < minY) minY = pt[1];
        if (pt[1] > maxY) maxY = pt[1];
      }
    }
    if (s.kind === "stl") {
      const mesh = BuilderSTL.geometry(s);
      if (mesh) return {
        minX: mesh.min[0], maxX: mesh.max[0], minY: mesh.min[1], maxY: mesh.max[1],
        zMin: mesh.min[2], zMax: mesh.max[2],
      };
      const b = s.stlBounds || { min: [0, 0, 0], max: [0.2, 0.2, 0.2] };
      const sc = Number(s.scale) || 1.0;
      const tx = Number(s.tx) || 0.0;
      const ty = Number(s.ty) || 0.0;
      const tz = Number(s.tz) || 0.0;
      return {
        minX: b.min[0] * sc + tx, maxX: b.max[0] * sc + tx,
        minY: b.min[1] * sc + ty, maxY: b.max[1] * sc + ty,
        zMin: b.min[2] * sc + tz, zMax: b.max[2] * sc + tz,
      };
    }
    if (!Number.isFinite(minX)) { minX = 0; maxX = 0.2; minY = 0; maxY = 0.2; }
    const zMin = Number(s.zMin ?? 0);
    const zMax = Number(s.zMax ?? 0.4);
    return { minX, maxX, minY, maxY, zMin, zMax };
  }

  function elevShapeRect(pane, axisH, s) {
    const b = shapeAxisBounds(s);
    const h0 = axisH === "x" ? b.minX : b.minY;
    const h1 = axisH === "x" ? b.maxX : b.maxY;
    const p0 = elevWorldToScreen(pane, axisH, h0, b.zMax);
    const p1 = elevWorldToScreen(pane, axisH, h1, b.zMin);
    return { x: p0.x, y: p0.y, w: p1.x - p0.x, h: p1.y - p0.y, h0, h1, zMin: b.zMin, zMax: b.zMax };
  }

  function hitTestElevHandle(pane, axisH, sx, sy) {
    if (!state.selection || state.selection.kind !== "shape") return null;
    const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
    if (!s || s.kind === "stl") return null;
    const r = elevShapeRect(pane, axisH, s);
    const midX = r.x + r.w * 0.5;
    const handles = [
      { id: "zMax", x: midX, y: r.y },
      { id: "zMin", x: midX, y: r.y + r.h },
    ];
    for (const hd of handles) {
      if (Math.hypot(sx - hd.x, sy - hd.y) <= 9) return { shape: s, handle: hd.id };
    }
    return null;
  }

  function hitTestElevProbe(pane, axisH, sx, sy) {
    if (!state.showProbes) return null;
    for (let i = state.spec.probes.length - 1; i >= 0; i--) {
      const pr = state.spec.probes[i];
      const hv = axisH === "x" ? (Number(pr.x) || 0) : (Number(pr.y) || 0);
      const zv = Number(pr.z ?? 0);
      const pt = elevWorldToScreen(pane, axisH, hv, zv);
      if (Math.hypot(sx - pt.x, sy - pt.y) <= 10) return pr;
    }
    return null;
  }

  function hitTestElevShape(pane, axisH, sx, sy) {
    for (let i = state.spec.shapes.length - 1; i >= 0; i--) {
      const s = state.spec.shapes[i];
      if (!editable(s)) continue;
      if (s.kind === "stl") {
        const pos = elevScreenToWorld(pane, axisH, sx, sy);
        if ($("stlDisplay").value !== "off" && BuilderSTL.contains(s, pos.h, pos.z, axisH === "x" ? 0 : 1, 2)) return s;
        continue;
      }
      const r = elevShapeRect(pane, axisH, s);
      if (sx >= r.x - 4 && sx <= r.x + r.w + 4 && sy >= r.y - 4 && sy <= r.y + r.h + 4) {
        return s;
      }
    }
    return null;
  }

  function renderElevationPane(pane, axisH) {
    const cam = elevCamFor(axisH);
    const plotW = pane.w - RULER_LEFT;
    const plotH = pane.h - RULER_BOTTOM;
    const hLabel = axisH === "x" ? "X" : "Y";

    ctx.save();
    ctx.beginPath();
    ctx.rect(pane.x + RULER_LEFT, pane.y, plotW, plotH);
    ctx.clip();

    const major = niceGridStep(cam.scale);
    const minor = major / 5;
    const tl = elevScreenToWorld(pane, axisH, pane.x + RULER_LEFT, pane.y);
    const br = elevScreenToWorld(pane, axisH, pane.x + pane.w, pane.y + plotH);

    if (minor * cam.scale >= 8) {
      ctx.strokeStyle = "rgba(35, 48, 71, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let h = Math.floor(tl.h / minor) * minor; h <= br.h + minor; h += minor) {
        const sx = Math.round(elevWorldToScreen(pane, axisH, h, 0).x) + 0.5;
        ctx.moveTo(sx, pane.y); ctx.lineTo(sx, pane.y + plotH);
      }
      for (let z = Math.floor(br.z / minor) * minor; z <= tl.z + minor; z += minor) {
        const sy = Math.round(elevWorldToScreen(pane, axisH, 0, z).y) + 0.5;
        ctx.moveTo(pane.x + RULER_LEFT, sy); ctx.lineTo(pane.x + pane.w, sy);
      }
      ctx.stroke();
    }

    ctx.strokeStyle = "rgba(51, 65, 85, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let h = Math.floor(tl.h / major) * major; h <= br.h + major; h += major) {
      const sx = Math.round(elevWorldToScreen(pane, axisH, h, 0).x) + 0.5;
      ctx.moveTo(sx, pane.y); ctx.lineTo(sx, pane.y + plotH);
    }
    for (let z = Math.floor(br.z / major) * major; z <= tl.z + major; z += major) {
      const sy = Math.round(elevWorldToScreen(pane, axisH, 0, z).y) + 0.5;
      ctx.moveTo(pane.x + RULER_LEFT, sy); ctx.lineTo(pane.x + pane.w, sy);
    }
    ctx.stroke();

    // Z=0 ground line & H=0 axis
    const z0 = elevWorldToScreen(pane, axisH, 0, 0);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(pane.x + RULER_LEFT, z0.y); ctx.lineTo(pane.x + pane.w, z0.y);
    ctx.stroke();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.3)";
    ctx.beginPath();
    ctx.moveTo(z0.x, pane.y); ctx.lineTo(z0.x, pane.y + plotH);
    ctx.stroke();

    // Projected particles (bucketed by color, zero per-particle object allocations)
    if (state.showParticles && state.discretization && state.discretization.particles) {
      const pts = state.discretization.particles;
      const hs = axisH === "x" ? pts.x : pts.y;
      const zs = pts.z;
      const n = hs ? hs.length : 0;
      if (n > 0 && zs && zs.length === n) {
        const cached = getParticleBuckets(pts, state.colorMode, 1);
        if (cached) {
          const r = Math.max(1.2, state.dotSize * 0.72);
          const half = r * 0.5;
          const ox = pane.x + RULER_LEFT + plotW * 0.5;
          const oy = pane.y + plotH * 0.5;
          const cx = cam.cx, cy = cam.cy, sc = cam.scale;
          const minSx = pane.x + RULER_LEFT - r, maxSx = pane.x + pane.w + r;
          const minSy = pane.y - r, maxSy = pane.y + plotH + r;
          if (state.highlightShapes) {
            ctx.save();
            ctx.globalAlpha = 0.22;
          }
          for (let b = 0; b < cached.buckets.length; b++) {
            const bucket = cached.buckets[b];
            const idxs = bucket.indices;
            ctx.fillStyle = bucket.color;
            for (let k = 0; k < idxs.length; k++) {
              const i = idxs[k];
              const sx = ox + (hs[i] - cx) * sc;
              const sy = oy - (zs[i] - cy) * sc;
              if (sx < minSx || sx > maxSx || sy < minSy || sy > maxSy) continue;
              ctx.fillRect(sx - half, sy - half, r, r);
            }
          }
          if (state.highlightShapes) {
            ctx.restore();
          }
        }
      }
    }

    // Shape Z-boxes
    if (state.showOutlines || state.highlightShapes) {
      for (const s of state.spec.shapes) {
        if (s.kind === "stl") continue;
        const r = elevShapeRect(pane, axisH, s);
        const pal = TYPE_COLORS[s.type] || TYPE_COLORS.Fluid;
        const isSel = regionSelected(s.id);
        ctx.fillStyle = state.highlightShapes ? pal.highlightFill : pal.fill;
        ctx.fillRect(r.x, r.y, r.w, r.h);
        ctx.strokeStyle = isSel ? "#ffffff" : pal.stroke;
        ctx.lineWidth = state.highlightShapes ? (isSel ? 2.8 : 2.0) : (isSel ? 2.2 : 1.4);
        ctx.strokeRect(r.x, r.y, r.w, r.h);

        if (r.w > 26 && r.h > 14) {
          ctx.fillStyle = isSel ? "#ffffff" : "#e2e8f0";
          ctx.font = "600 10px 'Segoe UI', sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`${s.name} [${r.zMin.toFixed(2)}..${r.zMax.toFixed(2)}]`, r.x + r.w * 0.5, r.y + r.h * 0.5);
        }

        // Draggable Z-handles for selected shape
        if (isSel) {
          const midX = r.x + r.w * 0.5;
          for (const hy of [r.y, r.y + r.h]) {
            ctx.fillStyle = "#0b1019";
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(midX, hy, 5.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
      }
    }

    drawMeshes((x, y, z) => ({
      ...elevWorldToScreen(pane, axisH, axisH === "x" ? x : y, z),
      depth: axisH === "x" ? y : -x,
    }));

    // Probes
    if (state.showProbes) {
      for (const pr of state.spec.probes) {
        const hv = axisH === "x" ? (Number(pr.x) || 0) : (Number(pr.y) || 0);
        const zv = Number(pr.z ?? 0);
        const pt = elevWorldToScreen(pane, axisH, hv, zv);
        const isSel = state.selection && state.selection.kind === "probe" && state.selection.id === pr.id;
        const col = PROBE_COLORS[pr.probeType] || "#c084fc";
        ctx.strokeStyle = isSel ? "#ffffff" : col;
        ctx.lineWidth = isSel ? 2.2 : 1.5;
        ctx.beginPath();
        ctx.moveTo(pt.x - 6, pt.y); ctx.lineTo(pt.x + 6, pt.y);
        ctx.moveTo(pt.x, pt.y - 6); ctx.lineTo(pt.x, pt.y + 6);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = isSel ? "#ffffff" : col;
        ctx.font = "600 10px 'Cascadia Code', monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(pr.name || "Probe", pt.x + 7, pt.y - 3);
      }
    }

    // Pane title badge
    ctx.fillStyle = "rgba(11, 16, 25, 0.78)";
    ctx.fillRect(pane.x + RULER_LEFT + 8, pane.y + 8, 178, 20);
    ctx.fillStyle = "#7dd3fc";
    ctx.font = "700 10px 'Cascadia Code', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`${axisH === "x" ? "FRONT" : "SIDE"} (${hLabel}-Z) · Drag Z handles`, pane.x + RULER_LEFT + 14, pane.y + 18);

    ctx.restore();

    // Elevation Rulers
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(pane.x, pane.y, RULER_LEFT, plotH);
    ctx.fillRect(pane.x, pane.y + plotH, pane.w, RULER_BOTTOM);
    ctx.strokeStyle = "#233047";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pane.x + RULER_LEFT - 0.5, pane.y);
    ctx.lineTo(pane.x + RULER_LEFT - 0.5, pane.y + plotH);
    ctx.moveTo(pane.x, pane.y + plotH + 0.5);
    ctx.lineTo(pane.x + pane.w, pane.y + plotH + 0.5);
    ctx.stroke();

    ctx.fillStyle = "#8ea0bb";
    ctx.font = "10px 'Cascadia Code', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let z = Math.floor(br.z / major) * major; z <= tl.z + major; z += major) {
      const sy = elevWorldToScreen(pane, axisH, 0, z).y;
      if (sy < pane.y + 6 || sy > pane.y + plotH - 6) continue;
      ctx.fillText(fmtAxisTick(z, major), pane.x + RULER_LEFT - 6, sy);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let h = Math.floor(tl.h / major) * major; h <= br.h + major; h += major) {
      const sx = elevWorldToScreen(pane, axisH, h, 0).x;
      if (sx < pane.x + RULER_LEFT + 14 || sx > pane.x + pane.w - 14) continue;
      ctx.fillText(fmtAxisTick(h, major), sx, pane.y + plotH + 7);
    }

    ctx.fillStyle = "#0b1019";
    ctx.fillRect(pane.x, pane.y + plotH, RULER_LEFT, RULER_BOTTOM);
    ctx.strokeStyle = "#233047";
    ctx.strokeRect(pane.x + 0.5, pane.y + plotH + 0.5, RULER_LEFT - 1, RULER_BOTTOM - 1);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "700 9.5px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${hLabel}/Z m`, pane.x + RULER_LEFT * 0.5, pane.y + plotH + RULER_BOTTOM * 0.5);
  }

  function makeOrbitBasis() {
    const { target, yaw, pitch, dist } = state.orbit;
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const eye = [
      target[0] + dist * cp * cy,
      target[1] + dist * cp * sy,
      target[2] + dist * sp,
    ];
    // Forward vector from eye to target
    const fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    const F = [fx / fl, fy / fl, fz / fl];
    // Right = normalize(F x WorldUp(0,0,1))
    let rx = F[1], ry = -F[0], rz = 0;
    const rl = Math.hypot(rx, ry, rz);
    const R = rl > 1e-6 ? [rx / rl, ry / rl, 0] : [1, 0, 0];
    // Up = R x F
    const U = [
      R[1] * F[2] - R[2] * F[1],
      R[2] * F[0] - R[0] * F[2],
      R[0] * F[1] - R[1] * F[0],
    ];
    return { eye, F, R, U };
  }

  function project3D(pane, basis, x, y, z) {
    const dx = x - basis.eye[0];
    const dy = y - basis.eye[1];
    const dz = z - basis.eye[2];
    const cz = dx * basis.F[0] + dy * basis.F[1] + dz * basis.F[2];
    if (cz <= 0.02) return null;
    const cx = dx * basis.R[0] + dy * basis.R[1] + dz * basis.R[2];
    const cy = dx * basis.U[0] + dy * basis.U[1] + dz * basis.U[2];
    const f = (pane.h * 0.5) / Math.tan((state.orbit.fov * Math.PI) / 360);
    return {
      x: pane.x + pane.w * 0.5 + (cx / cz) * f,
      y: pane.y + pane.h * 0.5 - (cy / cz) * f,
      depth: cz,
    };
  }

  function pickOrbit(pane, x, y) {
    const basis = makeOrbitBasis();
    const { eye, F, R, U } = basis;
    let hit = null;
    let radius = 9;
    if (state.showProbes) {
      for (const p of state.spec.probes) {
        const q = project3D(pane, basis, p.x, p.y, p.z ?? 0);
        if (!q) continue;
        const distance = Math.hypot(x - q.x, y - q.y);
        if (distance <= radius) {
          radius = distance;
          hit = { kind: "probe", id: p.id };
        }
      }
    }
    if (hit || !(state.showOutlines || state.highlightShapes)) return hit;

    // Invert project3D so the ray parameter is camera depth.
    const f = pane.h * 0.5 / Math.tan(state.orbit.fov * Math.PI / 360);
    const rx = (x - pane.x - pane.w / 2) / f;
    const ry = (pane.y + pane.h / 2 - y) / f;
    const [dx, dy, dz] = F.map((v, i) => v + rx * R[i] + ry * U[i]);
    let nearest = Infinity;
    for (const s of state.spec.shapes) {
      if (!editable(s)) continue;
      const accept = t => {
        if (t > 0.02 && t <= nearest) {
          nearest = t;
          hit = { kind: "shape", id: s.id };
        }
      };
      const rings = shapePreviewRings(s);
      if (!rings.length && s.kind === "stl" && typeof BuilderSTL !== "undefined") {
        if ($("stlDisplay").value === "off") continue;
        const vertices = BuilderSTL.geometry(s)?.xyz;
        if (!vertices) continue;
        // Two-sided ray/triangle intersection for mesh previews.
        for (let i = 0; i < vertices.length; i += 9) {
          const ax = vertices[i], ay = vertices[i+1], az = vertices[i+2];
          const bx = vertices[i+3]-ax, by = vertices[i+4]-ay, bz = vertices[i+5]-az;
          const cx = vertices[i+6]-ax, cy = vertices[i+7]-ay, cz = vertices[i+8]-az;
          const px = dy*cz-dz*cy, py = dz*cx-dx*cz, pz = dx*cy-dy*cx;
          const det = bx*px + by*py + bz*pz;
          if (!det) continue;
          const ex = eye[0]-ax, ey = eye[1]-ay, ez = eye[2]-az;
          const u = (ex*px + ey*py + ez*pz) / det;
          if (u < 0 || u > 1) continue;
          const qx = ey*bz-ez*by, qy = ez*bx-ex*bz, qz = ex*by-ey*bx;
          const v = (dx*qx + dy*qy + dz*qz) / det;
          if (v >= 0 && u + v <= 1) accept((cx*qx + cy*qy + cz*qz) / det);
        }
        continue;
      }
      const z0 = Number(s.zMin ?? 0), z1 = Number(s.zMax ?? 0.4);
      for (const z of [z0, z1]) {
        const t = (z - eye[2]) / dz;
        if (t > 0.02 && t <= nearest && pointInShape(eye[0] + t*dx, eye[1] + t*dy, s)) accept(t);
      }
      // Intersect vertical faces, including the walls of cut-outs.
      for (const ring of rings) {
        for (let i = 0; i < ring.length; i++) {
          const [ax, ay] = ring[i], [bx, by] = ring[(i+1) % ring.length];
          const ex = bx-ax, ey = by-ay, qx = ax-eye[0], qy = ay-eye[1];
          const det = dx*ey - dy*ex;
          if (!det) continue;
          const u = (qx*dy - qy*dx) / det;
          if (u < 0 || u > 1) continue;
          const t = (qx*ey - qy*ex) / det;
          const z = eye[2] + t*dz;
          if (z >= z0 && z <= z1) accept(t);
        }
      }
    }
    return hit;
  }

  function renderOrbit3DPane(pane) {
    ctx.fillStyle = "#080d16";
    ctx.fillRect(pane.x, pane.y, pane.w, pane.h);

    const basis = makeOrbitBasis();

    // 1. Ground grid at z = 0 around target
    const [tx, ty] = state.orbit.target;
    const span = Math.max(0.5, state.orbit.dist * 0.65);
    const step = niceGridStep(Math.min(pane.w, pane.h) / (span * 2.5));
    const gx0 = Math.floor((tx - span) / step) * step;
    const gx1 = Math.ceil((tx + span) / step) * step;
    const gy0 = Math.floor((ty - span) / step) * step;
    const gy1 = Math.ceil((ty + span) / step) * step;

    ctx.strokeStyle = "rgba(51, 65, 85, 0.38)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = gx0; x <= gx1 + 1e-6; x += step) {
      const a = project3D(pane, basis, x, gy0, 0);
      const b = project3D(pane, basis, x, gy1, 0);
      if (a && b) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
    }
    for (let y = gy0; y <= gy1 + 1e-6; y += step) {
      const a = project3D(pane, basis, gx0, y, 0);
      const b = project3D(pane, basis, gx1, y, 0);
      if (a && b) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
    }
    ctx.stroke();

    // 2. Origin RGB Axes Triad
    const axisLen = Math.max(0.15, span * 0.35);
    const o3 = project3D(pane, basis, 0, 0, 0);
    if (o3) {
      const axes = [
        { p: [axisLen, 0, 0], col: "#f87171", lbl: "X" },
        { p: [0, axisLen, 0], col: "#4ade80", lbl: "Y" },
        { p: [0, 0, axisLen], col: "#38bdf8", lbl: "Z" },
      ];
      for (const ax of axes) {
        const e3 = project3D(pane, basis, ax.p[0], ax.p[1], ax.p[2]);
        if (!e3) continue;
        ctx.strokeStyle = ax.col;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(o3.x, o3.y); ctx.lineTo(e3.x, e3.y);
        ctx.stroke();
        ctx.fillStyle = ax.col;
        ctx.font = "700 10px 'Cascadia Code', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(ax.lbl, e3.x + (e3.x - o3.x) * 0.08, e3.y + (e3.y - o3.y) * 0.08);
      }
    }

    // 3 & 4. 3D Prism Faces & 3D Particles
    const draw3DShapes = () => {
      if (!(state.showOutlines || state.highlightShapes)) return;
      const faces = [];
      for (const s of state.spec.shapes) {
        const rings = shapePreviewRings(s);
        const z0 = Number(s.zMin ?? 0);
        const z1 = Number(s.zMax ?? 0.4);
        const pal = TYPE_COLORS[s.type] || TYPE_COLORS.Fluid;
        const isSel = regionSelected(s.id);
        const faceFill = state.highlightShapes ? pal.highlightFill : pal.fill;
        const capLw = state.highlightShapes ? (isSel ? 2.6 : 1.6) : (isSel ? 2.0 : 1.1);
        const sideLw = state.highlightShapes ? (isSel ? 2.3 : 1.3) : (isSel ? 1.8 : 0.9);

        for (const ring of rings) {
          if (ring.length < 3) continue;
          const bot = [], top = [];
          let valid = true;
          let sumD = 0;
          for (const pt of ring) {
            const pb = project3D(pane, basis, pt[0], pt[1], z0);
            const pt2 = project3D(pane, basis, pt[0], pt[1], z1);
            if (!pb || !pt2) { valid = false; break; }
            bot.push(pb);
            top.push(pt2);
            sumD += pb.depth + pt2.depth;
          }
          if (!valid) continue;

          // Bottom & top caps
          faces.push({ pts: bot, depth: sumD / (2 * ring.length) + 0.01, fill: faceFill, stroke: isSel ? "#ffffff" : pal.stroke, lw: capLw });
          faces.push({ pts: top, depth: sumD / (2 * ring.length) - 0.01, fill: faceFill, stroke: isSel ? "#ffffff" : pal.stroke, lw: capLw });

          // Side quads (subsample very dense circles to keep 60fps crisp)
          const stride = ring.length > 24 ? Math.ceil(ring.length / 24) : 1;
          for (let i = 0; i < ring.length; i += stride) {
            const j = (i + stride) % ring.length;
            const q = [bot[i], bot[j], top[j], top[i]];
            const qd = 0.25 * (q[0].depth + q[1].depth + q[2].depth + q[3].depth);
            faces.push({ pts: q, depth: qd, fill: faceFill, stroke: isSel ? "#ffffff" : pal.stroke, lw: sideLw });
          }
        }
      }
      faces.sort((a, b) => b.depth - a.depth);
      for (const f of faces) {
        ctx.beginPath();
        ctx.moveTo(f.pts[0].x, f.pts[0].y);
        for (let i = 1; i < f.pts.length; i++) ctx.lineTo(f.pts[i].x, f.pts[i].y);
        ctx.closePath();
        ctx.fillStyle = f.fill;
        ctx.fill();
        ctx.strokeStyle = f.stroke;
        ctx.lineWidth = f.lw;
        ctx.stroke();
      }
    };

    const draw3DParticles = () => {
      if (!(state.showParticles && state.discretization && state.discretization.particles)) return;
      const pts = state.discretization.particles;
      const xs = pts.x, ys = pts.y, zs = pts.z;
      const n = xs ? xs.length : 0;
      if (n > 0 && zs && zs.length === n) {
        const stride = n > 12000 ? Math.ceil(n / 12000) : 1;
        const cached = getParticleBuckets(pts, state.colorMode, stride);
        if (!cached) return;
        const baseR = Math.max(1.3, state.dotSize * 0.72);
        const half = baseR * 0.5;
        const ex = basis.eye[0], ey = basis.eye[1], ez = basis.eye[2];
        const Fx = basis.F[0], Fy = basis.F[1], Fz = basis.F[2];
        const Rx = basis.R[0], Ry = basis.R[1], Rz = basis.R[2];
        const Ux = basis.U[0], Uy = basis.U[1], Uz = basis.U[2];
        const f = (pane.h * 0.5) / Math.tan((state.orbit.fov * Math.PI) / 360);
        const midX = pane.x + pane.w * 0.5;
        const midY = pane.y + pane.h * 0.5;
        const minX = pane.x, maxX = pane.x + pane.w;
        const minY = pane.y, maxY = pane.y + pane.h;
        if (state.highlightShapes) {
          ctx.save();
          ctx.globalAlpha = 0.22;
        }
        for (let b = 0; b < cached.buckets.length; b++) {
          const bucket = cached.buckets[b];
          const idxs = bucket.indices;
          ctx.fillStyle = bucket.color;
          for (let k = 0; k < idxs.length; k++) {
            const i = idxs[k];
            const dx = xs[i] - ex, dy = ys[i] - ey, dz = zs[i] - ez;
            const cz = dx * Fx + dy * Fy + dz * Fz;
            if (cz <= 0.02) continue;
            const invZ = f / cz;
            const sx = midX + (dx * Rx + dy * Ry + dz * Rz) * invZ;
            const sy = midY - (dx * Ux + dy * Uy + dz * Uz) * invZ;
            if (sx < minX || sx > maxX || sy < minY || sy > maxY) continue;
            ctx.fillRect(sx - half, sy - half, baseR, baseR);
          }
        }
        if (state.highlightShapes) {
          ctx.restore();
        }
      }
    };

    if (state.highlightShapes) {
      draw3DParticles();
      draw3DShapes();
    } else {
      draw3DShapes();
      draw3DParticles();
    }

    drawMeshes((x, y, z) => project3D(pane, basis, x, y, z));

    // 5. 3D Probes
    if (state.showProbes) {
      for (const pr of state.spec.probes) {
        const sp = project3D(pane, basis, Number(pr.x) || 0, Number(pr.y) || 0, Number(pr.z ?? 0));
        if (!sp) continue;
        const isSel = state.selection && state.selection.kind === "probe" && state.selection.id === pr.id;
        const col = PROBE_COLORS[pr.probeType] || "#c084fc";
        ctx.strokeStyle = isSel ? "#ffffff" : col;
        ctx.lineWidth = isSel ? 2.2 : 1.5;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, 4.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = isSel ? "#ffffff" : col;
        ctx.font = "600 10px 'Cascadia Code', monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(pr.name || "Probe", sp.x + 7, sp.y - 3);
      }
    }

    // Corner label
    ctx.fillStyle = "rgba(11, 16, 25, 0.78)";
    ctx.fillRect(pane.x + 8, pane.y + pane.h - 24, 245, 18);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 9.5px 'Cascadia Code', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("3D ORBIT · Drag rotate · Right-drag pan · Wheel zoom", pane.x + 14, pane.y + pane.h - 15);
  }

  function setOrbitPreset(preset) {
    if (preset === "iso") { state.orbit.yaw = -0.68; state.orbit.pitch = 0.48; }
    else if (preset === "top") { state.orbit.yaw = -Math.PI / 2; state.orbit.pitch = 1.48; }
    else if (preset === "front") { state.orbit.yaw = -Math.PI / 2; state.orbit.pitch = 0.04; }
    else if (preset === "side") { state.orbit.yaw = 0.0; state.orbit.pitch = 0.04; }
    renderCanvas();
  }

  function setViewMode(mode) {
    if (Number(state.spec.dimensions) !== 3) mode = "xy";
    state.viewMode = mode;
    document.querySelectorAll("#viewModeBar .view-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === mode);
    });
    const showOrbitPresets = (mode === "3d" || mode === "split") && Number(state.spec.dimensions) === 3;
    $("orbitPresetBar").classList.toggle("hidden", !showOrbitPresets);
    updateDimModePill();
    renderCanvas();
  }

  function updateDimModePill() {
    const is3D = Number(state.spec.dimensions) === 3;
    $("probeStart").placeholder = $("probeEnd").placeholder = is3D ? "x, y, z" : "x, y";
    if (!is3D) {
      $("dimModePill").textContent = "2D · X horizontal, Y vertical";
      return;
    }
    const labels = {
      xy: "3D · Plan (X-Y)",
      xz: "3D · Front Elevation (X-Z)",
      yz: "3D · Side Elevation (Y-Z)",
      "3d": "3D · Perspective Orbit",
      split: "3D · Split (X-Y | 3D | X-Z)",
    };
    $("dimModePill").textContent = labels[state.viewMode] || "3D";
  }

  // ---------------------------------------------------------------------------
  // Canvas Pointer & Keyboard Interaction
  // ---------------------------------------------------------------------------
  function getCanvasPos(ev) {
    const rect = canvas.getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  }

  function nextGroupMarker(type) {
    if (type === "Fixed") return 1;
    if (type === "Fluid") return 2;
    const used = state.spec.shapes.map((s) => Number(s.groupMarker) || 0);
    return Math.max(3, ...used) + 1;
  }

  function makeNewShapeBase(kind, preferredType) {
    const type = preferredType || $("selDrawType").value || "Fluid";
    const count = state.spec.shapes.length + 1;
    const base = {
      id: makeId(kind),
      name: `${type}_${count}`,
      type,
      groupMarker: nextGroupMarker(type),
      kind,
      sampling: "lattice",
      includeSurface: type !== "Fluid",
      offset: 0.0,
      normalMode: "auto",
      zMin: Number.isFinite(state.defaultZMin) ? state.defaultZMin : 0.0,
      zMax: Number.isFinite(state.defaultZMax) && state.defaultZMax > (state.defaultZMin ?? 0) ? state.defaultZMax : (Number(state.defaultZMin) || 0) + 0.4,
      hydrostatic: type === "Fluid" && (Number(state.spec.constants.g) || 0) > 0,
      waterLevel: null,
    };
    if (type === "Moving") {
      base.motion = { velocity: 0.5, startTime: 0.0, duration: Number(state.spec.simulationTime) || 2.0, dirX: 1.0, dirY: 0.0, dirZ: 0.0, moveParticles: true };
    }
    if (type === "Floating") {
      base.floating = { relativeWeight: 0.7, pauseTime: 0.0 };
    }
    return base;
  }

  function nearDraftStart(draft, pos) {
    if (draft.points.length < 3) return false;
    if (draft.kind === "polyline" &&
        new Set(draft.points.map(point => point.map(roundCoord).join(","))).size < 3) return false;
    const first = worldToScreen(...draft.points[0]);
    return Math.hypot(pos.x - first.x, pos.y - first.y) <= 10;
  }

  function finalizeDraftPoly(closeWall = false) {
    const d = state.draft;
    if (!d) return;
    if (d.kind === "polygon" && d.points.length >= 3) {
      pushUndo();
      const s = makeNewShapeBase("polygon");
      s.vertices = d.points.map(([x, y]) => [roundCoord(x), roundCoord(y)]);
      state.spec.shapes.push(s);
      state.selection = { kind: "shape", id: s.id };
      state.draft = null;
      refreshAfterGeometryEdit();
    } else if (d.kind === "polyline" && d.points.length >= 2) {
      pushUndo();
      const wallType = $("selDrawType").value === "Fluid" ? "Fixed" : $("selDrawType").value;
      const s = makeNewShapeBase("polyline", wallType);
      s.name = `Wall_${state.spec.shapes.length + 1}`;
      s.points = d.points.map(([x, y]) => [roundCoord(x), roundCoord(y)]);
      s.thickness = roundCoord(3 * (Number(state.spec.dx) || 0.02));
      s.side = $("selDrawWallSide").value || "right";
      s.closed = closeWall;
      // Insert Fixed walls before Fluid regions by default so wall owns overlapping lattice points!
      const firstFluidIdx = state.spec.shapes.findIndex((sh) => sh.type === "Fluid");
      if (wallType !== "Fluid" && firstFluidIdx >= 0) {
        state.spec.shapes.splice(firstFluidIdx, 0, s);
      } else {
        state.spec.shapes.push(s);
      }
      state.selection = { kind: "shape", id: s.id };
      state.draft = null;
      refreshAfterGeometryEdit();
    } else {
      state.draft = null;
      renderCanvas();
    }
  }

  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  canvas.addEventListener("mousedown", (ev) => {
    const pos = getCanvasPos(ev);
    const pane = paneAt(pos.x, pos.y);
    if (zoneTool && ev.button === 0 && !state.spaceDown) {
      ev.preventDefault();
      if (pane.kind !== "xy") return showToast("Draw in X-Y.", "info");
      zoneTool.start = zonePoint(ev);
      return;
    }
    if (timeline.active) stopTimeline();
    if (jointPreview && ev.button === 0 && !state.spaceDown && pane.kind === "xy") {
      ev.preventDefault();
      jointPreview.start = jointPreview.end = screenToWorld(pos.x,pos.y);
      jointPreview.dragging = true;
      return;
    }
    if (jointPick && ev.button === 0 && !state.spaceDown) {
      ev.preventDefault();
      if (pane.kind !== "xy") return showToast("Pick an anchor in X-Y.", "info");
      const w = screenToWorld(pos.x,pos.y);
      const pt = measurePoint(w.x,w.y,ev.altKey,"both");
      const inputs = $("jointAnchor").querySelectorAll("input");
      inputs[0].value = pt.x;
      inputs[1].value = pt.y;
      $("pickJoint").click();
      return;
    }
    if (portAction && ev.button === 0 && !state.spaceDown) {
      placePort(pane,pos);
      ev.preventDefault();
      return;
    }
    if (gizmo.active) {
      if (ev.button === 2) gizmo.finish(false);
      return;
    }
    const planEdit = pane.kind === "xy" && (ev.shiftKey || hitTestHandle(pos.x, pos.y)?.shape.kind === "rectangle");
    if (ev.button === 0 && !state.spaceDown && !state.pieMenu.open && !planEdit && gizmo.start(pane, pos)) {
      if (state.selection) showSettingsTab("properties");
      ev.preventDefault();
      return;
    }

    // 3D Orbit pane interaction
    if (pane.kind === "3d") {
      const isPan = ev.button === 1 || ev.button === 2 || (ev.button === 0 && (state.spaceDown || ev.shiftKey));
      state.orbitDrag = {
        mode: isPan ? "pan" : "rotate",
        sx: pos.x,
        sy: pos.y,
        yaw: state.orbit.yaw,
        pitch: state.orbit.pitch,
        target: state.orbit.target.slice(),
        pane,
      };
      canvas.classList.add("panning");
      return;
    }

    // Elevation pane (X-Z / Y-Z) interaction
    if (pane.kind === "xz" || pane.kind === "yz") {
      const axisH = pane.kind === "xz" ? "x" : "y";
      const cam = elevCamFor(axisH);
      if (ev.button === 1 || ev.button === 2 || (ev.button === 0 && state.spaceDown)) {
        state.elevDrag = { kind: "pan", pane, axisH, sx: pos.x, sy: pos.y, cx: cam.cx, cy: cam.cy };
        canvas.classList.add("panning");
        return;
      }
      if (ev.button !== 0) return;

      const ew = elevScreenToWorld(pane, axisH, pos.x, pos.y);
      const hitH = hitTestElevHandle(pane, axisH, pos.x, pos.y);
      if (hitH) {
        showSettingsTab("properties");
        pushUndo();
        state.elevDrag = {
          kind: "z_handle",
          pane,
          axisH,
          shape: hitH.shape,
          handle: hitH.handle,
          origZMin: Number(hitH.shape.zMin ?? 0),
          origZMax: Number(hitH.shape.zMax ?? 0.4),
        };
        return;
      }
      const hitP = hitTestElevProbe(pane, axisH, pos.x, pos.y);
      if (hitP) {
        state.selection = { kind: "probe", id: hitP.id };
        pushUndo();
        state.elevDrag = {
          kind: "move_probe",
          pane,
          axisH,
          probe: hitP,
          startW: ew,
          origH: axisH === "x" ? (Number(hitP.x) || 0) : (Number(hitP.y) || 0),
          origZ: Number(hitP.z ?? 0),
          moved: false,
        };
        renderRegionsList(); renderProbeList(); renderInspector(); renderCanvas();
        return;
      }
      const hitS = hitTestElevShape(pane, axisH, pos.x, pos.y);
      if (hitS) {
        state.selection = { kind: "shape", id: hitS.id };
        pushUndo();
        state.elevDrag = {
          kind: "move_shape",
          pane,
          axisH,
          shape: hitS,
          startW: ew,
          origShape: deepClone(hitS),
          moved: false,
        };
        renderRegionsList(); renderProbeList(); renderInspector(); renderCanvas();
        return;
      }
      state.selection = null;
      renderRegionsList(); renderProbeList(); renderInspector(); renderCanvas();
      return;
    }

    const w = screenToWorld(pos.x, pos.y);
    const sw = drawingPoint(w, ev.altKey);

    if (state.pieMenu.open) {
      closePieMenu();
    }

    // Active interactive transform or pivot-pick mode
    if (state.transformOp) {
      if (ev.button === 2) {
        cancelInteractiveTransform();
        return;
      }
      if (ev.button === 0) {
        if (state.transformOp.kind === "pick_pivot") {
          state.transformPivot = { x: sw.x, y: sw.y };
          state.transformOp = null;
          canvas.style.cursor = "";
          showToast(`Pivot set to (${sw.x.toFixed(3)}, ${sw.y.toFixed(3)}). Right-click or press Q for pie menu.`, "info", 2800);
          renderCanvas();
        } else {
          commitInteractiveTransform();
        }
        return;
      }
    }

    // Pan with Middle button, Right button, or Space + Left button
    if (ev.button === 1 || ev.button === 2 || (ev.button === 0 && state.spaceDown)) {
      state.panning = true;
      state.panStart = {
        sx: pos.x,
        sy: pos.y,
        cx: state.cam.cx,
        cy: state.cam.cy,
        rightClick: ev.button === 2,
        startW: w,
      };
      canvas.classList.add("panning");
      return;
    }
    if (ev.button !== 0) return;

    if (["rectangle", "regular_polygon", "circle"].includes(state.tool) && !updateDrawInputs()) {
      $("drawDimensions").querySelector("input:invalid")?.reportValidity();
      return;
    }
    if (state.tool === "box_select") {
      state.box = { start: pos, end: pos, add: ev.shiftKey };
      return;
    }
    if (state.tool === "select") {
      if (ev.shiftKey) {
        state.box = { start: pos, end: pos, add: true };
        return;
      }
      // 1. Check handles of currently selected shape
      const hitH = hitTestHandle(pos.x, pos.y);
      if (hitH) {
        showSettingsTab("properties");
        pushUndo();
        state.dragOp = {
          kind: "handle",
          shape: hitH.shape,
          handle: hitH.handle,
          origShape: deepClone(hitH.shape),
        };
        return;
      }
      // 2. Check probes
      const hitP = hitTestProbe(pos.x, pos.y);
      if (hitP) {
        state.selection = { kind: "probe", id: hitP.id };
        pushUndo();
        state.dragOp = {
          kind: "move_probe",
          probe: hitP,
          startW: w,
          origX: hitP.x,
          origY: hitP.y,
        };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
        return;
      }
      // 3. Check shapes
      const hitS = hitTestShape(w.x, w.y);
      if (hitS) {
        if (!regionSelected(hitS.id)) state.selection = { kind: "shape", id: hitS.id };
        const items = selectedRegions();
        state.dragOp = {
          kind: "move_shape",
          items,
          startW: w,
          originals: deepClone(items),
          moved: false,
        };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
        return;
      }
      state.box = { start: pos, end: pos, add: false };
    } else if (state.tool === "rectangle") {
      state.draft = { kind: "rectangle", x0: sw.x, y0: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    } else if (state.tool === "circle") {
      state.draft = { kind: "circle", cx: sw.x, cy: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    } else if (state.tool === "polygon" || state.tool === "polyline") {
      if (!state.draft) {
        state.draft = { kind: state.tool, points: [[sw.x, sw.y]] };
      } else {
        if (nearDraftStart(state.draft, pos)) {
          finalizeDraftPoly(state.tool === "polyline");
          return;
        }
        const last = state.draft.points[state.draft.points.length - 1];
        if (Math.hypot(sw.x - last[0], sw.y - last[1]) > 1e-7) {
          state.draft.points.push([sw.x, sw.y]);
        }
      }
      renderCanvas();
    } else if (state.tool === "probe") {
      pushUndo();
      const ptype = $("selProbeDefaultType").value || "pressure";
      const prefix = ptype === "pressure" ? "P" : ptype === "velocity" ? "V" : "H";
      const pr = {
        id: makeId("probe"),
        name: `${prefix}${state.spec.probes.length + 1}`,
        probeType: ptype,
        x: sw.x,
        y: sw.y,
        z: Number(state.spec.dimensions) === 3 ? (Number(state.defaultProbeZ) || 0.0) : 0.0,
        radius: null,
      };
      state.spec.probes.push(pr);
      state.selection = { kind: "probe", id: pr.id };
      renderProbeList();
      renderInspector();
      renderCanvas();
    } else if (state.tool === "regular_polygon") {
      state.draft = { kind: "regular_polygon", cx: sw.x, cy: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    } else if (state.tool === "arc") {
      state.draft = { kind: "arc", cx: sw.x, cy: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    } else if (state.tool === "fillet") {
      applyCornerOpAtPoint(pos.x, pos.y, w.x, w.y, "fillet");
    } else if (state.tool === "chamfer") {
      applyCornerOpAtPoint(pos.x, pos.y, w.x, w.y, "chamfer");
    } else if (state.tool === "cutout") {
      if (state.cutoutKind === "circle") {
        state.draft = { kind: "cutout", cutoutKind: "circle", cx: sw.x, cy: sw.y, x1: sw.x, y1: sw.y };
      } else {
        state.draft = { kind: "cutout", cutoutKind: "rect", x0: sw.x, y0: sw.y, x1: sw.x, y1: sw.y };
      }
      renderCanvas();
    } else if (state.tool === "measure" || state.tool === "guide") {
      state.cursorSnapped = sw;
      state.draft = { kind: state.tool, x0: sw.x, y0: sw.y, x1: sw.x, y1: sw.y };
      renderCanvas();
    }
  });

  canvas.addEventListener("dblclick", (ev) => {
    const pos = getCanvasPos(ev);
    const w = screenToWorld(pos.x, pos.y);
    const sw = snapWorld(w.x, w.y);

    if (state.draft && (state.draft.kind === "polygon" || state.draft.kind === "polyline")) {
      finalizeDraftPoly();
      return;
    }

    // In Select mode, double-clicking an edge of a selected polygon/polyline inserts a vertex!
    if (state.tool === "select" && state.selection && state.selection.kind === "shape") {
      const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
      if (s && (s.kind === "polygon" || s.kind === "polyline")) {
        const pts = s.kind === "polygon" ? s.vertices : s.points;
        const closed = s.kind === "polygon" || Boolean(s.closed);
        const segCount = closed ? pts.length : pts.length - 1;
        let bestIdx = -1, bestDistPx = 12;
        for (let i = 0; i < segCount; i++) {
          const a = worldToScreen(pts[i][0], pts[i][1]);
          const b = worldToScreen(pts[(i + 1) % pts.length][0], pts[(i + 1) % pts.length][1]);
          const res = distToSegment(pos.x, pos.y, a.x, a.y, b.x, b.y);
          if (res.dist < bestDistPx) {
            bestDistPx = res.dist;
            bestIdx = i + 1;
          }
        }
        if (bestIdx >= 0) {
          pushUndo();
          GeometryParameters.shiftVertices(s, bestIdx, 1);
          pts.splice(bestIdx, 0, [sw.x, sw.y]);
          refreshAfterGeometryEdit();
        }
      }
    }
  });

  window.addEventListener("mousemove", (ev) => {
    const pos = getCanvasPos(ev);
    if (jointPreview?.dragging) {
      jointPreview.end = screenToWorld(pos.x,pos.y);
      renderCanvas();
      return;
    }
    if (zoneTool?.start) {
      zoneTool.end = zonePoint(ev);
      renderCanvas();
      return;
    }
    if (gizmo?.active) {
      gizmo.move(pos, ev.shiftKey);
      return;
    }
    if (state.box) {
      state.box.end = pos;
      renderCanvas();
      return;
    }
    const inside = pos.x >= 0 && pos.x <= viewWidth && pos.y >= 0 && pos.y <= viewHeight;
    state.cursorInCanvas = inside;
    const w = screenToWorld(pos.x, pos.y);
    if (state.colorMode === "completeness") scheduleInspectSupport(pos, w);
    const sw = drawingPoint(w, ev.altKey);
    state.cursorWorld = w;
    state.cursorSnapped = sw;

    if (state.transformOp) {
      updateInteractiveTransform(w.x, w.y, ev.shiftKey, ev.altKey);
      return;
    }

    if (state.orbitDrag) {
      const od = state.orbitDrag;
      const dxPx = pos.x - od.sx;
      const dyPx = pos.y - od.sy;
      if (!od.moved && Math.hypot(dxPx, dyPx) < 3) return;
      od.moved = true;
      if (od.mode === "rotate") {
        state.orbit.yaw = od.yaw - dxPx * 0.008;
        state.orbit.pitch = Math.max(-1.48, Math.min(1.48, od.pitch + dyPx * 0.008));
      } else {
        const basis = makeOrbitBasis();
        const scale = state.orbit.dist / Math.max(120, od.pane.h);
        state.orbit.target = [
          od.target[0] - dxPx * scale * basis.R[0] + dyPx * scale * basis.U[0],
          od.target[1] - dxPx * scale * basis.R[1] + dyPx * scale * basis.U[1],
          od.target[2] - dxPx * scale * basis.R[2] + dyPx * scale * basis.U[2],
        ];
      }
      renderCanvas();
      return;
    }

    if (state.elevDrag) {
      const ed = state.elevDrag;
      const cam = elevCamFor(ed.axisH);
      if (ed.kind === "pan") {
        cam.cx = ed.cx - (pos.x - ed.sx) / cam.scale;
        cam.cy = ed.cy + (pos.y - ed.sy) / cam.scale;
        renderCanvas();
        return;
      }
      const ew = elevScreenToWorld(ed.pane, ed.axisH, pos.x, pos.y);
      const step = currentSnapStep();
      const snapVal = (v) => (step ? roundCoord(Math.round(v / step) * step) : roundCoord(v));
      const minThick = Math.max(step || 0.01, 0.01);
      if (ed.kind === "z_handle") {
        const nz = snapVal(ew.z);
        if (ed.handle === "zMax") {
          ed.shape.zMax = Math.max(roundCoord(ed.origZMin + minThick), nz);
          if (ed.shape.type === "Fluid" && ed.shape.hydrostatic && ed.shape.waterLevel != null) {
            ed.shape.waterLevel = ed.shape.zMax;
          }
        } else {
          ed.shape.zMin = Math.min(roundCoord(ed.origZMax - minThick), nz);
        }
        scheduleInspectorRender();
        renderCanvas();
        return;
      }
      if (ed.kind === "move_shape") {
        const dh = snapVal(ew.h - ed.startW.h);
        const dz = snapVal(ew.z - ed.startW.z);
        Object.assign(ed.shape, deepClone(ed.origShape));
        if (ed.axisH === "x") translateShape(ed.shape, dh, 0);
        else translateShape(ed.shape, 0, dh);
        if (ed.shape.kind === "stl") {
          ed.shape.tz = roundCoord((Number(ed.origShape.tz) || 0) + dz);
        } else {
          ed.shape.zMin = roundCoord((Number(ed.origShape.zMin) || 0) + dz);
          ed.shape.zMax = roundCoord((Number(ed.origShape.zMax) || 0.4) + dz);
        }
        if (ed.shape.type === "Fluid" && ed.shape.hydrostatic && ed.shape.waterLevel != null) {
          ed.shape.waterLevel = ed.shape.zMax;
        }
        ed.moved = Math.abs(dh) > 1e-9 || Math.abs(dz) > 1e-9;
        scheduleInspectorRender();
        renderCanvas();
        return;
      }
      if (ed.kind === "move_probe") {
        const dh = snapVal(ew.h - ed.startW.h);
        const dz = snapVal(ew.z - ed.startW.z);
        if (ed.axisH === "x") ed.probe.x = roundCoord(ed.origH + dh);
        else ed.probe.y = roundCoord(ed.origH + dh);
        ed.probe.z = roundCoord(ed.origZ + dz);
        ed.moved = Math.abs(dh) > 1e-9 || Math.abs(dz) > 1e-9;
        scheduleInspectorRender(true);
        renderCanvas();
        return;
      }
    }

    if (inside) {
      const hoverPane = paneAt(pos.x, pos.y);
      if (hoverPane.kind === "xz" || hoverPane.kind === "yz") {
        const axisH = hoverPane.kind === "xz" ? "x" : "y";
        const ew = elevScreenToWorld(hoverPane, axisH, pos.x, pos.y);
        const step = currentSnapStep();
        const sh = step ? Math.round(ew.h / step) * step : ew.h;
        const sz = step ? Math.round(ew.z / step) * step : ew.z;
        $("stCursor").textContent = `${axisH.toUpperCase()}: ${sh.toFixed(3)} m, Z: ${sz.toFixed(3)} m`;
      } else if (hoverPane.kind === "3d") {
        $("stCursor").textContent = `3D Orbit (yaw ${(state.orbit.yaw * 57.3).toFixed(0)}°, pitch ${(state.orbit.pitch * 57.3).toFixed(0)}°)`;
      } else {
        $("stCursor").textContent = `X: ${sw.x.toFixed(3)} m, Y: ${sw.y.toFixed(3)} m`;
      }
    }

    if (state.panning && state.panStart) {
      const dxPx = pos.x - state.panStart.sx;
      const dyPx = pos.y - state.panStart.sy;
      state.cam.cx = state.panStart.cx - dxPx / state.cam.scale;
      state.cam.cy = state.panStart.cy + dyPx / state.cam.scale;
      renderCanvas();
      return;
    }

    if (state.dragOp) {
      const op = state.dragOp;
      if (op.kind === "move_shape") {
        const dxRaw = w.x - op.startW.x;
        const dyRaw = w.y - op.startW.y;
        const step = currentSnapStep();
        const dx = step ? Math.round(dxRaw / step) * step : dxRaw;
        const dy = step ? Math.round(dyRaw / step) * step : dyRaw;
        if (!op.moved && !dx && !dy) return;
        if (!op.moved) pushUndo();
        op.moved = true;
        op.items.forEach((s, i) => {
          Object.assign(s, op.originals[i]);
          translateShape(s, dx, dy);
        });
        scheduleInspectorRender();
        renderCanvas();
      } else if (op.kind === "move_probe") {
        op.probe.x = sw.x;
        op.probe.y = sw.y;
        scheduleInspectorRender(true);
        renderCanvas();
      } else if (op.kind === "handle") {
        const s = op.shape;
        const key = op.handle.key;
        const minSize = Math.max(Number(state.spec.dx) || 0.02, 0.005);
        if (s.kind === "rectangle") {
          resizeRectangle(s, op.origShape, op.handle.idx, sw, minSize);
        } else if (s.kind === "circle" || s.kind === "regular_polygon") {
          if (key === "center") {
            s.cx = sw.x; s.cy = sw.y;
          } else if (key === "radius") {
            s.radius = roundCoord(Math.max(minSize, Math.hypot(sw.x - s.cx, sw.y - s.cy)));
          }
        } else if (s.kind === "polygon") {
          s.vertices[op.handle.idx] = [sw.x, sw.y];
        } else if (s.kind === "polyline") {
          s.points[op.handle.idx] = [sw.x, sw.y];
        }
        scheduleInspectorRender();
        renderCanvas();
      }
      return;
    }

    if (state.draft) {
      if (
        state.draft.kind === "rectangle" ||
        state.draft.kind === "circle" ||
        state.draft.kind === "regular_polygon" ||
        state.draft.kind === "arc" ||
        state.draft.kind === "cutout" ||
        state.draft.kind === "guide" || state.draft.kind === "measure"
      ) {
        state.draft.x1 = sw.x;
        state.draft.y1 = sw.y;
      }
      renderCanvas();
    } else if (inside && state.tool !== "select") {
      renderCanvas();
    }
  });

  window.addEventListener("blur", () => {
    state.box = null;
    gizmo?.finish(false);
    renderCanvas();
  });
  window.addEventListener("mouseup", (ev) => {
    if (jointPreview?.dragging && ev.button === 0) {
      jointPreview.dragging = false;
      return;
    }
    if (zoneTool?.start && ev.button === 0) return finishZone(ev);
    if (gizmo?.active) {
      if (ev.button === 0) gizmo.finish(true);
      return;
    }
    if (state.box && ev.button === 0) {
      const box = state.box;
      state.box = null;
      finishBox(box, getCanvasPos(ev));
      return;
    }
    if (state.orbitDrag) {
      const od = state.orbitDrag;
      state.orbitDrag = null;
      canvas.classList.remove("panning");
      if (!od.moved && od.mode === "rotate" && ev.button === 0 && state.tool === "select") {
        state.selection = pickOrbit(od.pane, od.sx, od.sy);
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
      }
      return;
    }

    if (state.elevDrag) {
      const ed = state.elevDrag;
      state.elevDrag = null;
      canvas.classList.remove("panning");
      if (ed.kind === "pan") return;
      if ((ed.kind === "move_shape" || ed.kind === "move_probe") && !ed.moved) {
        state.undoStack.pop();
        updateUndoButtons();
      } else {
        refreshAfterGeometryEdit();
      }
      return;
    }

    if (state.panning) {
      const ps = state.panStart;
      state.panning = false;
      state.panStart = null;
      canvas.classList.remove("panning");
      if (ps && ps.rightClick) {
        const pos = getCanvasPos(ev);
        if (Math.hypot(pos.x - ps.sx, pos.y - ps.sy) < 5) {
          const hitS = hitTestShape(ps.startW.x, ps.startW.y);
          if (hitS && (!state.selection || state.selection.id !== hitS.id)) {
            state.selection = { kind: "shape", id: hitS.id };
            renderRegionsList();
            renderProbeList();
            renderInspector();
            renderCanvas();
          }
          openPieMenu(pos.x, pos.y, ps.startW.x, ps.startW.y);
        }
      }
      return;
    }

    if (state.dragOp) {
      const op = state.dragOp;
      state.dragOp = null;
      if (op.kind !== "move_shape" || op.moved) refreshAfterGeometryEdit();
      else renderCanvas();
      return;
    }

    if (
      state.draft &&
      (state.draft.kind === "rectangle" ||
        state.draft.kind === "circle" ||
        state.draft.kind === "regular_polygon" ||
        state.draft.kind === "arc" ||
        state.draft.kind === "cutout" ||
        state.draft.kind === "guide" || state.draft.kind === "measure")
    ) {
      const d = state.draft;
      if (d.kind !== "measure") {
        const pos = getCanvasPos(ev);
        const pt = drawingPoint(screenToWorld(pos.x, pos.y), ev.altKey);
        d.x1 = pt.x;
        d.y1 = pt.y;
      }
      state.draft = null;
      const minSize = Math.max((Number(state.spec.dx) || 0.02) * 0.5, 0.005);
      if (d.kind === "rectangle") {
        const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
        if (w >= minSize && h >= minSize) {
          pushUndo();
          const s = makeNewShapeBase("rectangle");
          s.x = roundCoord(Math.min(d.x0, d.x1));
          s.y = roundCoord(Math.min(d.y0, d.y1));
          s.width = roundCoord(w);
          s.height = roundCoord(h);
          s.angle = rectangleAngle();
          s.centered = false;
          linkDrawInputs(s);
          state.spec.shapes.push(s);
          state.selection = { kind: "shape", id: s.id };
          refreshAfterGeometryEdit();
        } else {
          renderCanvas();
        }
      } else if (d.kind === "circle") {
        const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
        if (r >= minSize) {
          pushUndo();
          const s = makeNewShapeBase("circle");
          s.cx = roundCoord(d.cx);
          s.cy = roundCoord(d.cy);
          s.radius = roundCoord(r);
          s.n = 64;
          if (s.type === "Floating" && state.spec.dimensions === 2) s.sampling = "conforming";
          linkDrawInputs(s);
          state.spec.shapes.push(s);
          state.selection = { kind: "shape", id: s.id };
          refreshAfterGeometryEdit();
        } else {
          renderCanvas();
        }
      } else if (d.kind === "regular_polygon") {
        const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
        if (r >= minSize) {
          pushUndo();
          const s = makeNewShapeBase("regular_polygon");
          s.cx = roundCoord(d.cx);
          s.cy = roundCoord(d.cy);
          s.radius = roundCoord(r);
          s.sides = Math.max(3, Math.round(state.regPolySides) || 6);
          s.angle = roundCoord(Math.atan2(d.y1 - d.cy, d.x1 - d.cx));
          linkDrawInputs(s);
          state.spec.shapes.push(s);
          state.selection = { kind: "shape", id: s.id };
          refreshAfterGeometryEdit();
        } else {
          renderCanvas();
        }
      } else if (d.kind === "arc") {
        const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
        if (r >= minSize) {
          pushUndo();
          const ang0 = Math.atan2(d.y1 - d.cy, d.x1 - d.cx);
          const sweep = ((Number(state.arcSweepDeg) || 90) * Math.PI) / 180;
          const segs = Math.max(4, Math.round(state.arcSegments) || 24);
          const pts = [];
          for (let i = 0; i <= segs; i++) {
            const a = ang0 + (sweep * i) / segs;
            pts.push([roundCoord(d.cx + r * Math.cos(a)), roundCoord(d.cy + r * Math.sin(a))]);
          }
          const s = makeNewShapeBase("polyline", "Fixed");
          s.name = `ArcWall_${state.spec.shapes.length + 1}`;
          s.points = pts;
          s.thickness = roundCoord(3 * (Number(state.spec.dx) || 0.02));
          s.side = $("selDrawWallSide").value || "right";
          s.closed = false;
          state.spec.shapes.push(s);
          state.selection = { kind: "shape", id: s.id };
          refreshAfterGeometryEdit();
        } else {
          renderCanvas();
        }
      } else if (d.kind === "cutout") {
        let holeRing = null;
        let centerX = 0, centerY = 0;
        if (d.cutoutKind === "circle") {
          const r = Math.hypot(d.x1 - d.cx, d.y1 - d.cy);
          if (r >= minSize) {
            const segs = 32;
            holeRing = [];
            for (let i = 0; i < segs; i++) {
              const a = (2 * Math.PI * i) / segs;
              holeRing.push([roundCoord(d.cx + r * Math.cos(a)), roundCoord(d.cy + r * Math.sin(a))]);
            }
            centerX = d.cx; centerY = d.cy;
          }
        } else {
          const x0 = Math.min(d.x0, d.x1), y0 = Math.min(d.y0, d.y1);
          const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
          if (w >= minSize && h >= minSize) {
            holeRing = [
              [roundCoord(x0), roundCoord(y0)],
              [roundCoord(x0 + w), roundCoord(y0)],
              [roundCoord(x0 + w), roundCoord(y0 + h)],
              [roundCoord(x0), roundCoord(y0 + h)],
            ];
            centerX = x0 + 0.5 * w; centerY = y0 + 0.5 * h;
          }
        }
        if (holeRing) {
          const target = hitTestShape(centerX, centerY);
          if (target) {
            addHoleToShape(target, holeRing);
          } else {
            showToast("Draw the cut-out inside an existing Rectangle, Circle, or Polygon.", "warn", 3000);
            renderCanvas();
          }
        } else {
          renderCanvas();
        }
      } else if (d.kind === "guide") {
        if (Math.hypot(d.x1-d.x0, d.y1-d.y0) > 1e-10) {
          pushUndo();
          if (!Array.isArray(state.spec.constructionLines)) state.spec.constructionLines = [];
          state.spec.constructionLines.push({ x0:d.x0, y0:d.y0, x1:d.x1, y1:d.y1 });
          $("showGuides").checked = true;
          refreshGuideList();
          renderGuideTransform();
        }
        renderCanvas();
      } else if (d.kind === "measure") {
        const pos = getCanvasPos(ev);
        const w = screenToWorld(pos.x, pos.y);
        const end = measurePoint(w.x, w.y, ev.altKey);
        state.cursorSnapped = end;
        d.x1 = end.x;
        d.y1 = end.y;
        const dist = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
        state.measureLine = dist > 1e-6 ? { x0: d.x0, y0: d.y0, x1: d.x1, y1: d.y1 } : null;
        renderCanvas();
      }
    }
  });

  canvas.addEventListener("wheel", (ev) => {
    if (gizmo.active) { ev.preventDefault(); return; }
    ev.preventDefault();
    const pos = getCanvasPos(ev);
    const pane = paneAt(pos.x, pos.y);
    const factor = Math.exp(-ev.deltaY * 0.0014);

    if (pane.kind === "3d") {
      state.orbit.dist = Math.max(0.15, Math.min(200, state.orbit.dist / factor));
      renderCanvas();
      return;
    }

    if (pane.kind === "xz" || pane.kind === "yz") {
      const axisH = pane.kind === "xz" ? "x" : "y";
      const cam = elevCamFor(axisH);
      const before = elevScreenToWorld(pane, axisH, pos.x, pos.y);
      cam.scale = Math.max(8, Math.min(8000, cam.scale * factor));
      const after = elevScreenToWorld(pane, axisH, pos.x, pos.y);
      cam.cx += before.h - after.h;
      cam.cy += before.z - after.z;
      renderCanvas();
      return;
    }

    const before = screenToWorld(pos.x, pos.y);
    state.cam.scale = Math.max(8, Math.min(8000, state.cam.scale * factor));
    const after = screenToWorld(pos.x, pos.y);
    state.cam.cx += before.x - after.x;
    state.cam.cy += before.y - after.y;
    renderCanvas();
  }, { passive: false });

  function isTypingInInput(target) {
    if (!target) return false;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
  }

  window.addEventListener("keydown", (ev) => {
    if (jointPreview && ev.key === "Escape") {
      jointPreview = null;
      $("jointPreviewStatus").textContent = "";
      renderCanvas();
      return;
    }
    if (zoneTool && ev.key === "Escape") { renderZones(); renderCanvas(); return; }
    if (portAction && ev.key === "Escape") {
      setPortAction(null);
      return;
    }
    if (gizmo?.active) {
      if (ev.key === "Escape") gizmo.finish(false);
      ev.preventDefault();
      return;
    }
    if (ev.key === "Escape") {
      if (state.box) {
        state.box = null;
        renderCanvas();
        return;
      }
      if (state.pieMenu.open) {
        closePieMenu();
        return;
      }
      if (state.transformOp) {
        cancelInteractiveTransform();
        return;
      }
      if (!$("tank3dModal").classList.contains("hidden")) {
        $("tank3dModal").classList.add("hidden");
        return;
      }
      if (!$("scriptModal").classList.contains("hidden")) {
        $("scriptModal").classList.add("hidden");
        return;
      }
      if (state.draft) {
        state.draft = null;
        renderCanvas();
        return;
      }
      setTool("select");
      return;
    }

    if (isTypingInInput(ev.target)) return;
    if (state.transformOp) {
      if (ev.key === "Enter" && state.transformOp.kind !== "pick_pivot") {
        ev.preventDefault();
        commitInteractiveTransform();
      }
      return;
    }

    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      if (ev.shiftKey) performRedo();
      else performUndo();
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
      ev.preventDefault();
      performRedo();
      return;
    }
    if ((ev.shiftKey || ev.ctrlKey || ev.metaKey) && !ev.altKey && ev.key.toLowerCase() === "d") {
      if (state.selection && state.selection.kind === "shape") {
        const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
        if (s && editable(s)) {
          ev.preventDefault();
          if (!ev.repeat) duplicateShape(s);
        }
      }
      return;
    }

    if (ev.code === "Space") {
      state.spaceDown = true;
      canvas.classList.add("panning");
      ev.preventDefault();
      return;
    }

    if (ev.key === "Enter" && state.draft && (state.draft.kind === "polygon" || state.draft.kind === "polyline")) {
      ev.preventDefault();
      finalizeDraftPoly();
      return;
    }

    if (ev.key === "Backspace" && state.draft && (state.draft.kind === "polygon" || state.draft.kind === "polyline")) {
      ev.preventDefault();
      state.draft.points.pop();
      if (state.draft.points.length === 0) state.draft = null;
      renderCanvas();
      return;
    }

    if (ev.key === "Delete" || ev.key === "Backspace") {
      if (state.selection) {
        ev.preventDefault();
        deleteSelected();
      }
      return;
    }

    const k = ev.key.toLowerCase();
    if (k === "q") {
      ev.preventDefault();
      if (state.pieMenu.open) {
        closePieMenu();
      } else {
        const sel = getSelectedShape();
        const wx = state.cursorInCanvas ? state.cursorWorld.x : (sel ? shapeBBoxCenter(sel)[0] : state.cam.cx);
        const wy = state.cursorInCanvas ? state.cursorWorld.y : (sel ? shapeBBoxCenter(sel)[1] : state.cam.cy);
        const sc = worldToScreen(wx, wy);
        openPieMenu(sc.x, sc.y, wx, wy);
      }
      return;
    }
    if (["r", "g", "s"].includes(k)) {
      if (ev.repeat || ev.ctrlKey || ev.metaKey || ev.altKey || state.draft) return;
      const shape = getSelectedShape();
      if (!shape || !editable(shape) || (shape.kind === "stl" && k !== "g") || !state.cursorInCanvas) return;
      const cursor = worldToScreen(state.cursorWorld.x, state.cursorWorld.y);
      if (paneAt(cursor.x, cursor.y).kind !== "xy") return;
      ev.preventDefault();
      setTool("select");
      startInteractiveTransform({ r:"rotate", g:"grab", s:"scale" }[k], shape);
      return;
    }
    if (k === "v") setTool("select");
    else if (k === "e") setTool("rectangle");
    else if (k === "p") setTool("polygon");
    else if (k === "w") setTool("polyline");
    else if (k === "c") setTool("circle");
    else if (k === "m") setTool("probe");
    else if (k === "n") setTool("regular_polygon");
    else if (k === "a") setTool("arc");
    else if (k === "l") setTool("fillet");
    else if (k === "k") setTool("chamfer");
    else if (k === "x") setTool("cutout");
    else if (k === "b") setTool("box_select");
    else if (k === "j") setTool("guide");
    else if (k === "d") setTool("measure");
    else if (k === "f") fitToGeometry();
    else if (Number(state.spec.dimensions) === 3) {
      if (k === "1") setViewMode("xy");
      else if (k === "2") setViewMode("xz");
      else if (k === "3") setViewMode("yz");
      else if (k === "4") setViewMode("3d");
      else if (k === "5") setViewMode("split");
    }
  });

  window.addEventListener("keyup", (ev) => {
    if (ev.code === "Space") {
      state.spaceDown = false;
      if (!state.panning) canvas.classList.remove("panning");
    }
  });

  // ---------------------------------------------------------------------------
  // Tool Management
  // ---------------------------------------------------------------------------
  const TOOL_META = {
    select:          { label: "Select (V)",  hint: "Drag empty space to box-select regions. Shift-click to toggle, Shift-drag to add. Drag handles to resize. Double-click an edge to add a vertex. Q opens operators." },
    box_select:      { label: "Box Select (B)", hint: "Drag in X-Y to select enclosed regions. Hold Shift to add to the selection." },
    rectangle:       { label: "Rect (E)",    hint: "Click and drag on the grid to draw a filled rectangle. Snap step applies to corners." },
    polygon:         { label: "Polygon (P)", hint: "Click vertices on the grid. Click first green vertex, double-click, or press Enter to close. Backspace removes last vertex, Esc cancels." },
    polyline:        { label: "Wall (W)",    hint: "Click at least three wall corners, then click the first corner to close the loop. Press Enter or double-click to finish an open wall." },
    circle:          { label: "Circle (C)",  hint: "Click center point on the grid and drag outward to set radius." },
    probe:           { label: "Probe (M)",   hint: "Click anywhere on the grid to place a Pressure, Velocity, or Water Column measurement probe." },
    regular_polygon: { label: "RegPoly (N)", hint: "Click center and drag outward to draw a regular N-sided polygon (adjust Sides above)." },
    arc:             { label: "Arc Wall (A)",hint: "Click center and drag to set radius & start angle for a curved polyline wall (adjust Sweep° & Segments above)." },
    fillet:          { label: "Fillet (L)",  hint: "Click any highlighted corner vertex to round it with Fillet Radius, or click inside a rectangle/polygon to fillet all corners." },
    chamfer:         { label: "Chamfer (K)", hint: "Click any highlighted corner vertex to bevel it by Chamfer Distance, or click inside a rectangle/polygon to chamfer all corners." },
    cutout:          { label: "Cut-Out (X)", hint: "Click and drag inside an existing Rectangle, Circle, or Polygon to punch a hole/cut-out." },
    guide:           { label: "Construction Line (J)", hint: "Drag in X-Y to add a guide. Set θ for an exact direction. Hold Alt to bypass snapping." },
    measure:         { label: "Measure (D)", hint: "Drag in the plan view to measure. Choose Grid or Geometry snapping above. Hold Alt for a free endpoint." },
  };

  function refreshGuideList() {
    const list = $("guideList");
    if (!list) return;
    list.replaceChildren();
    const lines = state.spec.constructionLines;
    if (Array.isArray(lines)) lines.forEach((g, i) => {
      const angle = Math.atan2(g?.y1-g?.y0, g?.x1-g?.x0)*180/Math.PI;
      list.add(new Option("Line " + (i+1) + " · " + angle.toFixed(1) + "°", i));
    });
    list.selectedIndex = list.length - 1;
    $("deleteGuide").disabled = !list.length;
  }

  function renderToolOptions() {
    const bar = $("toolOptionsBar");
    if (!bar) return;
    if (state.tool === "guide") {
      bar.classList.remove("hidden");
      bar.innerHTML = '<select id="guideList" aria-label="Construction Line"></select><button class="btn" id="deleteGuide">Delete Line</button>';
      refreshGuideList();
      $("deleteGuide").onclick = () => {
        const i = $("guideList").selectedIndex;
        if (i < 0) return;
        pushUndo();
        state.spec.constructionLines.splice(i, 1);
        refreshGuideList();
        renderGuideTransform();
        renderCanvas();
      };
      return;
    }
    if (state.tool === "measure") {
      bar.classList.remove("hidden");
      bar.innerHTML = `
        <label class="mini-field" style="grid-column: 1 / -1"><span>Measure Snap</span>
          <select id="measureSnap">
            <option value="grid">Grid</option>
            <option value="both">Geometry + Grid</option>
            <option value="geometry">Geometry Only</option>
            <option value="free">Free</option>
          </select>
        </label>`;
      $("measureSnap").value = state.measureSnap;
      $("measureSnap").addEventListener("change", e => {
        state.measureSnap = e.target.value;
        state.cursorSnapped = measurePoint(state.cursorWorld.x, state.cursorWorld.y);
        renderCanvas();
      });
    } else if (state.tool === "fillet") {
      bar.classList.remove("hidden");
      bar.innerHTML = `
        <label class="mini-field"><span>Fillet R (m)</span><input id="optFilletR" type="number" step="0.01" min="0.002" value="${state.filletRadius}" /></label>
        <label class="mini-field"><span>Arc Segs</span><input id="optFilletSegs" type="number" step="1" min="2" max="32" value="${state.filletSegments}" /></label>
      `;
      $("optFilletR").addEventListener("change", () => { state.filletRadius = Math.max(0.001, Number($("optFilletR").value) || 0.08); });
      $("optFilletSegs").addEventListener("change", () => { state.filletSegments = Math.max(2, Math.min(32, Math.round(Number($("optFilletSegs").value) || 8))); });
    } else if (state.tool === "chamfer") {
      bar.classList.remove("hidden");
      bar.innerHTML = `
        <label class="mini-field" style="grid-column: span 2;"><span>Chamfer Distance (m)</span><input id="optChamferD" type="number" step="0.01" min="0.002" value="${state.chamferDist}" /></label>
      `;
      $("optChamferD").addEventListener("change", () => { state.chamferDist = Math.max(0.001, Number($("optChamferD").value) || 0.08); });
    } else if (state.tool === "cutout") {
      bar.classList.remove("hidden");
      bar.innerHTML = `
        <label class="mini-field" style="grid-column: span 2;"><span>Cut-Out Shape</span>
          <select id="optCutoutKind">
            <option value="rect" ${state.cutoutKind === "rect" ? "selected" : ""}>Rectangle Hole</option>
            <option value="circle" ${state.cutoutKind === "circle" ? "selected" : ""}>Circle Hole</option>
          </select>
        </label>
      `;
      $("optCutoutKind").addEventListener("change", () => { state.cutoutKind = $("optCutoutKind").value; renderDimensions(); });
    } else if (state.tool === "regular_polygon") {
      bar.classList.remove("hidden");
      bar.innerHTML = `
        <label class="mini-field" style="grid-column: span 2;"><span>Polygon Sides</span><input id="optRegSides" type="number" step="1" min="3" max="32" value="${state.regPolySides}" /></label>
      `;
      $("optRegSides").addEventListener("change", () => { state.regPolySides = Math.max(3, Math.min(32, Math.round(Number($("optRegSides").value) || 6))); });
    } else if (state.tool === "arc") {
      bar.classList.remove("hidden");
      bar.innerHTML = `
        <label class="mini-field"><span>Sweep (°)</span><input id="optArcSweep" type="number" step="15" min="-360" max="360" value="${state.arcSweepDeg}" /></label>
        <label class="mini-field"><span>Segments</span><input id="optArcSegs" type="number" step="2" min="4" max="96" value="${state.arcSegments}" /></label>
      `;
      $("optArcSweep").addEventListener("change", () => { state.arcSweepDeg = Number($("optArcSweep").value) || 90; });
      $("optArcSegs").addEventListener("change", () => { state.arcSegments = Math.max(4, Math.min(96, Math.round(Number($("optArcSegs").value) || 24))); });
    } else {
      bar.classList.add("hidden");
      bar.innerHTML = "";
    }
  }

  function drawValue(id) {
    const input = $(id);
    return input?.type === "text" ? input.resolved : input?.valueAsNumber;
  }

  function rectangleAngle() {
    return state.tool === "rectangle" ? (drawValue("drawAngle") || 0) * Math.PI / 180 : 0;
  }

  function drawingPoint(w, alt) {
    if (state.tool === "measure") return measurePoint(w.x, w.y, alt);
    if (state.tool === "select") return snapWorld(w.x, w.y);
    const pt = measurePoint(w.x, w.y, alt, $("geometrySnap").checked ? "both" : "grid");
    const d = state.draft;
    if (!d) return pt;
    const length = drawValue("drawLength"), degrees = drawValue("drawAngle");
    const [x, y] = d.points?.at(-1) ?? [d.x0 ?? d.cx, d.y0 ?? d.cy];
    if (d.kind === "rectangle" || d.cutoutKind === "rect") {
      const height = drawValue("drawHeight");
      if (!(length > 0 || height > 0)) return pt;
      return { x: length > 0 ? x + (pt.x < x ? -length : length) : pt.x,
               y: height > 0 ? y + (pt.y < y ? -height : height) : pt.y };
    }
    if (!(length > 0) && !Number.isFinite(degrees)) return pt;
    const angle = Number.isFinite(degrees) ? degrees * Math.PI / 180 : Math.atan2(pt.y - y, pt.x - x);
    const r = length > 0 ? length : Math.hypot(pt.x - x, pt.y - y);
    return { x: x + r * Math.cos(angle), y: y + r * Math.sin(angle) };
  }

  function updateDrawInputs() {
    const panel = $("drawDimensions");
    let valid = true;
    for (const input of panel.querySelectorAll("[data-dimension]")) {
      const text = input.value.trim();
      input.resolved = undefined;
      const hint = input.nextElementSibling;
      hint.textContent = "";
      input.classList.toggle("linked-field", !!text && !GeometryParameters.literal(text));
      try {
        if (text) {
          const env = GeometryParameters.parameters(state.spec.geometryParameters ?? "", state.spec.dx);
          const n = env.calculate(text);
          if (input.dataset.dimension !== "angle" && n <= 0) throw Error("Must be positive");
          input.resolved = n;
          if (!GeometryParameters.literal(text)) hint.textContent = "= " + formatParameter(n);
        }
        input.setCustomValidity("");
      } catch (error) {
        valid = false;
        input.setCustomValidity(error.message);
        hint.textContent = error.message;
      }
    }
    return valid;
  }

  function linkDrawInputs(shape) {
    for (const input of $("drawDimensions").querySelectorAll("[data-dimension]")) {
      const expression = input.value.trim();
      if (!expression || GeometryParameters.literal(expression)) continue;
      shape.formulas ??= {};
      shape.formulas[input.dataset.dimension] = expression;
    }
    if (shape.formulas) GeometryParameters.resolve({ shapes: [shape] }, state.spec.geometryParameters, state.spec.dx);
  }

  function renderDimensions() {
    const panel = $("drawDimensions");
    if (!panel) return;
    const rect = state.tool === "rectangle" || (state.tool === "cutout" && state.cutoutKind === "rect");
    const segment = ["polygon", "polyline"].includes(state.tool);
    const radial = ["arc", "regular_polygon", "circle", "cutout"].includes(state.tool);
    panel.classList.toggle("hidden", !(rect || segment || radial));
    const input = (id, label, min = "") => `<label class="mini-field"><span>${label}</span>
      <input id="${id}" type="number" step="any" ${min} placeholder="Auto"></label>`;
    panel.innerHTML = rect || segment || radial
      ? input("drawLength", rect ? "Width (m)" : segment ? "Length (m)" : "Radius (m)", 'min="0"') +
        (rect ? input("drawHeight", "Height (m)", 'min="0"') : "") +
        (segment || ["rectangle", "arc", "regular_polygon"].includes(state.tool) ? input("drawAngle", "Angle θ (°)") : "")
      : "";
    if (state.tool === "guide") {
      panel.classList.remove("hidden");
      panel.innerHTML = input("drawAngle", "Angle θ (°)");
    }
    if (["rectangle", "regular_polygon", "circle"].includes(state.tool)) {
      for (const el of panel.querySelectorAll("input")) {
        el.type = "text";
        el.spellcheck = false;
        el.maxLength = 256;
        el.dataset.dimension = el.id === "drawAngle" ? "angle" : el.id === "drawHeight" ? "height" : rect ? "width" : "radius";
        el.placeholder = "Auto or Formula";
        const hint = document.createElement("small");
        hint.className = "formula-result";
        el.after(hint);
        el.addEventListener("change", updateDrawInputs);
      }
    }
  }

  function setTool(tool) {
    zoneTool = null;
    state.box = null;
    state.tool = tool;
    state.draft = null;
    if (tool !== "measure") state.measureLine = null;
    document.querySelectorAll(".tool-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tool === tool);
    });
    canvas.classList.toggle("tool-select", tool === "select");
    const meta = TOOL_META[tool] || TOOL_META.select;
    $("activeToolBadge").textContent = meta.label;
    $("toolHint").textContent = meta.hint;
    renderToolOptions();
    renderDimensions();
    renderCanvas();
  }

  function selectedRegions() {
    const sel = state.selection;
    const ids = sel?.kind === "group" ? sel.ids : sel?.kind === "shape" ? [sel.id] : [];
    const byId = new Map(state.spec.shapes.map(s => [s.id, s]));
    return ids.map(id => byId.get(id)).filter(Boolean);
  }

  function regionSelected(id) {
    const sel = state.selection;
    return sel?.kind === "group" ? sel.ids.includes(id) : sel?.kind === "shape" && sel.id === id;
  }

  function selectRegions(ids) {
    state.selection = ids.length > 1 ? { kind: "group", ids } : ids.length ? { kind: "shape", id: ids[0] } : null;
  }

  function toggleRegion(id) {
    const ids = selectedRegions().map(s => s.id);
    selectRegions(ids.includes(id) ? ids.filter(other => other !== id) : [...ids, id]);
  }

  function finishBox(box, pos) {
    const { start } = box;
    if (Math.hypot(pos.x - start.x, pos.y - start.y) < 4) {
      const w = screenToWorld(start.x, start.y);
      const hit = hitTestShape(w.x, w.y);
      if (hit && box.add) toggleRegion(hit.id);
      else if (!box.add) state.selection = null;
    } else {
      const a = screenToWorld(start.x, start.y), b = screenToWorld(pos.x, pos.y);
      const ids = new Set(box.add ? selectedRegions().map(s => s.id) : []);
      for (const shape of state.spec.shapes) {
        if (!editable(shape)) continue;
        const bounds = shapeAxisBounds(shape);
        if (bounds.minX >= Math.min(a.x, b.x) && bounds.maxX <= Math.max(a.x, b.x) &&
            bounds.minY >= Math.min(a.y, b.y) && bounds.maxY <= Math.max(a.y, b.y)) ids.add(shape.id);
      }
      selectRegions([...ids]);
    }
    renderRegionsList();
    renderProbeList();
    renderInspector();
    renderCanvas();
  }

  function combineRegions(operation) {
    const shapes = selectedRegions();
    const first = shapes[0];
    if (shapes.length < 2) return;
    if (shapes.some(s => !["rectangle", "circle", "regular_polygon", "polygon"].includes(s.kind))) {
      showToast("Choose closed regions. Wall paths and STL meshes cannot be combined.", "warn", 3500);
      return;
    }
    if (state.spec.dimensions === 3 && shapes.some(s => s.zMin !== first.zMin || s.zMax !== first.zMax)) {
      showToast("Match the Z ranges before combining regions.", "warn", 3500);
      return;
    }
    try {
      const result = polygonClipping[operation](...shapes.map(shapePreviewRings));
      if (!result.length) {
        showToast("The result is empty. The selected regions are unchanged.", "warn", 3500);
        return;
      }
      const parts = result.map((rings, i) => {
        const part = convertShapeToPolygon(deepClone(first));
        // The clipping library repeats the starting point. The builder closes rings itself.
        const [vertices, ...holes] = rings.map(ring => ring.slice(0, -1));
        Object.assign(part, { vertices, holes });
        if (i) {
          part.id = makeId("polygon");
          part.name = `${first.name}_${i + 1}`;
        }
        return part;
      });
      const selected = new Set(shapes);
      pushUndo();
      state.spec.shapes = state.spec.shapes.flatMap(s => s === first ? parts : selected.has(s) ? [] : [s]);
      selectRegions(parts.map(s => s.id));
      refreshAfterGeometryEdit();
    } catch (error) {
      showToast("Cannot combine these regions: " + escapeHtml(error.message), "warn", 4000);
    }
  }

  function deleteSelected() {
    if (!state.selection) return;
    if (selectedRegions().some(s => !editable(s))) return;
    pushUndo();
    if (state.selection.kind === "shape" || state.selection.kind === "group") {
      state.spec.shapes = state.spec.shapes.filter(s => !regionSelected(s.id));
    } else if (state.selection.kind === "probe") {
      state.spec.probes = state.spec.probes.filter((p) => p.id !== state.selection.id);
    }
    state.selection = null;
    refreshAfterGeometryEdit();
  }

  function reconcileFormulas() {
    const count = GeometryParameters.detachChanged(state.spec);
    showFormulaCount();
    if (count) showToast(`Manual edit unlinked ${count} formula(s). Undo to restore.`, "info", 3000);
    return count;
  }

  function refreshAfterGeometryEdit() {
    reconcileFormulas();
    renderRegionsList();
    renderProbeList();
    renderInspector();
    renderCanvas();
    scheduleDiscretize();
  }

  // ---------------------------------------------------------------------------
  // Regions List & Inspector Rendering
  // ---------------------------------------------------------------------------
  function getRegionCount(id) {
    if (!state.discretization || !Array.isArray(state.discretization.regionSummaries)) return null;
    const hit = state.discretization.regionSummaries.find((r) => r.id === id);
    return hit ? hit.count : null;
  }

  function renderRegionsList() {
    if (settingsTab === "scene") renderLayers();
    const list = $("regionList");
    list.innerHTML = "";
    if (!state.spec.shapes.length) {
      list.innerHTML = `<div class="inspector-empty">No regions yet. Draw with Rect (E), Polygon (P), Wall (W), or Circle (C).</div>`;
      return;
    }

    state.spec.shapes.forEach((s, idx) => {
      const isSel = regionSelected(s.id);
      const cnt = getRegionCount(s.id);
      const item = document.createElement("div");
      item.className = `region-item${isSel ? " selected" : ""}`;
      item.innerHTML = `
        <span class="swatch sw-${s.type}"></span>
        <div class="region-info">
          <div class="region-title">${escapeHtml(s.name)}</div>
          <div class="region-sub">
            <span>${s.type} · ${s.kind}</span>
            <span class="count-badge">${cnt === null ? "--" : formatNumber(cnt)}</span>
          </div>
        </div>
        <div class="region-actions">
          <button class="act-btn" data-act="up" title="Move higher priority" ${idx === 0 ? "disabled" : ""}>▲</button>
          <button class="act-btn" data-act="down" title="Move lower priority" ${idx === state.spec.shapes.length - 1 ? "disabled" : ""}>▼</button>
          <button class="act-btn" data-act="dup" title="Duplicate region (Shift+D)">⧉</button>
          <button class="act-btn del" data-act="del" title="Delete region">✕</button>
        </div>
      `;
      if (!editable(s)) {
        item.style.opacity = "0.55";
        item.title = "Manage visibility and locks in Scene";
        item.querySelector(".region-title").prepend(visibleRegion(s) ? "Locked · " : "Hidden · ");
        item.querySelectorAll("button").forEach(btn => btn.disabled = true);
      }
      item.addEventListener("click", (ev) => {
        if (!editable(s)) { showSettingsTab("scene"); return; }
        const btn = ev.target.closest("button");
        if (btn) {
          ev.stopPropagation();
          const act = btn.dataset.act;
          const neighbour = state.spec.shapes[idx + (act === "up" ? -1 : 1)];
          if (["up","down"].includes(act) && neighbour && !editable(neighbour)) return;
          if (act === "up" && idx > 0) {
            pushUndo();
            [state.spec.shapes[idx - 1], state.spec.shapes[idx]] = [state.spec.shapes[idx], state.spec.shapes[idx - 1]];
            refreshAfterGeometryEdit();
          } else if (act === "down" && idx < state.spec.shapes.length - 1) {
            pushUndo();
            [state.spec.shapes[idx + 1], state.spec.shapes[idx]] = [state.spec.shapes[idx], state.spec.shapes[idx + 1]];
            refreshAfterGeometryEdit();
          } else if (act === "dup") {
            pushUndo();
            const copy = deepClone(s);
            copy.id = makeId(copy.kind);
            copy.name = `${copy.name}_copy`;
            translateShape(copy, 4 * (Number(state.spec.dx) || 0.02), 4 * (Number(state.spec.dx) || 0.02));
            state.spec.shapes.splice(idx + 1, 0, copy);
            state.selection = { kind: "shape", id: copy.id };
            refreshAfterGeometryEdit();
          } else if (act === "del") {
            pushUndo();
            state.spec.shapes.splice(idx, 1);
            if (state.selection && state.selection.id === s.id) state.selection = null;
            refreshAfterGeometryEdit();
          }
          return;
        }
        if (ev.shiftKey) toggleRegion(s.id);
        else state.selection = { kind: "shape", id: s.id };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
      });
      list.appendChild(item);
    });
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  let inspectedSelection = null;
  let settingsTab = "general";
  let previousSettingsTab = "general";

  function sceneButton(row, label, action) {
    const button = document.createElement("button");
    button.className = "btn-mini";
    button.textContent = label;
    button.onclick = action;
    row.append(button);
    return button;
  }

  function sceneRow(parent, name) {
    const row = document.createElement("div");
    row.className = "scene-row";
    const title = document.createElement("span");
    title.textContent = title.title = name;
    row.append(title);
    parent.append(row);
    return row;
  }

  function sceneChange(change) {
    pushUndo();
    change();
    state.selection = null;
    renderInspector();
    renderRegionsList();
    renderWorkspace();
    renderCanvas();
  }

  function renderLayers() {
    const sp = state.spec, layers = sp.layers || [];
    const panel = $("layerRows"), regions = $("regionLayers");
    panel.replaceChildren();
    regions.replaceChildren();
    $("layerForm").onsubmit = ev => {
      ev.preventDefault();
      const name = $("layerName").value.trim();
      if (!name || layers.some(l => l.name === name)) return showToast("Choose a unique layer name.", "info");
      sceneChange(() => (sp.layers ??= []).push({id:makeId("layer"), name}));
      $("layerName").value = "";
    };
    function switches(row, obj) {
      sceneButton(row, obj.hidden ? "Show" : "Hide", () => sceneChange(() => obj.hidden = !obj.hidden));
      sceneButton(row, obj.locked ? "Unlock" : "Lock", () => sceneChange(() => obj.locked = !obj.locked));
    }
    for (const layer of layers) {
      const row = sceneRow(panel, layer.name);
      const name = document.createElement("input");
      name.value = layer.name;
      name.maxLength = 48;
      name.title = "Rename Layer";
      name.disabled = !!layer.locked;
      name.onchange = () => {
        const next = name.value.trim();
        if (!next || layers.some(l => l.name === next)) { name.value = layer.name; return; }
        sceneChange(() => layer.name = next);
      };
      row.firstChild.replaceWith(name);
      switches(row, layer);
      sceneButton(row, "Remove", () => sceneChange(() => {
        for (const s of sp.shapes) if (s.layer === layer.id) delete s.layer;
        sp.layers = layers.filter(l => l !== layer);
      })).disabled = !!layer.locked;
    }
    for (const s of sp.shapes) {
      const row = sceneRow(regions, s.name);
      const select = document.createElement("select");
      select.add(new Option("Default", ""));
      for (const l of layers) select.add(new Option(l.name, l.id));
      select.value = s.layer || "";
      select.disabled = !!(s.locked || layerOf(s)?.locked);
      select.onchange = () => sceneChange(() => s.layer = select.value);
      row.append(select);
      switches(row, s);
    }
  }

  const timeline = { time:0, playing:false, active:false, request:0 };
  function stopTimeline() {
    cancelAnimationFrame(timeline.frame);
    timeline.controller?.abort();
    timeline.pending = null;
    timeline.request++;
    timeline.playing = timeline.active = false;
    timeline.time = 0;
    timeline.tracks = null;
    $("motionTime").value = 0;
    $("motionPlay").textContent = "Play";
    $("motionClock").textContent = "0.00 s";
    renderCanvas();
  }

  function showFrame(t) {
    const simT = Number(state.spec.simulationTime);
    const maxT = Number.isFinite(simT) && simT > 0 ? simT : 0;
    timeline.time = Math.max(0, Math.min(Number.isFinite(t) ? t : 0, maxT));
    timeline.active = true;
    $("motionTime").value = timeline.time;
    $("motionClock").textContent = timeline.time.toFixed(2)+" s";
    renderCanvas();
  }

  function playFrame(now) {
    if (!timeline.playing) return;
    const simT = Number(state.spec.simulationTime);
    if (!(simT > 0)) {
      stopTimeline();
      return;
    }
    const speed = Number($("motionSpeed").value) || 1;
    const dtSec = timeline.last ? Math.max(0, Math.min((now - timeline.last) / 1000, 0.25)) : 0;
    showFrame(timeline.time + dtSec * speed);
    timeline.last = now;
    if (timeline.time >= simT) {
      timeline.playing = false;
      $("motionPlay").textContent = "Replay";
    } else timeline.frame = requestAnimationFrame(playFrame);
  }

  function loadTimeline() {
    if (timeline.tracks) return true;
    if (!state.showParticles || !state.discretization?.particles?.owner?.length) {
      $("motionStatus").textContent = "Enable Particles and discretize the case first.";
      return false;
    }
    if (!timeline.pending) timeline.pending = fetchTimeline();
    return timeline.pending;
  }

  async function fetchTimeline() {
    const token = ++timeline.request;
    timeline.controller = new AbortController();
    try {
      const r = await fetch("/api/builder/motion_preview", {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(state.spec),
        signal:timeline.controller.signal
      });
      const data = await r.json();
      if (token !== timeline.request) return false;
      if (!r.ok) throw Error(data.error);
      timeline.tracks = data;
      $("motionStatus").textContent = "601 sampled poses · Fluid and floating bodies remain stationary.";
      return true;
    } catch (e) {
      if (token === timeline.request) $("motionStatus").textContent = e.message;
      return false;
    } finally {
      if (token === timeline.request) timeline.pending = null;
    }
  }

  function renderTimeline() {
    stopTimeline();
    const tracks = $("motionTracks"), duration = Number(state.spec.simulationTime);
    tracks.replaceChildren();
    $("motionTime").max = duration;
    const moving = state.spec.shapes.filter(s => s.type === "Moving" && s.motion &&
      (s.motion.mode === "prescribed" || s.motion.moveParticles !== false));
    $("motionTime").disabled = $("motionPlay").disabled = !moving.length;
    $("motionStatus").textContent = moving.length ? "Preview moving particles before running." : "Add a Moving region with physical motion.";
    for (const s of moving) {
      const m = s.motion, start = m.startTime ?? 0, length = m.duration ?? duration;
      const title = document.createElement("strong");
      title.textContent = s.name;
      tracks.append(title);
      const fields = document.createElement("div");
      fields.className = "grid-2";
      for (const [key,label,value] of [["startTime","Start (s)",start],["duration","Duration (s)",length]]) {
        const field = document.createElement("label");
        field.className = "mini-field";
        field.textContent = label;
        const input = document.createElement("input");
        Object.assign(input,{type:"number",step:"any",min:key === "duration" ? 0.000001 : 0,value,required:true,disabled:!editable(s)});
        input.onchange = () => {
          if (!input.reportValidity() || (key === "duration" && m.wavePaddle && input.valueAsNumber < 2*m.waveRamp)) {
            input.value = value;
            return showToast("Check timing and paddle ramps.", "warn");
          }
          pushUndo();
          m[key] = input.valueAsNumber;
          renderTimeline();
          renderInspector();
        };
        field.append(input);
        fields.append(field);
      }
      const bar = document.createElement("div"), span = document.createElement("div");
      bar.className = "track";
      span.style.marginLeft = Math.min(100,100*start/duration)+"%";
      span.style.width = Math.max(0,100*Math.min(length,duration-start)/duration)+"%";
      bar.append(span);
      tracks.append(fields,bar);
    }
    $("motionStop").onclick = stopTimeline;
    $("motionTime").oninput = async () => {
      const requested = $("motionTime").value;
      if (await loadTimeline() && requested === $("motionTime").value) showFrame(Number(requested));
    };
    $("motionPlay").onclick = async () => {
      if (timeline.playing) {
        timeline.playing = false;
        cancelAnimationFrame(timeline.frame);
        $("motionPlay").textContent = "Play";
      } else if (await loadTimeline()) {
        if (timeline.time >= duration) timeline.time = 0;
        timeline.playing = true;
        $("motionPlay").textContent = "Pause";
        timeline.last = performance.now();
        timeline.frame = requestAnimationFrame(playFrame);
      }
    };
  }

  let zoneTool = null;

  function zonePoint(ev) {
    const pos = getCanvasPos(ev), w = screenToWorld(pos.x,pos.y);
    const pt = measurePoint(w.x,w.y,ev.altKey,"both");
    return [pt.x,pt.y];
  }

  function drawZones() {
    const draw = (kind, a, b, label) => {
      const p = worldToScreen(...a), q = worldToScreen(...b);
      const dx = q.x-p.x, dy = q.y-p.y;
      ctx.save();
      ctx.translate(p.x,p.y);
      ctx.lineWidth = 2;
      if (kind === "refinement") {
        ctx.fillStyle = "rgba(45,212,191,0.16)";
        ctx.strokeStyle = "#2dd4bf";
        ctx.fillRect(0,0,dx,dy);
        ctx.strokeRect(0,0,dx,dy);
      } else {
        const length = Math.hypot(dx,dy);
        if (!length) { ctx.restore(); return; }
        ctx.rotate(Math.atan2(dy,dx));
        const extent = Math.hypot(viewWidth,viewHeight);
        const gradient = ctx.createLinearGradient(0,0,length,0);
        gradient.addColorStop(0,"rgba(251,146,60,0.03)");
        gradient.addColorStop(1,"rgba(251,146,60,0.38)");
        ctx.fillStyle = gradient;
        ctx.fillRect(0,-extent,length,2*extent);
        ctx.strokeStyle = "#fb923c";
        ctx.strokeRect(0,-extent,length,2*extent);
        ctx.beginPath();
        ctx.moveTo(0,0); ctx.lineTo(length,0);
        ctx.lineTo(length-9,-5); ctx.moveTo(length,0); ctx.lineTo(length-9,5);
        ctx.stroke();
        ctx.rotate(-Math.atan2(dy,dx));
      }
      ctx.fillStyle = ctx.strokeStyle;
      ctx.font = "bold 12px sans-serif";
      ctx.fillText(label,4,-6);
      ctx.restore();
    };
    (state.spec.refinement || []).forEach((z,i) => draw("refinement",z.lower,z.upper,"L"+(i+1)+" ×"+z.ratio));
    (state.spec.dampingZones || []).forEach(z => draw("dampingZones",z.from,z.to,z.rate+" s⁻¹"));
    if (zoneTool?.end) draw(zoneTool.kind,zoneTool.start,zoneTool.end,"");
  }

  function finishZone(ev) {
    const {kind,start:a} = zoneTool, b = zonePoint(ev), sp = state.spec;
    zoneTool = null;
    const status = $("zoneStatus");
    function fail(msg) { status.textContent = msg; renderCanvas(); }
    const value = id => $(id).valueAsNumber;
    let zone;
    if (kind === "refinement") {
      const lower = a.map((v,i)=>Math.min(v,b[i])), upper = a.map((v,i)=>Math.max(v,b[i]));
      if (sp.dimensions === 3) { lower.push(value("zoneLo")); upper.push(value("zoneHi")); }
      if (!lower.every((v,i) => v < upper[i])) return fail("Draw a box with positive width, height and depth.");
      const parent = sp.refinement?.at(-1);
      if (parent && (sp.dimensions === 3 || !lower.every((v,i) => v > parent.lower[i] && upper[i] < parent.upper[i])))
        return fail("Use one 3D box or nest each 2D box inside its parent.");
      zone = { lower, upper, ratio:Number($("zoneRatio").value) };
    } else {
      const rate = value("zoneRate"), overlimit = value("zoneExtra");
      if (!(rate >= 0 && overlimit >= 0) || (a[0] === b[0] && a[1] === b[1]))
        return fail("Use nonnegative values and drag between distinct points.");
      if (sp.dimensions === 3) { a.push(0); b.push(0); }
      zone = { from:a, to:b, rate, overlimit };
    }
    sceneChange(() => (sp[kind] ??= []).push(zone));
  }

  function renderZones() {
    const sp = state.spec, panel = $("zoneRows"), status = $("zoneStatus");
    zoneTool = null;
    panel.replaceChildren();
    $("zoneZ").classList.toggle("hidden", sp.dimensions !== 3);
    status.textContent = "";
    const problem = sp.probes?.length || sp.shapes.some(s => !["Fixed","Fluid"].includes(s.type));
    if (problem) status.textContent = "Refinement requires only fixed walls and fluid, without probes. Try the Local Refinement starter. Damping is independent.";
    $("paintZone").disabled = !!problem;
    for (const [id,kind] of [["paintZone","refinement"],["drawDamping","dampingZones"]]) {
      $(id).onclick = () => {
        stopTimeline();
        setTool("select");
        zoneTool = {kind};
        status.textContent = "Drag in X-Y to draw. Press Esc to cancel.";
      };
      let dx = sp.dx;
      (sp[kind] || []).forEach((z,i) => {
        const refine = kind === "refinement";
        if (refine) dx /= z.ratio;
        const row = sceneRow(panel, refine ? "L"+(i+1)+" · Δx "+Number(dx.toPrecision(4))+" m" : "Ramp "+(i+1)+" · "+z.rate+" s⁻¹");
        row.title = JSON.stringify(z);
        const edit = sceneButton(row,"Edit", () => {
          if (refine) {
            const ratio = Number($("zoneRatio").value);
            sceneChange(() => z.ratio = ratio);
          } else {
            const rate = $("zoneRate").valueAsNumber, extra = $("zoneExtra").valueAsNumber;
            if (!(rate >= 0 && extra >= 0)) return showToast("Use nonnegative damping values.", "warn");
            sceneChange(() => Object.assign(z, {rate, overlimit:extra}));
          }
        });
        edit.textContent = refine ? "Set Ratio" : "Set Rate & Limit";
        edit.title = "Apply the values above to this zone";
        sceneButton(row,"Remove",()=>sceneChange(()=>sp[kind].splice(i,1))).disabled = refine && i < sp[kind].length-1;
      });
    }
  }

  function renderWorkspace() {
    renderLayers();
    renderTimeline();
    renderZones();
  }

  let jointPick = false;
  let jointPreview = null;

  function drawJointPreview() {
    if (!jointPreview?.end) return;
    const { shapes, anchor, direction, start, end } = jointPreview;
    let angle = 0, dx = 0, dy = 0;
    if (direction) {
      const distance = (end.x-start.x)*direction[0] + (end.y-start.y)*direction[1];
      [dx,dy] = direction.map(value => value*distance);
    } else {
      angle = Math.atan2(end.y-anchor[1], end.x-anchor[0]) -
        Math.atan2(start.y-anchor[1], start.x-anchor[0]);
    }
    const c = Math.cos(angle), s = Math.sin(angle);
    ctx.save();
    ctx.strokeStyle = "#5eead4";
    ctx.lineWidth = 2;
    ctx.setLineDash([6,4]);
    for (const shape of shapes) {
      for (const ring of shapePreviewRings(shape)) {
        ctx.beginPath();
        ring.forEach(([x,y], i) => {
          const a = x-anchor[0], b = y-anchor[1];
          const p = worldToScreen(anchor[0]+c*a-s*b+dx, anchor[1]+s*a+c*b+dy);
          if (i === 0) ctx.moveTo(p.x,p.y);
          else ctx.lineTo(p.x,p.y);
        });
        if (shape.kind !== "polyline" || shape.closed) ctx.closePath();
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  function drawJointAnchors() {
    if (settingsTab !== "joints") return;
    drawJointPreview();
    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = "#fbbf24";
    ctx.lineWidth = 2;
    (state.spec.joints || []).forEach((j, i) => {
      if (!j.anchor) return;
      const p = worldToScreen(...j.anchor);
      ctx.beginPath();
      ctx.arc(p.x, p.y, 7, 0, Math.PI*2);
      ctx.stroke();
      ctx.fillText("J" + (i+1), p.x+10, p.y-8);
      if (j.axis) {
        const [x,y] = j.axis, length = Math.hypot(x,y);
        if (!length) return;
        ctx.beginPath();
        ctx.moveTo(p.x-32*x/length, p.y+32*y/length);
        ctx.lineTo(p.x+32*x/length, p.y-32*y/length);
        ctx.stroke();
      }
    });
    ctx.restore();
  }

  function renderJoints(index = -1) {
    jointPick = false;
    jointPreview = null;
    const sp = state.spec, rows = sp.joints || [], dims = Number(sp.dimensions);
    const planar = dims === 2, selected = rows[index], j = selected || {};
    const bodies = sp.shapes.filter(s => s.type === "Floating");
    const groups = new Map(bodies.map(s => [Number(s.groupMarker ?? sp.shapes.indexOf(s)+1), s]));
    const lines = visibleGuides();
    const constrained = bodies.filter(s => ["hinge","components"].includes(s.floating?.constraintMode));
    const a = $("jointA"), b = $("jointB"), kind = $("jointKind"), guide = $("jointGuide");
    const list = $("jointList"), links = $("jointBodies");
    list.replaceChildren();
    links.replaceChildren();
    a.replaceChildren();
    b.replaceChildren(new Option("Fixed World", "0"));
    guide.replaceChildren(new Option("Copy Construction Line…", ""));
    lines.forEach((g,i) => guide.add(new Option("Line "+(i+1), i)));
    guide.classList.toggle("hidden", !lines.length);
    for (const [marker, body] of groups) {
      for (const el of [a,b]) el.add(new Option(marker+" · "+body.name, marker));
    }
    function button(container, label, action) {
      const btn = document.createElement("button");
      btn.className = "btn-mini";
      btn.textContent = label;
      btn.onclick = action;
      container.append(btn);
      return btn;
    }
    bodies.forEach(body => button(links, body.name+" · "+(body.floating?.constraintMode || "free"), () => {
      if (!editable(body)) return showToast("Unlock and show this body in Scene.", "info");
      selectRegions([body.id]);
      renderInspector();
      $("shFCMode")?.scrollIntoView({block:"center"});
      renderCanvas();
    }));
    const labels = { hinge:"Hinge", ball:"Ball", line:"Sliding Guide", pulley:"Pulley" };
    rows.forEach((r,i) => {
      const label = "J"+(i+1)+" · "+labels[r.kind]+" · "+r.a+" ↔ "+(r.b || "World");
      button(list, label, () => renderJoints(i)).classList.toggle("active", i === index);
    });
    if (selected) a.value = j.a;
    b.value = j.b ?? 0;
    kind.querySelector('[value="pulley"]').disabled = !planar;
    kind.value = j.kind || "hinge";
    $("jointIterations").value = sp.jointIterations ?? 32;
    $("jointK").value = j.stiffness ?? 0;
    $("jointC").value = j.damping ?? 0;
    $("jointRest").value = j.restAngle ?? 0;
    $("jointRatio").value = j.ratio ?? 1;
    $("jointSeparate").checked = !!j.attachment;
    $("jointLock").checked = planar && !!j.lockRotation;
    $("jointLock").disabled = !planar;
    function vector(id, label, values) {
      const el = $(id);
      el.innerHTML = '<div class="grid-'+dims+'">'+["X","Y","Z"].slice(0,dims).map((ax,i) =>
        '<label class="mini-field">'+label+' '+ax+'<input type="number" step="any" required value="'+Number(values?.[i] ?? 0)+'"></label>').join("")+'</div>';
      return [...el.querySelectorAll("input")];
    }
    const point = vector("jointAnchor", "Anchor", j.anchor);
    const axis = vector("jointAxis", "Axis", j.axis || (planar ? [1,0] : [0,0,1]));
    const attachment = vector("jointAttachment", "Attach", j.attachment || j.anchor);
    const preview = $("previewJoint"), previewStatus = $("jointPreviewStatus");
    function show(id, visible) {
      $(id).disabled = !visible;
      $(id).classList.toggle("hidden", !visible);
    }
    function fields() {
      jointPick = false;
      jointPreview = null;
      preview.disabled = !planar || !bodies.length || kind.value === "pulley";
      previewStatus.textContent = preview.disabled ? "Preview is available for 2D hinges, ball joints and sliding guides." : "";
      $("pickJoint").textContent = "Pick Anchor in X-Y";
      $("jointError").textContent = "";
      const line = kind.value === "line", pulley = kind.value === "pulley";
      b.disabled = line;
      if (line) b.value = 0;
      show("jointPoint", !pulley);
      show("jointAxis", line || (!planar && kind.value === "hinge"));
      show("jointSlide", line);
      show("jointAttachment", line && $("jointSeparate").checked);
      show("jointSpring", kind.value === "hinge");
      show("jointBelt", pulley);
    }
    kind.onchange = $("jointSeparate").onchange = fields;
    fields();
    preview.onclick = () => {
      const anchor = point.map(input => input.valueAsNumber);
      const shapes = bodies.filter(body => Number(body.groupMarker ?? sp.shapes.indexOf(body)+1) === Number(a.value));
      const axisValues = axis.map(input => input.valueAsNumber);
      const sliding = kind.value === "line";
      const length = Math.hypot(...axisValues);
      if (!shapes.length || !anchor.every(Number.isFinite) || (sliding && !(length > 0 && Number.isFinite(length)))) {
        previewStatus.textContent = "Choose Body A and enter a valid anchor and direction.";
        return;
      }
      jointPick = false;
      jointPreview = { shapes, anchor, direction: sliding ? axisValues.map(value => value/length) : null };
      previewStatus.textContent = "Drag in X-Y to guide Body A. Body B stays fixed. Esc exits.";
      renderCanvas();
    };
    $("pickJoint").onclick = () => {
      jointPreview = null;
      previewStatus.textContent = "";
      jointPick = !jointPick;
      $("pickJoint").textContent = jointPick ? "Click X-Y · Click Here to Cancel" : "Pick Anchor in X-Y";
    };
    guide.onchange = () => {
      const g = lines[guide.value];
      if (!g) return;
      point[0].value = g.x0;
      point[1].value = g.y0;
      axis[0].value = g.x1-g.x0;
      axis[1].value = g.y1-g.y0;
      if (!planar) axis[2].value = 0;
      guide.value = "";
      fields();
    };
    const scheme = sp.timeStepping?.type ?? sp.timeStepping ?? "SymplecticTimeStepping";
    const conflict = !bodies.length ? "Set a region’s Type to Floating to create a joint." :
      constrained.length ? "Set Body Constraints to Free for "+constrained.map(s=>s.name).join(", ")+"." :
      sp.gpu?.dualGPU ? "Disable Dual GPU for floating bodies." :
      (sp.periodicity?.mode ?? "off") !== "off" ? "Disable periodic boundaries for joints." :
      !["SymplecticTimeStepping","SingleNeighborTimeStepping"].includes(scheme) ? "Choose Symplectic or Single Neighbor time stepping." : "";
    const missing = rows.some(r => !groups.has(r.a) || (r.b && !groups.has(r.b)));
    $("jointWarning").textContent = conflict || (missing ? "Missing floating group. Edit or delete the affected joint." : "");
    $("saveJoint").disabled = !!conflict;
    $("saveJoint").textContent = selected ? "Update Joint" : "Add Joint";
    $("newJoint").onclick = () => renderJoints();
    $("deleteJoint").classList.toggle("hidden", !selected);
    $("deleteJoint").onclick = () => {
      pushUndo();
      rows.splice(index,1);
      renderJoints();
      renderCanvas();
    };
    $("jointForm").onsubmit = e => {
      e.preventDefault();
      const row = {kind:kind.value, a:Number(a.value), b:Number(b.value)};
      const error = msg => $("jointError").textContent = msg;
      if (row.a === row.b) return error("Choose two distinct groups or the fixed world.");
      if (!planar && row.kind === "pulley") return error("Pulleys require a 2D case.");
      const read = inputs => inputs.map(el => el.valueAsNumber);
      if (row.kind === "pulley") {
        row.ratio = $("jointRatio").valueAsNumber;
        if (!row.b || !row.ratio) return error("Choose a second body and a nonzero ratio.");
      } else {
        row.anchor = read(point);
        if (!$("jointAxis").disabled) {
          row.axis = read(axis);
          if (!Math.hypot(...row.axis)) return error("The axis must be nonzero.");
        }
        if (row.kind === "hinge") {
          row.stiffness = $("jointK").valueAsNumber;
          row.damping = $("jointC").valueAsNumber;
          row.restAngle = $("jointRest").valueAsNumber;
        }
        if (row.kind === "line") {
          if ($("jointSeparate").checked) row.attachment = read(attachment);
          row.lockRotation = $("jointLock").checked;
        }
      }
      pushUndo();
      sp.joints ??= [];
      sp.joints[selected ? index : rows.length] = row;
      sp.jointIterations = $("jointIterations").valueAsNumber;
      renderJoints(sp.joints.indexOf(row));
      renderCanvas();
    };
  }

  function showSettingsTab(name) {
    if (name !== "properties") previousSettingsTab = name;
    const leavingJoints = settingsTab === "joints";
    if (leavingJoints) jointPreview = null;
    if (settingsTab === "scene") { stopTimeline(); zoneTool = null; }
    if (name === "scene") renderWorkspace();
    settingsTab = name;
    jointPick = false;
    if (name === "joints") renderJoints();
    if (leavingJoints || name === "joints" || name === "scene") renderCanvas();
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === `tab-${name}`));
    $("settingsSidebar").scrollTop = 0;
  }

  const geometryFields = {
    shX: "x", shY: "y", shW: "width", shH: "height", shAng: "angle",
    shCx: "cx", shCy: "cy", shRad: "radius", shThick: "thickness",
    shZMin: "zMin", shZMax: "zMax", shOff: "offset", shWL: "waterLevel",
    shStlScale: "scale", shStlTx: "tx", shStlTy: "ty", shStlTz: "tz",
    prX: "x", prY: "y", prZ: "z", prRad: "radius",
  };

  function formatParameter(value) {
    return String(Number(value.toPrecision(8)));
  }

  function showFormulaCount() {
    const count = [...state.spec.shapes, ...(state.spec.probes || [])]
      .reduce((n, item) => n + (item.formulas ? Object.keys(item.formulas).length : 0), 0);
    $("geometryLinks").textContent = count ? count + (count === 1 ? " linked field" : " linked fields") : "";
    $("sweepFormulaHint").hidden = !count;
  }

  function displayParameters(reset = false) {
    showFormulaCount();
    const input = $("geometryDefinitions");
    const source = state.spec.geometryParameters || "";
    if (reset || input.defaultValue !== source) {
      input.defaultValue = source;
      input.value = source;
      $("geometryMessage").textContent = "";
    }
    $("parameterExample").disabled = !!input.value.trim();
    const env = GeometryParameters.parameters(source, state.spec.dx);
    updateDrawInputs();
    const list = $("geometryValues");
    list.replaceChildren();
    for (const [name, value] of env.values) {
      if (name === "dx") continue;
      const label = document.createElement("span"), result = document.createElement("span");
      label.textContent = name;
      result.textContent = formatParameter(value);
      list.append(label, result);
    }
  }

  function applyParameters(source, dx) {
    const next = deepClone(state.spec);
    try {
      GeometryParameters.resolve(next, source, dx);
      if (state.spec.shapes.some((s,i) => !editable(s) && JSON.stringify(s) !== JSON.stringify(next.shapes[i])))
        throw Error("Unlock and show linked regions before changing their dimensions.");
    } catch (error) {
      const message = $("geometryMessage");
      message.classList.add("invalid");
      message.textContent = error.message;
      showToast(escapeHtml(error.message), "warn");
      $("inpDx").value = state.spec.dx;
      return false;
    }
    if ((source || "") === (state.spec.geometryParameters || "") && dx === state.spec.dx) return true;
    pushUndo();
    state.spec = next;
    syncAllUIFromSpec();
    renderCanvas();
    scheduleDiscretize();
    return true;
  }

  function initParameters() {
    const input = $("geometryDefinitions"), message = $("geometryMessage");
    const edited = () => {
      $("parameterExample").disabled = !!input.value.trim();
      message.classList.remove("invalid");
      message.textContent = input.value === (state.spec.geometryParameters || "") ? "" : "Unapplied edits";
    };
    input.addEventListener("input", edited);
    $("parameterExample").onclick = () => {
      input.value = "L = 2\nH = 1\nWaterDepth = 0.4H\nWallThickness = 4Δx";
      edited();
      input.focus();
    };
    $("resetGeometry").onclick = () => displayParameters(true);
    $("applyGeometry").onclick = () => {
      if (applyParameters(input.value.trim(), state.spec.dx)) {
        displayParameters(true);
        message.classList.remove("invalid");
        message.textContent = "Parameters applied";
      }
    };
    input.addEventListener("keydown", event => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        $("applyGeometry").click();
      }
    });
  }

  function bindGeometryFields(item, prefix) {
    for (const [id, key] of Object.entries(geometryFields)) {
      if (id.startsWith(prefix)) bindFormula($(id), item, key);
    }
  }

  function bindFormula(el, item, key) {
    if (!key || !el) return;
    const expression = item.formulas?.[key];
    const resolved = el.value;
    el.type = "text";
    el.spellcheck = false;
    el.maxLength = 256;
    el.title = "Number or formula, e.g. 0.3L or 4Δx";
    if (expression) {
      el.value = expression;
      el.classList.add("linked-field");
      el.title = expression + " = " + resolved;
      if (el.closest(".mini-field")) {
        const output = document.createElement("small");
        output.className = "formula-result";
        output.textContent = "= " + formatParameter(Number(resolved));
        el.after(output);
      }
    }
    el.addEventListener("keydown", e => {
      if (e.key === "Enter") el.blur();
      if (e.key === "Escape") { e.stopPropagation(); el.value = expression ?? resolved; el.blur(); }
    });
    el.addEventListener("change", () => {
      const text = el.value.trim();
      const next = deepClone(item);
      next.formulas ??= {};
      const optional = key === "waterLevel" || (key === "radius" && !item.kind);
      try {
        if (!text && optional) {
          delete next.formulas[key];
          next[key] = null;
        } else {
          next.formulas[key] = text;
          GeometryParameters.resolve({ shapes: [next] }, state.spec.geometryParameters, state.spec.dx);
          if (GeometryParameters.literal(text)) delete next.formulas[key];
        }
      } catch (error) {
        el.value = expression ?? resolved;
        showToast(escapeHtml(error.message), "warn");
        return;
      }
      pushUndo();
      Object.assign(item, next);
      if (!Object.keys(item.formulas).length) delete item.formulas;
      refreshAfterGeometryEdit();
    });
  }

  function transformByGuide(s, g, op, value, height = 0) {
    const { x0, y0, x1, y1 } = g;
    const heading = Math.atan2(y1-y0, x1-x0);
    const u = Math.cos(heading), v = Math.sin(heading);
    const rad = value * Math.PI / 180;
    const c = Math.cos(rad), sn = Math.sin(rad);
    const mesh = s.kind === "stl";
    const keys = mesh ? ["tx", "ty", "tz"] : ["x", "y", "z"];
    const [x, y, z] = keys.map(k => Number(s[k] ?? 0));
    if (op === "axis") {
      // Work in the guide's tangent, left normal and vertical frame.
      const offset = (y-y0)*u - (x-x0)*v;
      const change = (c-1)*offset - sn*(z-height);
      s[keys[0]] = x - v*change;
      s[keys[1]] = y + u*change;
      s[keys[2]] = height + sn*offset + c*(z-height);
      if (mesh) gizmo.tilt(s, 1, 2, rad, heading);
    } else if (op === "rotate") {
      if (mesh || !s.kind) {
        s[keys[0]] = x0 + c*(x-x0) - sn*(y-y0);
        s[keys[1]] = y0 + sn*(x-x0) + c*(y-y0);
        if (mesh) s.rz = Number(s.rz ?? 0) + value;
      } else applyRotateShapeAround(s, deepClone(s), rad, x0, y0);
    } else if (op === "mirror") {
      const reflect = ([a, b]) => {
        const d = (b-y0)*u - (a-x0)*v;
        return [roundCoord(a + 2*v*d), roundCoord(b - 2*u*d)];
      };
      if (s.kind === "polygon") {
        s.vertices = s.vertices.map(reflect).reverse();
        if (s.holes) s.holes = s.holes.map(ring => ring.map(reflect).reverse());
      } else if (s.kind === "polyline") {
        s.points = s.points.map(reflect);
        if (s.side === "left") s.side = "right";
        else if (s.side === "right") s.side = "left";
      } else if (s.kind === "rectangle") {
        // Reflection reverses local Y. The old upper-left becomes the new origin.
        const origin = s.centered ? [x,y] : shapePreviewRings(s)[0][3];
        [s.x, s.y] = reflect(origin);
        s.angle = 2*heading - Number(s.angle ?? 0);
      } else if (!s.kind) {
        [s.x, s.y] = reflect([x,y]);
      } else {
        [s.cx, s.cy] = reflect([s.cx,s.cy]);
        if (s.kind === "regular_polygon") s.angle = 2*heading - Number(s.angle ?? 0);
      }
    } else {
      const dx = value * (op === "along" ? u : -v);
      const dy = value * (op === "along" ? v : u);
      if (s.kind) translateShape(s, dx, dy);
      else { s.x = x + dx; s.y = y + dy; }
      if (s.waterLevel != null && Number(state.spec.dimensions) === 2) s.waterLevel += dy;
    }
  }

  function renderGuideTransform() {
    const panel = $("guideTransform"), ref = $("guideReference"), operation = $("guideOperation");
    const items = state.selection?.kind === "probe"
      ? state.spec.probes.filter(p => p.id === state.selection.id) : selectedRegions();
    const lines = visibleGuides();
    panel.classList.toggle("hidden", !items.length || !lines.length);
    if (!items.length || !lines.length) return;
    const previous = ref.value;
    ref.replaceChildren();
    lines.forEach((g, i) => {
      const angle = Math.atan2(g.y1-g.y0, g.x1-g.x0)*180/Math.PI;
      ref.add(new Option("Line " + (i+1) + " · " + angle.toFixed(1) + "° · (" + g.x0 + ", " + g.y0 + ")", i));
    });
    ref.value = lines[previous] ? previous : "0";
    const axis = Number(state.spec.dimensions) === 3 && items.every(s =>
      s.kind === "stl" || (!s.kind && s.probeType !== "water_column"));
    operation.querySelector('[value="axis"]').disabled = !axis;
    operation.querySelector('[value="mirror"]').disabled = items.some(s => s.kind === "stl");
    if (operation.selectedOptions[0]?.disabled) operation.value = "rotate";
    const input = $("guideValue"), z = $("guideHeight");
    function fields() {
      const op = operation.value;
      const distance = op === "along" || op === "normal";
      const label = distance ? "Distance d (m)" : "Angle θ (°)";
      if ($("guideValueLabel").textContent !== label) input.value = distance ? state.spec.dx : 90;
      $("guideValueLabel").textContent = label;
      $("guideValueRow").classList.toggle("hidden", op === "mirror");
      $("guideHeightRow").classList.toggle("hidden", op !== "axis");
      $("guideExplanation").textContent = {
        axis: "Right-hand rotation along the drawn direction at height Z.",
        rotate: "Positive angles turn counterclockwise about the square anchor.",
        along: "Positive distance follows the drawn direction.",
        normal: "Positive distance moves left of the drawn direction.",
        mirror: "Reflect the selection in X-Y across the line."
      }[op];
    }
    fields();
    operation.onchange = fields;
    ref.onchange = renderCanvas;
    $("applyGuide").onclick = () => {
      const op = operation.value;
      if (op !== "mirror" && !input.reportValidity()) return;
      if (op === "axis" && !z.reportValidity()) return;
      const next = deepClone(items);
      next.forEach(s => transformByGuide(s, lines[ref.selectedIndex], op, input.valueAsNumber, z.valueAsNumber));
      const finite = value => typeof value === "number" ? Number.isFinite(value) :
        !value || typeof value !== "object" || Object.values(value).every(finite);
      if (!finite(next)) return showToast("Transform exceeds the numeric range.", "error");
      pushUndo();
      items.forEach((s, i) => Object.assign(s, next[i]));
      refreshAfterGeometryEdit();
    };
  }

  let paddleRequest;
  async function previewPaddle(motion) {
    const box = $("wavePreview");
    if (!box) return;
    paddleRequest?.abort();
    const request = paddleRequest = new AbortController();
    const { dimensions, simulationTime, constants } = state.spec;
    try {
      const response = await fetch("/api/builder/paddle", {
        signal: request.signal,
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ motion, dimensions, simulationTime, gravity: constants.g }),
      });
      const data = await response.json();
      if (!response.ok) throw Error(data.error || "Cannot calculate piston motion.");
      if (!box.isConnected || request.signal.aborted) return;
      const peak = Math.max(...data.curve.map(Math.abs)) || 1;
      const points = data.curve.map((d,i) => (300*i/(data.curve.length-1))+","+(43-38*d/peak)).join(" ");
      const mm = x => (1000*x).toFixed(2);
      box.innerHTML = `<div>λ = ${data.wavelength.toFixed(3)} m · A₁ = ${mm(data.amplitude)} mm · A₂ = ${mm(data.harmonic)} mm</div>
        <svg viewBox="0 0 300 86" role="img" aria-label="Piston displacement over time" style="width:100%;background:#0b1525">
          <path d="M0 43H300" stroke="#64748b" stroke-dasharray="4 4"/>
          <polyline fill="none" stroke="#5eead4" stroke-width="2" points="${points}"/>
        </svg>
        <small>Displacement ±${mm(peak)} mm · First ${data.span.toFixed(2)} s of Motion</small>`;
      if (motion.startTime + motion.duration > simulationTime) {
        box.append(document.createElement("br"), "Simulation ends before the paddle stops.");
      }
    } catch (error) {
      if (!request.signal.aborted) box.textContent = error.message;
    }
  }

  function renderInspector() {
    if (selectedRegions().some(s => !editable(s))) state.selection = null;
    renderGuideTransform();
    // A pick creates a new selection. Keep the scroll position during edits and drags.
    if (state.selection !== inspectedSelection) {
      inspectedSelection = state.selection;
      if (state.selection) showSettingsTab("properties");
      else if (settingsTab === "properties") showSettingsTab(previousSettingsTab);
    }
    const body = $("inspectorBody");
    const delBtn = $("btnDeleteSelected");
    if (!state.selection) {
      $("inspectorTitle").textContent = "Properties";
      delBtn.classList.add("hidden");
      body.innerHTML = `<div class="inspector-empty">Choose Select (V), then click a region or probe to edit its properties.</div>`;
      return;
    }

    delBtn.classList.remove("hidden");

    if (state.selection.kind === "group") {
      const shapes = selectedRegions();
      if (shapes.length !== state.selection.ids.length) {
        selectRegions(shapes.map(s => s.id));
        return renderInspector();
      }
      $("inspectorTitle").textContent = `${shapes.length} Regions`;
      body.innerHTML = `<div class="sub-card">
        <div class="sub-card-title">Combine Regions</div>
        <ol>${shapes.map(s => `<li>${escapeHtml(s.name)} · ${escapeHtml(s.type)}</li>`).join("")}</ol>
        <p>Replaces all selected regions with polygons using the first region’s properties. Difference subtracts the others from the first.</p>
        <div class="grid-2">
          <button class="btn-mini" data-combine="union">Union</button>
          <button class="btn-mini" data-combine="difference">Difference</button>
          <button class="btn-mini" data-combine="intersection">Intersection</button>
        </div></div>`;
      body.querySelectorAll("[data-combine]").forEach(btn => {
        btn.onclick = () => combineRegions(btn.dataset.combine);
      });
      return;
    }

    if (state.selection.kind === "probe") {
      const pr = state.spec.probes.find((p) => p.id === state.selection.id);
      if (!pr) { state.selection = null; renderInspector(); return; }
      $("inspectorTitle").textContent = `Probe: ${pr.name}`;
      const is3D = Number(state.spec.dimensions) === 3;
      const isCol = pr.probeType === "water_column";
      const curMethod = pr.method || (isCol ? "max" : "shepard");
      const methodOpts = isCol
        ? `
            <option value="max" ${curMethod === "max" ? "selected" : ""}>Max Fluid Height (default)</option>
            <option value="mean" ${curMethod === "mean" ? "selected" : ""}>Mean Column Height</option>
          `
        : `
            <option value="shepard" ${curMethod === "shepard" ? "selected" : ""}>Shepard (∑ W/ρ f / ∑ W/ρ)</option>
            <option value="sph" ${curMethod === "sph" ? "selected" : ""}>Standard SPH (∑ m/ρ W f)</option>
            <option value="nearest" ${curMethod === "nearest" ? "selected" : ""}>Nearest Fluid Particle</option>
            <option value="mean" ${curMethod === "mean" ? "selected" : ""}>Arithmetic Mean (1/N ∑ f)</option>
          `;
      body.innerHTML = `
        <div class="field-grid">
          <label class="ctrl-row"><span>Name</span><input id="prName" type="text" value="${escapeHtml(pr.name)}" /></label>
          <label class="ctrl-row"><span>Probe Type</span>
            <select id="prType">
              <option value="pressure" ${pr.probeType === "pressure" ? "selected" : ""}>Pressure</option>
              <option value="velocity" ${pr.probeType === "velocity" ? "selected" : ""}>Velocity</option>
              <option value="water_column" ${pr.probeType === "water_column" ? "selected" : ""}>Water Column</option>
            </select>
          </label>
          <label class="ctrl-row"><span>Probe Math</span>
            <select id="prMethod">${methodOpts}</select>
          </label>
          <div class="${is3D ? "grid-3" : "grid-2"}">
            <label class="mini-field"><span>X (m)</span><input id="prX" type="number" step="0.01" value="${pr.x}" /></label>
            <label class="mini-field"><span>Y (m)</span><input id="prY" type="number" step="0.01" value="${pr.y}" /></label>
            ${is3D ? `<label class="mini-field"><span>Z (m)</span><input id="prZ" type="number" step="0.01" value="${pr.z ?? 0}" /></label>` : ""}
          </div>
          <label class="ctrl-row"><span>Support Radius (m)</span><input id="prRad" type="number" step="0.01" min="0" placeholder="default H" value="${pr.radius ?? ""}" /></label>
        </div>
      `;
      bindGeometryFields(pr, "pr");
      const bindP = (id, fn) => {
        const el = $(id);
        if (el) el.addEventListener("change", () => { pushUndo(); fn(el); renderProbeList(); renderInspector(); renderCanvas(); });
      };
      bindP("prName", (e) => { pr.name = e.value.trim() || "Probe"; });
      bindP("prType", (e) => {
        pr.probeType = e.value;
        pr.method = e.value === "water_column" ? "max" : "shepard";
      });
      bindP("prMethod", (e) => { pr.method = e.value; });
      return;
    }

    // Selected Shape Inspector
    const s = state.spec.shapes.find((sh) => sh.id === state.selection.id);
    if (!s) { state.selection = null; renderInspector(); return; }
    $("inspectorTitle").textContent = `Region: ${s.name}`;
    const is3D = Number(state.spec.dimensions) === 3;

    let geomHtml = "";
    if (s.kind === "rectangle") {
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Rectangle Geometry</div>
          <label class="check-row"><input id="shCentered" type="checkbox" ${s.centered ? "checked" : ""} /><span>Use Center for X, Y and Rotation</span></label>
          <div class="grid-2">
            <label class="mini-field"><span>X (m)</span><input id="shX" type="number" step="0.01" value="${s.x}" /></label>
            <label class="mini-field"><span>Y (m)</span><input id="shY" type="number" step="0.01" value="${s.y}" /></label>
            <label class="mini-field"><span>Width (m)</span><input id="shW" type="number" step="0.01" min="0.001" value="${s.width}" /></label>
            <label class="mini-field"><span>Height (m)</span><input id="shH" type="number" step="0.01" min="0.001" value="${s.height}" /></label>
          </div>
          <label class="ctrl-row"><span>Angle θ (°)</span><input id="shAng" type="number" step="1" value="${((Number(s.angle) || 0) * 180 / Math.PI).toFixed(1)}" /></label>
        </div>
      `;
    } else if (s.kind === "circle") {
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Circle Geometry</div>
          <div class="grid-2">
            <label class="mini-field"><span>Center X</span><input id="shCx" type="number" step="0.01" value="${s.cx}" /></label>
            <label class="mini-field"><span>Center Y</span><input id="shCy" type="number" step="0.01" value="${s.cy}" /></label>
            <label class="mini-field"><span>Radius r (m)</span><input id="shRad" type="number" step="0.01" min="0.001" value="${s.radius}" /></label>
            <label class="mini-field"><span>Segments</span><input id="shSegs" type="number" step="4" min="8" max="512" value="${s.segments || s.n || 64}" /></label>
          </div>
        </div>
      `;
    } else if (s.kind === "regular_polygon") {
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Regular Polygon</div>
          <div class="grid-2">
            <label class="mini-field"><span>Center X</span><input id="shCx" type="number" step="0.01" value="${s.cx}" /></label>
            <label class="mini-field"><span>Center Y</span><input id="shCy" type="number" step="0.01" value="${s.cy}" /></label>
            <label class="mini-field"><span>Radius r (m)</span><input id="shRad" type="number" step="0.01" min="0.001" value="${s.radius}" /></label>
            <label class="mini-field"><span>Sides</span><input id="shSides" type="number" step="1" min="3" max="64" value="${s.sides || 6}" /></label>
            <label class="mini-field"><span>Angle θ (°)</span><input id="shAng" type="number" step="1" value="${(Number(s.angle) || 0) * 180 / Math.PI}" /></label>
          </div>
        </div>
      `;
    } else if (s.kind === "polyline") {
      const pts = s.points || [];
      const rows = pts.map((pt, i) => `
        <div class="vertex-row">
          <span class="vertex-idx">${i + 1}</span>
          <input data-vidx="${i}" data-axis="0" type="number" step="0.01" value="${pt[0]}" />
          <input data-vidx="${i}" data-axis="1" type="number" step="0.01" value="${pt[1]}" />
          <button class="act-btn del" data-vdel="${i}" ${pts.length <= 2 ? "disabled" : ""}>✕</button>
        </div>
      `).join("");
      geomHtml = `
        <div class="sub-card">
          <div class="sub-card-title">Polyline Wall</div>
          <div class="grid-2">
            <label class="mini-field"><span>Thickness t (m)</span><input id="shThick" type="number" step="0.005" min="0.001" value="${s.thickness}" /></label>
            <label class="mini-field"><span>Side</span>
              <select id="shSide">
                <option value="right" ${s.side === "right" ? "selected" : ""}>right</option>
                <option value="left" ${s.side === "left" ? "selected" : ""}>left</option>
                <option value="both" ${(s.side === "both" || s.side === "center") ? "selected" : ""}>both (center)</option>
                ${s.closed ? `<option value="outward" ${s.side === "outward" ? "selected" : ""}>outward</option><option value="inward" ${s.side === "inward" ? "selected" : ""}>inward</option>` : ""}
              </select>
            </label>
          </div>
          <label class="check-row"><input id="shClosed" type="checkbox" ${s.closed ? "checked" : ""} /><span>Closed Ring (Outline Wall)</span></label>
          <div class="section-header" style="margin:2px 0 0;">
            <h3>Path Vertices (${pts.length})</h3>
            <button id="btnAddVert" class="btn-mini">+ Vertex</button>
          </div>
          <div class="vertex-table" id="vertexTable">${rows}</div>
        </div>
      `;
    } else if (s.kind === "polygon") {
      const pts = s.vertices || [];
      const rows = pts.map((pt, i) => `
        <div class="vertex-row">
          <span class="vertex-idx">${i + 1}</span>
          <input data-vidx="${i}" data-axis="0" type="number" step="0.01" value="${pt[0]}" />
          <input data-vidx="${i}" data-axis="1" type="number" step="0.01" value="${pt[1]}" />
          <button class="act-btn del" data-vdel="${i}" ${pts.length <= 3 ? "disabled" : ""}>✕</button>
        </div>
      `).join("");
      geomHtml = `
        <div class="sub-card">
          <div class="section-header" style="margin:0;">
            <h3>Polygon Vertices (${pts.length})</h3>
            <button id="btnAddVert" class="btn-mini">+ Vertex</button>
          </div>
          <div class="vertex-table" id="vertexTable">${rows}</div>
        </div>
      `;
    } else if (s.kind === "stl") {
      const triInfo = s.triangleCount ? `${s.triangleCount.toLocaleString()} tris` : "STL mesh";
      const isPacked = s.sampling === "packed";
      geomHtml = `
        <div class="sub-card">
          <div class="section-header" style="margin:0 0 6px;">
            <h3>STL Mesh (${triInfo})</h3>
            <button id="btnBrowseStlRow" class="btn-mini">Browse .STL…</button>
          </div>
          <label class="ctrl-row"><span>File Path</span><input id="shStlPath" type="text" value="${escapeHtml(s.path || "")}" placeholder="path/to/mesh.stl" /></label>
          <div class="grid-2" style="margin-top:4px;">
            <label class="mini-field"><span>Scale</span><input id="shStlScale" type="number" step="0.01" min="1e-6" value="${s.scale ?? 1.0}" /></label>
            <label class="check-row" style="align-self:end; padding-bottom:4px;"><input id="shStlClosed" type="checkbox" ${s.checkClosed !== false ? "checked" : ""} /><span>Check Closed</span></label>
          </div>
          <div class="sub-card-title" style="margin-top:6px;">Translation (m)</div>
          <div class="grid-3">
            <label class="mini-field"><span>t<sub>x</sub></span><input id="shStlTx" type="number" step="0.02" value="${s.tx ?? 0}" /></label>
            <label class="mini-field"><span>t<sub>y</sub></span><input id="shStlTy" type="number" step="0.02" value="${s.ty ?? 0}" /></label>
            <label class="mini-field"><span>t<sub>z</sub></span><input id="shStlTz" type="number" step="0.02" value="${s.tz ?? 0}" /></label>
          </div>
          <div class="sub-card-title" style="margin-top:6px;">Rotation (deg)</div>
          <div class="grid-3">
            <label class="mini-field"><span>r<sub>x</sub></span><input id="shStlRx" type="number" step="5" value="${s.rx ?? 0}" /></label>
            <label class="mini-field"><span>r<sub>y</sub></span><input id="shStlRy" type="number" step="5" value="${s.ry ?? 0}" /></label>
            <label class="mini-field"><span>r<sub>z</sub></span><input id="shStlRz" type="number" step="5" value="${s.rz ?? 0}" /></label>
          </div>
          ${isPacked ? `
          <div class="grid-2" style="margin-top:6px;">
            <label class="mini-field"><span>Layers (opt)</span><input id="shStlLayers" type="number" min="1" step="1" placeholder="solid" value="${s.layers ?? ""}" /></label>
            <label class="mini-field"><span>Relaxation Steps</span><input id="shStlIters" type="number" min="0" step="5" value="${s.iterations ?? 30}" /></label>
          </div>` : ""}
        </div>
      `;
    }

    const zHtml = (is3D && s.kind !== "stl") ? `
      <div class="sub-card">
        <div class="sub-card-title">3D Prism Extrusion (Z Vertical)</div>
        <div class="grid-2">
          <label class="mini-field"><span>z<sub>min</sub> (m)</span><input id="shZMin" type="number" step="0.02" value="${s.zMin ?? 0}" /></label>
          <label class="mini-field"><span>z<sub>max</sub> (m)</span><input id="shZMax" type="number" step="0.02" value="${s.zMax ?? 0.4}" /></label>
        </div>
        ${s.kind === "polyline" && s.closed ? `<button id="btnAddMatchingFloor" class="btn-mini" style="margin-top:6px; width:100%;" title="Create a matching Fixed floor slab below this wall">+ Add Matching Floor Slab</button>` : ""}
      </div>
    ` : "";

    const hydroHtml = s.type === "Fluid" ? `
      <div class="sub-card">
        <div class="sub-card-title">Fluid Initial Pressure</div>
        <label class="check-row"><input id="shHydro" type="checkbox" ${s.hydrostatic ? "checked" : ""} /><span>Hydrostatic Density Profile</span></label>
        <label class="ctrl-row"><span>Water Level (m)</span><input id="shWL" type="number" step="any" placeholder="Auto (Physics)" value="${s.waterLevel ?? ""}" /></label>
      </div>
    ` : "";

    const nmode = String(s.normalMode || "auto").toLowerCase();
    const isPolyline = s.kind === "polyline";
    const mdbcHtml = s.type !== "Fluid" ? `
      <div class="sub-card">
        <div class="sub-card-title">mDBC Ghost Normals</div>
        <label class="ctrl-row"><span>Direction</span>
          <select id="shNormalMode">
            <option value="auto" ${nmode === "auto" ? "selected" : ""}>auto (wetted faces)</option>
            <option value="both" ${nmode === "both" ? "selected" : ""}>both (all outward faces)</option>
            <option value="inward" ${nmode === "inward" ? "selected" : ""}>inward (cavity / fluid-facing)</option>
            <option value="outward" ${nmode === "outward" ? "selected" : ""}>outward (exterior)</option>
            <option value="left" ${nmode === "left" ? "selected" : ""}>${isPolyline ? "left (path left)" : "left (-x faces)"}</option>
            <option value="right" ${nmode === "right" ? "selected" : ""}>${isPolyline ? "right (path right)" : "right (+x faces)"}</option>
          </select>
        </label>
        <div style="font-size:11px; opacity:0.75; margin-top:4px; line-height:1.35;">
          Use <b>both</b> for baffles, dividers, or obstacles hit from either side (&ge; 2 layers thick); use single-sided modes for outer tank walls.
        </div>
      </div>
    ` : "";

    const optVal = (v) => (v === null || v === undefined || v === "" ? "" : v);
    const mot = s.motion || { mode: "linear", velocity: 0.5, startTime: 0, duration: 2, dirX: 1, dirY: 0, dirZ: 0, moveParticles: true };
    const mMode = mot.mode === "prescribed" && mot.wavePaddle ? "paddle" : (mot.mode || "linear").toLowerCase();
    const paddleField = (id, label, value, min = 0) =>
      `<label class="mini-field"><span>${label}</span><input id="${id}" type="number" step="any" min="${min}" required value="${Number(value)}"></label>`;
    const mTransMode = (mot.translationMode || "none").toLowerCase();
    const mRotMode = (mot.rotationMode || "none").toLowerCase();
    const mCenter = Array.isArray(mot.center) ? mot.center : [0, 0, 0];
    const mAxis = Array.isArray(mot.axis) ? mot.axis : [0, 0, 1];
    const mTVel = Array.isArray(mot.transVelocity) ? mot.transVelocity : [0.5, 0, 0];
    const mTAcc = Array.isArray(mot.transAcceleration) ? mot.transAcceleration : [0, 0, 0];
    const mTAmp = Array.isArray(mot.transAmplitude) ? mot.transAmplitude : [0.1, 0, 0];
    const motionHtml = s.type === "Moving" ? `
      <div class="sub-card">
        <div class="sub-card-title">Moving Body Control</div>
        <label class="ctrl-row"><span>Mode</span>
          <select id="shMMode">
            <option value="linear" ${mMode === "linear" ? "selected" : ""}>Linear (MotionDetails)</option>
            <option value="prescribed" ${mMode === "prescribed" ? "selected" : ""}>Prescribed (Trans + Rot)</option>
            <option value="paddle" ${mMode === "paddle" ? "selected" : ""}>Wave Paddle Generator</option>
          </select>
        </label>
        ${mMode === "paddle" ? `
          <div class="sub-card-title">Regular Piston Waves</div>
          <div class="grid-2">
            <label class="mini-field"><span>Wave Theory</span><select id="waveOrder">
              <option value="1">First Order</option><option value="2" ${mot.waveOrder === 2 ? "selected" : ""}>Second Order</option>
            </select></label>
            <label class="mini-field"><span>Piston Direction</span><select id="waveDirection">
              ${(is3D ? ["+X","-X","+Y","-Y"] : ["+X","-X"]).map(dir => `<option ${mot.waveDirection === dir ? "selected" : ""}>${dir}</option>`).join("")}
            </select></label>
            ${paddleField("waveHeight","Wave Height H (m)",mot.waveHeight ?? 0.06)}
            ${paddleField("wavePeriod","Period T (s)",mot.wavePeriod ?? 1.2)}
            ${paddleField("waveDepth","Water Depth h (m)",mot.waveDepth ?? 0.4)}
            ${paddleField("waveRamp","Ramp Each End (s)",mot.waveRamp ?? 0)}
            ${paddleField("waveStart","Start (s)",mot.startTime ?? 0)}
            ${paddleField("waveDuration","Duration (s)",mot.duration ?? state.spec.simulationTime)}
          </div>
          <div id="wavePreview" class="sub-card">Calculating Piston Motion…</div>
          <small>H is crest-to-trough. Check paddle clearance and verify the resulting waves with gauges.</small>
        ` : mMode !== "prescribed" ? `
          <div class="grid-3">
            <label class="mini-field"><span>Velocity v (m/s)</span><input id="shMVel" type="number" step="0.05" value="${mot.velocity ?? 0.5}" /></label>
            <label class="mini-field"><span>Start (s)</span><input id="shMStart" type="number" step="0.1" value="${mot.startTime ?? 0}" /></label>
            <label class="mini-field"><span>Duration (s)</span><input id="shMDur" type="number" step="0.1" value="${mot.duration ?? 2}" /></label>
          </div>
          <div class="${is3D ? "grid-3" : "grid-2"}">
            <label class="mini-field"><span>Dir X</span><input id="shMDx" type="number" step="0.1" value="${mot.dirX ?? 1}" /></label>
            <label class="mini-field"><span>Dir Y</span><input id="shMDy" type="number" step="0.1" value="${mot.dirY ?? 0}" /></label>
            ${is3D ? `<label class="mini-field"><span>Dir Z</span><input id="shMDz" type="number" step="0.1" value="${mot.dirZ ?? 0}" /></label>` : ""}
          </div>
          <label class="check-row"><input id="shMMove" type="checkbox" ${mot.moveParticles !== false ? "checked" : ""} /><span>Move Particles (Uncheck for Velocity-Only Lid)</span></label>
        ` : `
          <div class="grid-2">
            <label class="mini-field"><span>Start (s)</span><input id="shMStart" type="number" step="0.1" min="0" value="${mot.startTime ?? 0}" /></label>
            <label class="mini-field"><span>Duration (s)</span><input id="shMDur" type="number" step="0.1" min="0.001" value="${mot.duration ?? (Number(state.spec.simulationTime) || 2)}" /></label>
          </div>
          <div class="${is3D ? "grid-3" : "grid-2"}">
            <label class="mini-field"><span>Center X</span><input id="shMCx" type="number" step="0.05" value="${mCenter[0] ?? 0}" /></label>
            <label class="mini-field"><span>Center Y</span><input id="shMCy" type="number" step="0.05" value="${mCenter[1] ?? 0}" /></label>
            ${is3D ? `<label class="mini-field"><span>Center Z</span><input id="shMCz" type="number" step="0.05" value="${mCenter[2] ?? 0}" /></label>` : ""}
          </div>
          ${is3D ? `
          <div class="grid-3">
            <label class="mini-field"><span>Axis X</span><input id="shMAx" type="number" step="0.1" value="${mAxis[0] ?? 0}" /></label>
            <label class="mini-field"><span>Axis Y</span><input id="shMAy" type="number" step="0.1" value="${mAxis[1] ?? 0}" /></label>
            <label class="mini-field"><span>Axis Z</span><input id="shMAz" type="number" step="0.1" value="${mAxis[2] ?? 1}" /></label>
          </div>` : ""}
          <label class="ctrl-row"><span>Translation</span>
            <select id="shMTMode">
              <option value="none" ${mTransMode === "none" ? "selected" : ""}>None</option>
              <option value="linear" ${mTransMode === "linear" ? "selected" : ""}>Linear (vel / acc)</option>
              <option value="sinusoidal" ${mTransMode === "sinusoidal" ? "selected" : ""}>Sinusoidal</option>
            </select>
          </label>
          ${mTransMode === "linear" ? `
            <div class="${is3D ? "grid-3" : "grid-2"}">
              <label class="mini-field"><span>v<sub>x</sub> (m/s)</span><input id="shMTVx" type="number" step="0.05" value="${mTVel[0] ?? 0.5}" /></label>
              <label class="mini-field"><span>v<sub>y</sub> (m/s)</span><input id="shMTVy" type="number" step="0.05" value="${mTVel[1] ?? 0}" /></label>
              ${is3D ? `<label class="mini-field"><span>v<sub>z</sub> (m/s)</span><input id="shMTVz" type="number" step="0.05" value="${mTVel[2] ?? 0}" /></label>` : ""}
            </div>
            <div class="${is3D ? "grid-3" : "grid-2"}">
              <label class="mini-field"><span>a<sub>x</sub> (m/s²)</span><input id="shMTAx" type="number" step="0.05" value="${mTAcc[0] ?? 0}" /></label>
              <label class="mini-field"><span>a<sub>y</sub> (m/s²)</span><input id="shMTAy" type="number" step="0.05" value="${mTAcc[1] ?? 0}" /></label>
              ${is3D ? `<label class="mini-field"><span>a<sub>z</sub> (m/s²)</span><input id="shMTAz" type="number" step="0.05" value="${mTAcc[2] ?? 0}" /></label>` : ""}
            </div>
          ` : mTransMode === "sinusoidal" ? `
            <div class="${is3D ? "grid-3" : "grid-2"}">
              <label class="mini-field"><span>Amp X (m)</span><input id="shMTSAx" type="number" step="0.01" value="${mTAmp[0] ?? 0.1}" /></label>
              <label class="mini-field"><span>Amp Y (m)</span><input id="shMTSAy" type="number" step="0.01" value="${mTAmp[1] ?? 0}" /></label>
              ${is3D ? `<label class="mini-field"><span>Amp Z (m)</span><input id="shMTSAz" type="number" step="0.01" value="${mTAmp[2] ?? 0}" /></label>` : ""}
            </div>
            <div class="grid-2">
              <label class="mini-field"><span>Frequency f (Hz)</span><input id="shMTFreq" type="number" step="0.05" min="0" value="${mot.transFrequency ?? 0.5}" /></label>
              <label class="mini-field"><span>Phase φ (rad)</span><input id="shMTPhase" type="number" step="0.1" value="${mot.transPhase ?? 0}" /></label>
            </div>
          ` : ""}
          <label class="ctrl-row"><span>Rotation</span>
            <select id="shMRMode">
              <option value="none" ${mRotMode === "none" ? "selected" : ""}>None</option>
              <option value="linear" ${mRotMode === "linear" ? "selected" : ""}>Linear (ω / α)</option>
              <option value="sinusoidal" ${mRotMode === "sinusoidal" ? "selected" : ""}>Sinusoidal</option>
            </select>
          </label>
          ${mRotMode === "linear" ? `
            <div class="grid-2">
              <label class="mini-field"><span>ω (rad/s)</span><input id="shMROmega" type="number" step="0.1" value="${mot.rotOmega ?? 1.0}" /></label>
              <label class="mini-field"><span>α (rad/s²)</span><input id="shMRAlpha" type="number" step="0.1" value="${mot.rotAlpha ?? 0}" /></label>
            </div>
          ` : mRotMode === "sinusoidal" ? `
            <div class="grid-3">
              <label class="mini-field"><span>Amp (rad)</span><input id="shMRAmp" type="number" step="0.05" value="${mot.rotAmplitude ?? 0.3}" /></label>
              <label class="mini-field"><span>Frequency f (Hz)</span><input id="shMRFreq" type="number" step="0.05" min="0" value="${mot.rotFrequency ?? 0.5}" /></label>
              <label class="mini-field"><span>Phase φ (rad)</span><input id="shMRPhase" type="number" step="0.1" value="${mot.rotPhase ?? 0}" /></label>
            </div>
          ` : ""}
        `}
      </div>
    ` : "";

    const flt = s.floating || { relativeWeight: 0.7, pauseTime: 0 };
    const fCMode = (flt.constraintMode || "free").toLowerCase();
    const fInitV = Array.isArray(flt.initialVelocity) ? flt.initialVelocity : [null, null, null];
    const fCenter = Array.isArray(flt.center) ? flt.center : [null, null, null];
    const fInertia = Array.isArray(flt.inertia) ? flt.inertia : [flt.inertia ?? null, null, null];
    const fTLocks = Array.isArray(flt.translationLocks) ? flt.translationLocks : [false, false, false];
    const fRLocks = Array.isArray(flt.rotationLocks) ? flt.rotationLocks : [false, false, false];
    const fPVel = Array.isArray(flt.prescribedVelocity) ? flt.prescribedVelocity : [null, null, null];
    const fPOmega = Array.isArray(flt.prescribedOmega) ? flt.prescribedOmega : [null, null, null];
    const fHPt = Array.isArray(flt.hingePoint) ? flt.hingePoint : [0, 0, 0];
    const fHAx = Array.isArray(flt.hingeAxis) ? flt.hingeAxis : [0, 0, 1];
    const rotAxes = is3D ? ["Rx", "Ry", "Rz"] : ["Rz"];
    const transAxes = is3D ? ["X", "Y", "Z"] : ["X", "Y"];
    const floatHtml = s.type === "Floating" ? `
      <div class="sub-card">
        <div class="sub-card-title">FloatingDetails (Rigid Body)</div>
        <div class="grid-3">
          <label class="mini-field"><span>Density Ratio ρ/ρ₀</span><input id="shFRw" type="number" step="0.05" min="0.01" value="${flt.relativeWeight ?? 0.7}" /></label>
          <label class="mini-field"><span>Pause (s)</span><input id="shFPause" type="number" step="0.1" min="0" value="${flt.pauseTime ?? 0}" /></label>
          <label class="mini-field"><span>Interaction Mass</span><input id="shFIMass" type="number" step="any" min="0" placeholder="auto" value="${optVal(flt.interactionMass)}" /></label>
        </div>
        <div class="sub-card-title" style="margin-top:6px;">Initial Velocity (m/s, blank = 0)</div>
        <div class="${is3D ? "grid-3" : "grid-2"}">
          <label class="mini-field"><span>v<sub>x</sub></span><input id="shFVx" type="number" step="0.05" placeholder="0" value="${optVal(fInitV[0])}" /></label>
          <label class="mini-field"><span>v<sub>y</sub></span><input id="shFVy" type="number" step="0.05" placeholder="0" value="${optVal(fInitV[1])}" /></label>
          ${is3D ? `<label class="mini-field"><span>v<sub>z</sub></span><input id="shFVz" type="number" step="0.05" placeholder="0" value="${optVal(fInitV[2])}" /></label>` : ""}
        </div>
        <div class="sub-card-title" style="margin-top:6px;">Center of Mass Override (m, blank = auto)</div>
        <div class="${is3D ? "grid-3" : "grid-2"}">
          <label class="mini-field"><span>c<sub>x</sub></span><input id="shFCx" type="number" step="0.05" placeholder="auto" value="${optVal(fCenter[0])}" /></label>
          <label class="mini-field"><span>c<sub>y</sub></span><input id="shFCy" type="number" step="0.05" placeholder="auto" value="${optVal(fCenter[1])}" /></label>
          ${is3D ? `<label class="mini-field"><span>c<sub>z</sub></span><input id="shFCz" type="number" step="0.05" placeholder="auto" value="${optVal(fCenter[2])}" /></label>` : ""}
        </div>
        <div class="sub-card-title" style="margin-top:6px;">Inertia Override (blank = auto)</div>
        ${is3D ? `
        <div class="grid-3">
          <label class="mini-field"><span>I<sub>xx</sub></span><input id="shFIx" type="number" step="any" min="0" placeholder="auto" value="${optVal(fInertia[0])}" /></label>
          <label class="mini-field"><span>I<sub>yy</sub></span><input id="shFIy" type="number" step="any" min="0" placeholder="auto" value="${optVal(fInertia[1])}" /></label>
          <label class="mini-field"><span>I<sub>zz</sub></span><input id="shFIz" type="number" step="any" min="0" placeholder="auto" value="${optVal(fInertia[2])}" /></label>
        </div>` : `
        <label class="ctrl-row"><span>Inertia I</span><input id="shFI2d" type="number" step="any" min="0" placeholder="auto" value="${optVal(Array.isArray(flt.inertia) ? flt.inertia[0] : flt.inertia)}" /></label>`}
        <div class="sub-card-title" style="margin-top:6px;">DOF Constraints</div>
        <label class="ctrl-row"><span>Mode</span>
          <select id="shFCMode">
            <option value="free" ${fCMode === "free" ? "selected" : ""}>Free (all DOFs)</option>
            <option value="components" ${fCMode === "components" ? "selected" : ""}>Lock / Prescribe DOFs</option>
            <option value="hinge" ${fCMode === "hinge" ? "selected" : ""}>Hinge Pivot</option>
          </select>
        </label>
        ${fCMode === "components" ? `
          <div class="sub-card-title" style="margin-top:4px;">Translation DOFs</div>
          ${transAxes.map((ax, i) => `
            <div class="grid-2" style="align-items:center; margin-bottom:2px;">
              <label class="check-row"><input id="shFTLock${i}" type="checkbox" ${fTLocks[i] ? "checked" : ""} /><span>Lock ${ax}</span></label>
              <label class="mini-field"><span>Prescribed v<sub>${ax.toLowerCase()}</sub></span><input id="shFTVel${i}" type="number" step="0.05" placeholder="free" ${fTLocks[i] ? "disabled" : ""} value="${fTLocks[i] ? "" : optVal(fPVel[i])}" /></label>
            </div>
          `).join("")}
          <div class="sub-card-title" style="margin-top:4px;">Rotation DOFs</div>
          ${rotAxes.map((ax, i) => `
            <div class="grid-2" style="align-items:center; margin-bottom:2px;">
              <label class="check-row"><input id="shFRLock${i}" type="checkbox" ${fRLocks[i] ? "checked" : ""} /><span>Lock ${ax}</span></label>
              <label class="mini-field"><span>Prescribed ω<sub>${ax.toLowerCase()}</sub></span><input id="shFROm${i}" type="number" step="0.05" placeholder="free" ${fRLocks[i] ? "disabled" : ""} value="${fRLocks[i] ? "" : optVal(fPOmega[i])}" /></label>
            </div>
          `).join("")}
        ` : fCMode === "hinge" ? `
          <div class="${is3D ? "grid-3" : "grid-2"}">
            <label class="mini-field"><span>Pivot X</span><input id="shFHPx" type="number" step="0.05" value="${fHPt[0] ?? 0}" /></label>
            <label class="mini-field"><span>Pivot Y</span><input id="shFHPy" type="number" step="0.05" value="${fHPt[1] ?? 0}" /></label>
            ${is3D ? `<label class="mini-field"><span>Pivot Z</span><input id="shFHPz" type="number" step="0.05" value="${fHPt[2] ?? 0}" /></label>` : ""}
          </div>
          ${is3D ? `
          <div class="grid-3">
            <label class="mini-field"><span>Axis X</span><input id="shFHAx" type="number" step="0.1" value="${fHAx[0] ?? 0}" /></label>
            <label class="mini-field"><span>Axis Y</span><input id="shFHAy" type="number" step="0.1" value="${fHAx[1] ?? 0}" /></label>
            <label class="mini-field"><span>Axis Z</span><input id="shFHAz" type="number" step="0.1" value="${fHAx[2] ?? 1}" /></label>
          </div>` : ""}
          <label class="ctrl-row"><span>Hinge ω (rad/s)</span><input id="shFHVel" type="number" step="0.05" placeholder="free" value="${optVal(flt.hingeVelocity)}" /></label>
        ` : ""}
      </div>
    ` : "";

    body.innerHTML = `
      <div class="field-grid">
        <label class="ctrl-row"><span>Name</span><input id="shName" type="text" value="${escapeHtml(s.name)}" /></label>
        <div class="grid-2">
          <label class="mini-field"><span>Type</span>
            <select id="shType">
              <option value="Fixed" ${s.type === "Fixed" ? "selected" : ""}>Fixed</option>
              <option value="Fluid" ${s.type === "Fluid" ? "selected" : ""}>Fluid</option>
              <option value="Moving" ${s.type === "Moving" ? "selected" : ""}>Moving</option>
              <option value="Floating" ${s.type === "Floating" ? "selected" : ""}>Floating</option>
            </select>
          </label>
          <label class="mini-field"><span>Group Marker</span><input id="shGM" type="number" min="1" step="1" value="${s.groupMarker}" /></label>
        </div>
        <div class="grid-2">
          <label class="mini-field"><span>Sampling</span>
            <select id="shSamp" ${(is3D && s.kind !== "stl") ? "disabled" : ""}>
              <option value="lattice" ${(s.sampling !== "conforming" && s.sampling !== "packed") ? "selected" : ""}>lattice</option>
              ${s.kind === "stl"
                ? `<option value="packed" ${s.sampling === "packed" ? "selected" : ""}>packed (sample_solid)</option>`
                : `<option value="conforming" ${s.sampling === "conforming" ? "selected" : ""}>conforming (2D)</option>`}
            </select>
          </label>
          <label class="mini-field"><span>Offset (m)</span><input id="shOff" type="number" step="0.005" value="${s.offset ?? 0}" /></label>
        </div>
        <label class="check-row"><input id="shIncSurf" type="checkbox" ${s.includeSurface ? "checked" : ""} /><span>Include Surface Nodes</span></label>
        ${geomHtml}
        ${zHtml}
        ${mdbcHtml}
        ${hydroHtml}
        ${motionHtml}
        ${floatHtml}
        <div class="sub-card">
          <div class="sub-card-title">Geometry Operations</div>
          <div class="geom-ops-grid">
            ${s.kind !== "circle" ? `<button id="btnOpFilletAll" class="btn-mini" title="Round all corners with Fillet R (${state.filletRadius} m)">Fillet All</button>` : ""}
            ${s.kind !== "circle" ? `<button id="btnOpChamferAll" class="btn-mini" title="Bevel all corners by Chamfer D (${state.chamferDist} m)">Chamfer All</button>` : ""}
            <button id="btnOpDup" class="btn-mini" title="Duplicate shape (Ctrl+D)">Duplicate</button>
            <button id="btnOpRotCCW" class="btn-mini" title="Rotate +90° around center">Rotate +90°</button>
            <button id="btnOpMirrorX" class="btn-mini" title="Mirror horizontally">Mirror H</button>
            <button id="btnOpMirrorY" class="btn-mini" title="Mirror vertically">Mirror V</button>
            <button id="btnOpGrow" class="btn-mini" title="Offset outward by +Δx">Grow (+Δx)</button>
            <button id="btnOpShrink" class="btn-mini" title="Offset inward by −Δx">Shrink (−Δx)</button>
            ${s.kind !== "polygon" && s.kind !== "polyline" ? `<button id="btnOpToPoly" class="btn-mini" style="grid-column: span 2;" title="Convert to editable vertex polygon">Convert to Polygon</button>` : ""}
          </div>
          ${s.kind === "polygon" && Array.isArray(s.holes) && s.holes.length > 0 ? `
            <div class="sub-card-title" style="margin-top:6px;">Cut-Out Holes (${s.holes.length})</div>
            ${s.holes.map((h, hi) => `
              <div class="ctrl-row" style="margin-top:2px;">
                <span class="mono" style="font-size:10px;">Hole #${hi + 1} (${h.length} pts)</span>
                <button class="act-btn del" data-hdel="${hi}" title="Remove hole">✕</button>
              </div>
            `).join("")}
          ` : ""}
        </div>
      </div>
    `;

    bindGeometryFields(s, "sh");
    const bind = (id, fn, rebuildInspector = false) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("change", () => {
        pushUndo();
        fn(el);
        renderRegionsList();
        if (reconcileFormulas() || rebuildInspector) renderInspector();
        renderCanvas();
        scheduleDiscretize();
      });
    };

    bind("shName", (e) => {
      s.name = e.value = e.value.trim() || "Region";
      $("inspectorTitle").textContent = `Region: ${s.name}`;
    });
    bind("shType", (e) => {
      s.type = e.value;
      s.includeSurface = s.type !== "Fluid";
      s.hydrostatic = s.type === "Fluid" && Number(state.spec.constants.g) > 0;
      if (s.type === "Moving" && !s.motion) {
        s.motion = { velocity: 0.5, startTime: 0.0, duration: Number(state.spec.simulationTime) || 2.0, dirX: 1.0, dirY: 0.0, dirZ: 0.0, moveParticles: true };
      }
      if (s.type === "Floating" && !s.floating) {
        s.floating = { relativeWeight: 0.7, pauseTime: 0.0 };
      }
    }, true);
    bind("shGM", (e) => { s.groupMarker = Math.max(1, Math.round(Number(e.value) || 1)); });
    bind("shSamp", (e) => { s.sampling = e.value; });
    bind("shIncSurf", (e) => { s.includeSurface = e.checked; });
    bind("shNormalMode", (e) => { s.normalMode = e.value || "auto"; });

    bind("shCentered", (e) => {
      // Change the anchor without moving the rotated rectangle.
      const [a, , c] = shapePreviewRings(s)[0];
      s.centered = e.checked;
      s.x = s.centered ? (a[0] + c[0]) / 2 : a[0];
      s.y = s.centered ? (a[1] + c[1]) / 2 : a[1];
    }, true);

    bind("shSegs", (e) => { s.n = Math.max(8, Math.round(Number(e.value) || 48)); s.segments = s.n; });
    bind("shSides", (e) => { s.sides = Math.max(3, Math.round(Number(e.value) || 6)); });

    bind("shSide", (e) => { s.side = e.value; });
    bind("shClosed", (e) => {
      s.closed = e.checked;
      if (s.closed && s.side !== "outward" && s.side !== "inward" && s.side !== "left" && s.side !== "right") {
        s.side = "outward";
      }
    }, true);

    const btnFloor = $("btnAddMatchingFloor");
    if (btnFloor) {
      btnFloor.addEventListener("click", () => {
        pushUndo();
        const b = shapeAxisBounds(s);
        const thick = Number(s.thickness) || roundCoord(2 * (Number(state.spec.dx) || 0.04));
        const floor = makeNewShapeBase("rectangle", "Fixed");
        floor.name = `${s.name}_Floor`;
        floor.groupMarker = s.groupMarker || 1;
        floor.x = roundCoord(b.minX);
        floor.y = roundCoord(b.minY);
        floor.width = roundCoord(Math.max(0.05, b.maxX - b.minX));
        floor.height = roundCoord(Math.max(0.05, b.maxY - b.minY));
        floor.zMin = roundCoord((Number(s.zMin) || 0) - thick);
        floor.zMax = roundCoord(Number(s.zMin) || 0);
        state.spec.shapes.unshift(floor);
        state.selection = { kind: "shape", id: floor.id };
        refreshAfterGeometryEdit();
        showToast(`Added floor slab '${floor.name}' (z: ${floor.zMin}..${floor.zMax} m).`, "success");
      });
    }
    bind("shHydro", (e) => { s.hydrostatic = e.checked; });

    const parseOptNum = (v) => (v === "" || v === null || v === undefined ? null : (Number.isFinite(Number(v)) ? Number(v) : null));
    const ensureMot = () => { if (!s.motion) s.motion = { mode: "linear", velocity: 0.5, startTime: 0, duration: Number(state.spec.simulationTime) || 2, dirX: 1, dirY: 0, dirZ: 0, moveParticles: true }; return s.motion; };
    const ensureMotArr = (key, def) => { const m = ensureMot(); if (!Array.isArray(m[key])) m[key] = def.slice(); return m[key]; };
    bind("shStlPath", (e) => {
      s.path = e.value.trim();
      delete s.stlBounds;
      delete s.triangleCount;
      loadMeshPreview(s);
    }, true);
    bind("shStlClosed", (e) => { s.checkClosed = e.checked; });
    bind("shStlRx", (e) => { s.rx = Number(e.value) || 0; });
    bind("shStlRy", (e) => { s.ry = Number(e.value) || 0; });
    bind("shStlRz", (e) => { s.rz = Number(e.value) || 0; });
    bind("shStlLayers", (e) => { s.layers = e.value === "" ? null : Math.max(1, Math.round(Number(e.value))); });
    bind("shStlIters", (e) => { s.iterations = Math.max(0, Math.round(Number(e.value) || 0)); });
    const btnBrowseStlRow = $("btnBrowseStlRow");
    if (btnBrowseStlRow) {
      btnBrowseStlRow.addEventListener("click", () => {
        state.stlReplaceTargetId = s.id;
        $("inpStlFile").value = "";
        $("inpStlFile").click();
      });
    }

    bind("shMMode", (e) => {
      const m = ensureMot();
      m.wavePaddle = e.value === "paddle";
      m.mode = m.wavePaddle ? "prescribed" : e.value;
      if (m.wavePaddle && m.waveHeight == null) {
        const duration = Number(state.spec.simulationTime);
        Object.assign(m, { waveHeight:0.06, wavePeriod:1.2, waveDepth:0.4, waveOrder:1,
          waveDirection:"+X", startTime:0, duration, waveRamp:Math.min(1.2, duration/4) });
      }
    }, true);
    if (mMode === "paddle" && s.type === "Moving") {
      previewPaddle(mot);
      for (const id of ["waveOrder","waveDirection","waveHeight","wavePeriod","waveDepth","waveRamp","waveStart","waveDuration"]) {
        $(id).onchange = e => {
          const el = e.target;
          if (!el.reportValidity()) { el.value = el.defaultValue; return; }
          pushUndo();
          const key = id === "waveStart" ? "startTime" : id === "waveDuration" ? "duration" : id;
          mot[key] = id === "waveDirection" ? el.value : Number(el.value);
          if (el.tagName === "INPUT") el.defaultValue = el.value;
          previewPaddle(mot);
        };
      }
    }
    bind("shMVel", (e) => { ensureMot().velocity = Number(e.value) || 0; });
    bind("shMStart", (e) => { ensureMot().startTime = Math.max(0, Number(e.value) || 0); });
    bind("shMDur", (e) => { ensureMot().duration = Math.max(0, Number(e.value) || 0); });
    bind("shMDx", (e) => { ensureMot().dirX = Number(e.value) || 0; });
    bind("shMDy", (e) => { ensureMot().dirY = Number(e.value) || 0; });
    bind("shMDz", (e) => { ensureMot().dirZ = Number(e.value) || 0; });
    bind("shMMove", (e) => { ensureMot().moveParticles = e.checked; });
    bind("shMCx", (e) => { ensureMotArr("center", [0, 0, 0])[0] = Number(e.value) || 0; });
    bind("shMCy", (e) => { ensureMotArr("center", [0, 0, 0])[1] = Number(e.value) || 0; });
    bind("shMCz", (e) => { ensureMotArr("center", [0, 0, 0])[2] = Number(e.value) || 0; });
    bind("shMAx", (e) => { ensureMotArr("axis", [0, 0, 1])[0] = Number(e.value) || 0; });
    bind("shMAy", (e) => { ensureMotArr("axis", [0, 0, 1])[1] = Number(e.value) || 0; });
    bind("shMAz", (e) => { ensureMotArr("axis", [0, 0, 1])[2] = Number(e.value) || 0; });
    bind("shMTMode", (e) => { ensureMot().translationMode = e.value; }, true);
    bind("shMTVx", (e) => { ensureMotArr("transVelocity", [0.5, 0, 0])[0] = Number(e.value) || 0; });
    bind("shMTVy", (e) => { ensureMotArr("transVelocity", [0.5, 0, 0])[1] = Number(e.value) || 0; });
    bind("shMTVz", (e) => { ensureMotArr("transVelocity", [0.5, 0, 0])[2] = Number(e.value) || 0; });
    bind("shMTAx", (e) => { ensureMotArr("transAcceleration", [0, 0, 0])[0] = Number(e.value) || 0; });
    bind("shMTAy", (e) => { ensureMotArr("transAcceleration", [0, 0, 0])[1] = Number(e.value) || 0; });
    bind("shMTAz", (e) => { ensureMotArr("transAcceleration", [0, 0, 0])[2] = Number(e.value) || 0; });
    bind("shMTSAx", (e) => { ensureMotArr("transAmplitude", [0.1, 0, 0])[0] = Number(e.value) || 0; });
    bind("shMTSAy", (e) => { ensureMotArr("transAmplitude", [0.1, 0, 0])[1] = Number(e.value) || 0; });
    bind("shMTSAz", (e) => { ensureMotArr("transAmplitude", [0.1, 0, 0])[2] = Number(e.value) || 0; });
    bind("shMTFreq", (e) => { ensureMot().transFrequency = Math.max(0, Number(e.value) || 0); });
    bind("shMTPhase", (e) => { ensureMot().transPhase = Number(e.value) || 0; });
    bind("shMRMode", (e) => { ensureMot().rotationMode = e.value; }, true);
    bind("shMROmega", (e) => { ensureMot().rotOmega = Number(e.value) || 0; });
    bind("shMRAlpha", (e) => { ensureMot().rotAlpha = Number(e.value) || 0; });
    bind("shMRAmp", (e) => { ensureMot().rotAmplitude = Number(e.value) || 0; });
    bind("shMRFreq", (e) => { ensureMot().rotFrequency = Math.max(0, Number(e.value) || 0); });
    bind("shMRPhase", (e) => { ensureMot().rotPhase = Number(e.value) || 0; });

    const ensureFlt = () => { if (!s.floating) s.floating = { relativeWeight: 0.7, pauseTime: 0 }; return s.floating; };
    const ensureFltArr = (key, def) => { const f = ensureFlt(); if (!Array.isArray(f[key])) f[key] = def.slice(); return f[key]; };
    bind("shFRw", (e) => { ensureFlt().relativeWeight = Math.max(0.01, Number(e.value) || 0.7); });
    bind("shFPause", (e) => { ensureFlt().pauseTime = Math.max(0, Number(e.value) || 0); });
    bind("shFIMass", (e) => { ensureFlt().interactionMass = parseOptNum(e.value); });
    bind("shFVx", (e) => { ensureFltArr("initialVelocity", [null, null, null])[0] = parseOptNum(e.value); });
    bind("shFVy", (e) => { ensureFltArr("initialVelocity", [null, null, null])[1] = parseOptNum(e.value); });
    bind("shFVz", (e) => { ensureFltArr("initialVelocity", [null, null, null])[2] = parseOptNum(e.value); });
    bind("shFCx", (e) => { ensureFltArr("center", [null, null, null])[0] = parseOptNum(e.value); });
    bind("shFCy", (e) => { ensureFltArr("center", [null, null, null])[1] = parseOptNum(e.value); });
    bind("shFCz", (e) => { ensureFltArr("center", [null, null, null])[2] = parseOptNum(e.value); });
    bind("shFI2d", (e) => { ensureFlt().inertia = parseOptNum(e.value); });
    bind("shFIx", (e) => { ensureFltArr("inertia", [null, null, null])[0] = parseOptNum(e.value); });
    bind("shFIy", (e) => { ensureFltArr("inertia", [null, null, null])[1] = parseOptNum(e.value); });
    bind("shFIz", (e) => { ensureFltArr("inertia", [null, null, null])[2] = parseOptNum(e.value); });
    bind("shFCMode", (e) => { ensureFlt().constraintMode = e.value; }, true);
    for (let i = 0; i < (is3D ? 3 : 2); i++) {
      bind(`shFTLock${i}`, (e) => {
        ensureFltArr("translationLocks", [false, false, false])[i] = e.checked;
        if (e.checked) ensureFltArr("prescribedVelocity", [null, null, null])[i] = null;
      }, true);
      bind(`shFTVel${i}`, (e) => { ensureFltArr("prescribedVelocity", [null, null, null])[i] = parseOptNum(e.value); });
    }
    for (let i = 0; i < (is3D ? 3 : 1); i++) {
      bind(`shFRLock${i}`, (e) => {
        ensureFltArr("rotationLocks", [false, false, false])[i] = e.checked;
        if (e.checked) ensureFltArr("prescribedOmega", [null, null, null])[i] = null;
      }, true);
      bind(`shFROm${i}`, (e) => { ensureFltArr("prescribedOmega", [null, null, null])[i] = parseOptNum(e.value); });
    }
    bind("shFHPx", (e) => { ensureFltArr("hingePoint", [0, 0, 0])[0] = Number(e.value) || 0; });
    bind("shFHPy", (e) => { ensureFltArr("hingePoint", [0, 0, 0])[1] = Number(e.value) || 0; });
    bind("shFHPz", (e) => { ensureFltArr("hingePoint", [0, 0, 0])[2] = Number(e.value) || 0; });
    bind("shFHAx", (e) => { ensureFltArr("hingeAxis", [0, 0, 1])[0] = Number(e.value) || 0; });
    bind("shFHAy", (e) => { ensureFltArr("hingeAxis", [0, 0, 1])[1] = Number(e.value) || 0; });
    bind("shFHAz", (e) => { ensureFltArr("hingeAxis", [0, 0, 1])[2] = Number(e.value) || 0; });
    bind("shFHVel", (e) => { ensureFlt().hingeVelocity = parseOptNum(e.value); });

    // Geometry Operations bindings
    const opClick = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
    opClick("btnOpFilletAll", () => {
      pushUndo();
      applyCornerOpToShape(s, "all", "fillet");
      refreshAfterGeometryEdit();
    });
    opClick("btnOpChamferAll", () => {
      pushUndo();
      applyCornerOpToShape(s, "all", "chamfer");
      refreshAfterGeometryEdit();
    });
    opClick("btnOpDup", () => duplicateShape(s));
    opClick("btnOpRotCCW", () => rotateShape(s, 90));
    opClick("btnOpMirrorX", () => mirrorShape(s, "x"));
    opClick("btnOpMirrorY", () => mirrorShape(s, "y"));
    opClick("btnOpGrow", () => offsetShape(s, Number(state.spec.dx) || 0.02));
    opClick("btnOpShrink", () => offsetShape(s, -(Number(state.spec.dx) || 0.02)));
    opClick("btnOpToPoly", () => {
      pushUndo();
      convertShapeToPolygon(s);
      refreshAfterGeometryEdit();
    });
    body.querySelectorAll("[data-hdel]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const hi = Number(btn.dataset.hdel);
        if (Array.isArray(s.holes) && hi >= 0 && hi < s.holes.length) {
          pushUndo();
          s.holes.splice(hi, 1);
          refreshAfterGeometryEdit();
        }
      });
    });

    // Vertex table handlers
    const vt = $("vertexTable");
    if (vt) {
      const arr = s.kind === "polygon" ? s.vertices : s.points;
      vt.querySelectorAll("input[data-vidx]").forEach((inp) => {
        const list = s.kind === "polygon" ? "vertices" : "points";
        bindFormula(inp, s, [list, inp.dataset.vidx, inp.dataset.axis].join("."));
      });
      vt.querySelectorAll("button[data-vdel]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const vi = Number(btn.dataset.vdel);
          const minPts = s.kind === "polygon" ? 3 : 2;
          if (arr.length <= minPts) return;
          pushUndo();
          GeometryParameters.shiftVertices(s, vi, -1);
          arr.splice(vi, 1);
          refreshAfterGeometryEdit();
        });
      });
    }
    const addV = $("btnAddVert");
    if (addV) {
      addV.addEventListener("click", () => {
        pushUndo();
        const arr = s.kind === "polygon" ? s.vertices : s.points;
        const last = arr[arr.length - 1] || [0, 0];
        const first = arr[0] || [0.5, 0];
        const nx = s.kind === "polygon" ? roundCoord(0.5 * (last[0] + first[0])) : roundCoord(last[0] + 0.2);
        const ny = s.kind === "polygon" ? roundCoord(0.5 * (last[1] + first[1])) : roundCoord(last[1]);
        arr.push([nx, ny]);
        renderInspector();
        renderCanvas();
        scheduleDiscretize();
      });
    }
  }

  function renderProbeList() {
    const container = $("probeList");
    container.innerHTML = "";
    if (!state.spec.probes.length) {
      container.innerHTML = `<div class="inspector-empty">No probes placed. Select Probe tool (M) and click on the grid, or click + Add Probe.</div>`;
      return;
    }
    const is3D = Number(state.spec.dimensions) === 3;
    state.spec.probes.forEach((pr, idx) => {
      const isSel = state.selection && state.selection.kind === "probe" && state.selection.id === pr.id;
      const card = document.createElement("div");
      card.className = `probe-card${isSel ? " selected" : ""}`;
      card.innerHTML = `
        <div class="probe-card-top">
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="probe-badge">${pr.probeType.replace("_", " ")}</span>
            <strong class="mono">${escapeHtml(pr.name)}</strong>
          </div>
          <button class="act-btn del" data-pdel="${idx}" title="Delete probe">✕</button>
        </div>
        <div class="mono muted" style="font-size:10.5px;">
          (${Number(pr.x).toFixed(3)}, ${Number(pr.y).toFixed(3)}${is3D ? `, ${Number(pr.z ?? 0).toFixed(3)}` : ""}) m${pr.radius ? ` · r=${pr.radius} m` : ""}
        </div>
      `;
      card.addEventListener("click", (ev) => {
        if (ev.target.closest("button[data-pdel]")) {
          ev.stopPropagation();
          pushUndo();
          state.spec.probes.splice(idx, 1);
          showFormulaCount();
          if (state.selection && state.selection.id === pr.id) state.selection = null;
          renderProbeList();
          renderInspector();
          renderCanvas();
          return;
        }
        state.selection = { kind: "probe", id: pr.id };
        renderRegionsList();
        renderProbeList();
        renderInspector();
        renderCanvas();
      });
      container.appendChild(card);
    });
  }

  // ---------------------------------------------------------------------------
  // Right Sidebar Sync (Spec <-> Controls)
  // ---------------------------------------------------------------------------
  const periodicAxes = ["x", "y", "z"];

  const inletDefaults = {
    inX: 0, inY: 0.11, inZ: 0.11, inAngle: 0, inTilt: 0, inSpan: 0.18, inWidth: 0.16,
    outX: 1, outY: 0.11, outZ: 0.11, outAngle: 0, outTilt: 0, outSpan: 0.18, outWidth: 0.16, outSpeed: 0.5,
    hubX: 0.8, hubY: 0.3, hubZ: 0.32, armRadius: 0.12, rpm: 60,
    diameter: 0.08, nozzles: 2, elevation: 45, phase: 0,
    left: 0, right: 1, velocity: 0.5, inletLayers: 6, outletLayers: 8,
    level: 0.2, firstHeight: 0.02, yMin: 0.02, yMax: 0.18,
    nozzleMin: 0.42, nozzleMax: 0.58, height: 0.5, outletHeight: 0.16, outletPressure: 0,
  };

  function spraySummary(sp) {
    const f = sp.inlet;
    const r = f.diameter / (2 * sp.dx);
    if (!Number.isInteger(f.nozzles) || f.nozzles < 1 || !(f.velocity > 0) || !(r >= 0.5)) {
      return "Enter a positive speed, an integer nozzle count and a diameter of at least dx.";
    }
    if (f.nozzles > 1 && 2 * f.armRadius * Math.sin(Math.PI / f.nozzles) < f.diameter) {
      return "Nozzles overlap. Increase the arm radius or reduce the nozzle diameter or count.";
    }
    if (r > 46341) return "Spray exceeds the particle index range.";
    // Count the same disk lattice as spray_offsets, one chord at a time.
    const n = Math.floor(r + 1e-10);
    let points = 0;
    for (let u = -n; u <= n; u++) {
      points += 1 + 2 * Math.floor(Math.sqrt((r + 1e-10) ** 2 - u * u));
    }
    const layers = 1 + Math.ceil(sp.simulationTime * f.velocity / sp.dx);
    const total = points * f.nozzles * layers;
    return `${points} points per nozzle per layer. About ${total.toLocaleString()} extra particles including reserve. No outlet.`;
  }

  let portAction = null;
  function portIntervals(span,dx) {
    // Match Julia's round-to-nearest, ties-to-even lattice sizing.
    const n = span/dx, lower = Math.floor(n);
    return n-lower === 0.5 && lower%2 === 0 ? lower : Math.round(n);
  }

  function portSummary(sp, isIsph) {
    const f = sp.inlet, dx = sp.dx;
    const dims = Number(sp.dimensions);
    const counts = [];
    const lines = ["in","out"].map(side => {
      const {normal} = portGeometry(f,side);
      const count = (1+portIntervals(f[side+"Span"],dx)) * (dims === 3 ? 1+portIntervals(f[side+"Width"],dx) : 1);
      counts.push(count);
      const speed = side === "in" ? f.velocity : f.outSpeed;
      const v = normal.slice(0,dims).map(v => Number((v*speed).toFixed(4))).join(", ");
      const label = side === "out" && isIsph ? "pressure outlet" : "(" + v + ") m/s";
      return side.toUpperCase()+" · "+count+" per layer · "+label;
    });
    if (!isIsph && Math.abs(counts[0]*f.velocity - counts[1]*f.outSpeed) > 1e-6)
      lines.push("Unequal nominal flow rates. The fluid level may change.");
    return lines.join("\n");
  }

  function setPortAction(action) {
    portAction = action;
    $("portHint").textContent = action
      ? (action.aim ? "Click toward the flow in X-Y." : "Click the center in X-Y, X-Z or Y-Z.") + " Esc cancels."
      : "Blue IN points into the fluid. Orange OUT points away. Dashed lines mark buffer layers.";
  }
  function initPortFields() {
    $("reversePorts").onclick = () => {
      const f = state.spec.inlet;
      pushUndo();
      for (const key of ["X","Y","Z","Span","Width","Angle","Tilt"]) {
        [f["in"+key],f["out"+key]] = [f["out"+key],f["in"+key]];
      }
      for (const side of ["in","out"]) {
        const angle = f[side+"Angle"] % 360;
        f[side+"Angle"] = angle > 0 ? angle-180 : angle+180;
        f[side+"Tilt"] = -f[side+"Tilt"];
      }
      if ($("selSolver").value !== "ISPHTimeStepping") [f.velocity,f.outSpeed] = [f.outSpeed,f.velocity];
      syncAllUIFromSpec();
      renderCanvas();
    };
    for (const side of ["in","out"]) {
      $("place_"+side).onclick = () => {
        if (state.viewMode === "3d") setViewMode("split");
        setPortAction({side, aim: false});
      };
      $("aim_"+side).onclick = () => {
        if (!["xy","split"].includes(state.viewMode)) setViewMode("xy");
        setPortAction({side, aim: true});
      };
    }
  }

  function placePort(pane,pos) {
    const {side,aim} = portAction;
    if (pane.kind === "3d" || (aim && pane.kind !== "xy")) return;
    const f = state.spec.inlet;
    const xy = pane.kind === "xy";
    const p = xy ? screenToWorld(pos.x,pos.y) : elevScreenToWorld(pane,pane.kind[0],pos.x,pos.y);
    if (aim) {
      const dx = p.x-f[side+"X"], dy = p.y-f[side+"Y"];
      if (Math.hypot(dx,dy) < 1e-10) return;
      pushUndo();
      f[side+"Angle"] = roundCoord(Math.atan2(dy,dx)*180/Math.PI);
    } else {
      const q = xy ? snapWorld(p.x,p.y) : snapWorld(p.h,p.z);
      pushUndo();
      f[side+pane.kind[0].toUpperCase()] = q.x;
      f[side+pane.kind[1].toUpperCase()] = q.y;
    }
    syncAllUIFromSpec();
    renderCanvas();
  }

  function syncInlet(sp, isIsph) {
    const cfg = sp.inlet || { mode: "off" };
    const jet = cfg.mode === "jet";
    const is3D = Number(sp.dimensions) === 3;
    $("selInlet").value = cfg.mode;
    $("inletJetOption").disabled = is3D;
    const spinning = cfg.mode === "spinning";
    const ports = cfg.mode === "ports";
    setPortAction(null);
    $("portFields").classList.toggle("hidden", !ports);
    if (ports) {
      $("portSummary").style.whiteSpace = "pre-line";
      $("portSummary").textContent = portSummary(sp,isIsph);
    }
    for (const side of ["in","out"]) for (const field of ["Z","Tilt","Width"])
      $("inlet_"+side+field).closest("label").classList.toggle("hidden", !is3D);
    $("inlet_outSpeed").closest("label").classList.toggle("hidden", isIsph);
    $("inlet_firstHeight").closest("label").classList.toggle("hidden", ports);
    $("inletLabel_velocity").textContent = ports ? "Inlet speed (m/s)" : "Speed (m/s)";
    $("inletSpinOption").disabled = !is3D || isIsph;
    $("inletSpin").classList.toggle("hidden", !spinning);
    for (const id of ["inletLeftRow", "inletRightRow"]) $(id).classList.toggle("hidden", spinning || ports);
    $("inletLayersRow").classList.toggle("hidden", spinning);
    $("inletFields").classList.toggle("hidden", cfg.mode === "off");
    $("inletChannel").classList.toggle("hidden", jet || spinning);
    $("inletJet").classList.toggle("hidden", !jet);
    $("inletWidth").classList.toggle("hidden", !is3D || ports);
    $("inletPressureRow").classList.toggle("hidden", !isIsph || spinning);
    $("inletLabel_left").textContent = jet ? "Left outlet X (m)" : "Inlet X (m)";
    $("inletLabel_right").textContent = jet ? "Right outlet X (m)" : "Outlet X (m)";
    $("inletLabel_inletLayers").textContent = jet ? "Buffer layers" : "Inlet layers";
    for (const key of Object.keys(inletDefaults)) $("inlet_" + key).value = cfg[key] ?? "";
    $("inletHydrostatic").checked = !!cfg.hydrostatic;
    $("inletHelp").textContent = ports
      ? "Angles turn from +X toward +Y. Elevation points toward +Z. Span and width measure outer particle centers, rounded to dx. Keep buffers clear. Use NoShifting. " +
        (isIsph ? "ISPH extrapolates outlet velocity and sets outlet pressure." : "WCSPH requires NoMDBC and positive speeds.")
      : spinning
      ? "3D WCSPH, NoMDBC, NoShifting. Start dry or use one fluid marker. RPM spins about +Z, negative reverses. Phase starts from +X. Elevation is above horizontal. " + spraySummary(sp)
      : jet
      ? "Use fluid marker 1 and wall markers above 5. Nozzle width must be a multiple of dx. WCSPH requires SimpleMDBC or UpdatedMDBC."
      : "Place fluid strictly between the X planes, using a single fluid marker. Heights are Y in 2D and Z in 3D. WCSPH requires NoMDBC.";
  }

  function syncPeriodicity(sp) {
    const cfg = sp.periodicity;
    const mode = cfg?.mode || "off";
    const is3D = Number(sp.dimensions) === 3;
    $("selPeriodic").value = mode;
    $("periodicZOption").disabled = !is3D;
    for (const axis of periodicAxes) {
      const visible = mode !== "off" && (axis !== "z" || is3D);
      const bounds = mode === "box" || axis === mode;
      $("periodicBounds" + axis).classList.toggle("hidden", !visible || !bounds);
      $("periodicOffset" + axis).classList.toggle("hidden", !visible || bounds);
      $("periodicMin" + axis).value = cfg?.[axis]?.min ?? "";
      $("periodicMax" + axis).value = cfg?.[axis]?.max ?? "";
      $("periodicShift" + axis).value = cfg?.[axis]?.shift ?? 0;
    }
    const hint = $("periodicHint");
    hint.classList.toggle("hidden", mode === "off");
    hint.textContent = sp.gpu?.dualGPU ? "Disable Dual-GPU mode to use periodic boundaries."
      : mode === "box" ? "Wrap on every axis. WCSPH requires NoMDBC. Each span must exceed twice the support radius."
      : "Crossing max wraps to min and adds the shift. Crossing min reverses it. Keep fixed particles inside [min, max).";
  }

  function syncAllUIFromSpec() {
    if (settingsTab === "joints") renderJoints();
    if (settingsTab === "scene") renderWorkspace();
    if (state.tool === "guide") refreshGuideList();
    const sp = state.spec;
    for (const s of sp.shapes) if (s.kind === "stl") loadMeshPreview(s);
    $("inpSimName").value = sp.simulationName || "CustomCase";
    if ($("inpCaseNotes")) {
      $("inpCaseNotes").value = sp.notes || "";
      const card = $("caseNoteCard");
      const badge = $("caseNoteBadge");
      const cat = sp.noteCategory || "custom";
      card.classList.toggle("is-validation", cat === "validation");
      card.classList.toggle("is-custom", cat !== "validation" && cat !== "starter");
      badge.textContent = cat === "validation" ? "SPHERIC Validation" : (cat === "starter" ? "Starter Preset" : "Custom Case");
    }
    $("selDimensions").value = String(sp.dimensions || 2);
    $("selFloatType").value = sp.floatType || "Float32";
    $("inpDx").value = sp.dx;
    displayParameters();
    $("inpSimTime").value = sp.simulationTime;
    $("inpOutTimes").value = sp.outputTimes;
    $("inpSaveLoc").value = sp.saveLocation || "";

    const is3D = Number(sp.dimensions) === 3;
    $("panel3DTools").classList.toggle("hidden", !is3D);
    $("viewModeBar").classList.toggle("hidden", !is3D);
    if (!is3D && state.viewMode !== "xy") {
      state.viewMode = "xy";
    }
    document.querySelectorAll("#viewModeBar .view-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === state.viewMode);
    });
    $("orbitPresetBar").classList.toggle("hidden", !(is3D && (state.viewMode === "3d" || state.viewMode === "split")));
    updateDimModePill();

    // Physics
    const c = sp.constants || {};
    $("inpRho0").value = c.rho0 ?? 1000;
    $("densityReference").value = sp.densityReference ?? "highest";
    $("maxInitialDensity").value = sp.maxInitialDensity ?? "";
    $("maxInitialDensity").min = c.rho0 ?? 1000;
    const ifield = sp.initialField || {};
    const ifMode = ifield.mode || "none";
    if ($("selInitialField")) {
      $("selInitialField").value = ifMode;
      $("inpIfieldU0").value = ifield.U0 ?? 1.0;
      $("inpIfieldL").value = ifield.L ?? 1.0;
      $("inpIfieldRe").value = ifield.Re ?? 100.0;
      $("inpIfieldMa").value = ifield.Ma ?? 0.1;
      $("chkIfieldWC").checked = !!ifield.weaklyCompressible;
      $("inpIfieldVx").value = ifield.vx ?? 0.0;
      $("inpIfieldVy").value = ifield.vy ?? 0.0;
      $("inpIfieldVz").value = ifield.vz ?? 0.0;
      $("inpIfieldCx").value = ifield.cx ?? 0.5;
      $("inpIfieldCy").value = ifield.cy ?? 0.5;
      $("inpIfieldRadius").value = ifield.radius ?? 0.25;
      $("ifieldTGParams").style.display = (ifMode === "taylor_green" || ifMode === "shear_flow" || ifMode === "vortex") ? "" : "none";
      $("ifieldUniformParams").style.display = ifMode === "uniform_velocity" ? "" : "none";
      $("ifieldVortexParams").style.display = ifMode === "vortex" ? "" : "none";
    }
    $("inpG").value = c.g ?? 9.81;
    $("inpC0").value = c.c0 ?? 35;
    $("inpGamma").value = c.gamma ?? 7;
    $("inpCFL").value = c.CFL ?? 0.2;
    $("inpDeltaPhi").value = c.deltaPhi ?? 0.1;
    $("inpBgPressure").value = c.backgroundPressure ?? 0;

    const k = sp.kernel || {};
    $("selKernel").value = k.type || "WendlandC2";
    $("selHMode").value = k.hMode || "factor";
    $("inpHFactor").value = k.hFactor ?? 1.3;
    $("inpHExplicit").value = k.h ?? (1.3 * Math.sqrt(sp.dimensions || 2) * (sp.dx || 0.02)).toFixed(4);
    updateKernelFieldsVisibility();

    $("selBoundaryMode").value = sp.boundaryMode || "NoMDBC";
    syncPeriodicity(sp);

    const v = sp.viscosity || {};
    $("selViscosity").value = v.type || "ArtificialViscosity";
    $("inpViscAlpha").value = v.alpha ?? 0.02;
    $("inpViscBF").value = v.boundaryFactor ?? 1.0;
    $("selViscNu0Mode").value = v.nu0Mode || "nu0";
    $("inpViscNu0").value = v.nu0 ?? 1e-6;
    if ($("inpViscRiemann")) $("inpViscRiemann").value = v.riemannDissipation ?? v.riemann_dissipation ?? 0.0;
    $("inpViscRe").value = v.reynolds ?? 100;
    $("inpViscCharVel").value = v.characteristicVelocity ?? 1.0;
    $("inpViscCharLen").value = v.characteristicLength ?? 1.0;
    $("inpViscSmag").value = v.smagorinsky ?? 0.12;
    if ($("inpViscBlin")) $("inpViscBlin").value = v.blin ?? 0.0066;
    updateViscosityFieldsVisibility();

    $("selDensityDiff").value = (sp.densityDiffusion && sp.densityDiffusion.type) || "LinearDensityDiffusion";
    $("selShifting").value = sp.shiftingMode || "NoShifting";
    const dc = sp.divergenceCleaning || {};
    const dcEnabled = Boolean(dc.enabled);
    if ($("chkDivClean")) {
      $("chkDivClean").checked = dcEnabled;
      $("divCleanFields").classList.toggle("hidden", !dcEnabled);
      $("inpDivCleanKappa").value = dc.kappa ?? 20.0;
      $("inpDivCleanCourant").value = dc.courant ?? 0.2;
      $("selDivCleanGrad").value = dc.gradient || "symmetric";
    }
    const cp = sp.conservativePressure || {};
    const cpEnabled = Boolean(cp.enabled);
    if ($("chkConsPress")) {
      $("chkConsPress").checked = cpEnabled;
      $("consPressFields").classList.toggle("hidden", !cpEnabled);
      if ($("selConsPressDomain")) {
        const fsDom = cp.freeSurface ?? cp.free_surface;
        $("selConsPressDomain").value = fsDom === true ? "true" : fsDom === false ? "false" : (String(fsDom ?? "auto"));
      }
      if ($("selConsPressShift")) {
        const sm = cp.shifting === false || cp.shifting === "off" ? "off" : (cp.shiftingMode ?? cp.shifting_mode ?? "conservative_ale");
        $("selConsPressShift").value = sm;
      }
      $("inpConsPressIters").value = cp.iterations ?? 2;
      if ($("inpConsPressEvery")) $("inpConsPressEvery").value = cp.solveEvery ?? cp.solve_every ?? 2;
      const fsThr = cp.freeSurfaceThreshold ?? cp.free_surface_threshold;
      $("inpConsPressFs").value = (fsThr == null || fsThr === "") ? "" : fsThr;
      $("inpConsPressBeta").value = cp.maxCorrectionRatio ?? cp.max_correction_ratio ?? 0.5;
      $("inpConsPressBulk").value = cp.bulkViscosity ?? cp.bulk_viscosity ?? 0.15;
      if ($("inpConsPressCVisc")) $("inpConsPressCVisc").value = cp.conservativeViscosity ?? cp.conservative_viscosity ?? 0.0;
      if ($("chkConsPressSalih")) $("chkConsPressSalih").checked = Boolean(cp.salihConsistentOperators ?? cp.salih_consistent_operators ?? true);
      $("chkConsPressDensity").checked = Boolean(cp.applyToDensity ?? cp.apply_to_density ?? false);
    }
    const stepping = sp.timeStepping?.type || sp.timeStepping || "SymplecticTimeStepping";
    const isIsph = stepping === "ISPHTimeStepping";
    syncInlet(sp, isIsph);
    $("selSolver").value = isIsph ? stepping : "WCSPH";
    $("selTimeStepping").value = isIsph ? (sp.wcsphTimeStepping || "SymplecticTimeStepping") : stepping;

    const isph = sp.isph || defaultIsphSpec();
    $("selIsphBoundaryBC").value = isph.boundary_pressure_bc ?? isph.boundaryPressureBC ?? isph.boundaryPressureBc ?? "neumann";
    $("selIsphPressureGrad").value = isph.pressure_gradient ?? isph.pressureGradient ?? "symmetric";
    $("inpIsphRtol").value = isph.rtol ?? 1e-3;
    $("inpIsphMaxiter").value = isph.maxiter ?? isph.maxIter ?? 150;
    const fsChecked = Boolean(isph.free_surface ?? isph.freeSurface ?? false);
    $("chkIsphFreeSurface").checked = fsChecked;
    $("selIsphFsDetection").value = isph.free_surface_detection ?? isph.freeSurfaceDetection ?? "kernel_sum";
    $("inpIsphFsThreshold").value = isph.free_surface_threshold ?? isph.freeSurfaceThreshold ?? 0.75;
    $("inpIsphFsLambdaLow").value = isph.free_surface_lambda_low ?? isph.freeSurfaceLambdaLow ?? 0.20;
    $("inpIsphFsLambdaHigh").value = isph.free_surface_lambda_high ?? isph.freeSurfaceLambdaHigh ?? 0.75;
    $("chkIsphDensityInvariant").checked = Boolean(isph.density_invariant ?? isph.densityInvariant ?? fsChecked);
    $("inpIsphDensityRelax").value = isph.density_relaxation ?? isph.densityRelaxation ?? 0.01;
    $("chkIsphKernelGradRenorm").checked = Boolean(isph.kernel_gradient_renormalization ?? isph.kernelGradientRenormalization ?? false);
    $("inpIsphRenormMinEig").value = isph.renormalization_min_eigenvalue ?? isph.renormalizationMinEigenvalue ?? 0.25;
    $("inpIsphShiftStrength").value = isph.shifting_strength ?? isph.shiftingStrength ?? 0.5;
    $("inpIsphMaxShift").value = isph.max_shift_fraction ?? isph.maxShiftFraction ?? 0.05;
    $("selIsphPreconditioner").value = isph.preconditioner ?? "auto";
    $("inpIsphCheckEvery").value = isph.pcg_check_every ?? isph.pcgCheckEvery ?? 8;
    if ($("chkIsphIncremental")) $("chkIsphIncremental").checked = Boolean(isph.pressure_incremental ?? isph.pressureIncremental ?? true);
    if ($("inpIsphIncWeight")) $("inpIsphIncWeight").value = isph.incremental_pressure_weight ?? isph.incrementalPressureWeight ?? 0.5;
    if ($("selIsphWarmStart")) $("selIsphWarmStart").value = isph.pressure_warm_start ?? isph.pressureWarmStart ?? "extrapolate";
    if ($("chkIsphTrapezoidal")) $("chkIsphTrapezoidal").checked = Boolean(isph.trapezoidal_predictor ?? isph.trapezoidalPredictor ?? true);
    if ($("chkIsphAb2")) $("chkIsphAb2").checked = Boolean(isph.predictor_ab2 ?? isph.predictorAb2 ?? false);
    if ($("chkIsphMixedPrecision")) $("chkIsphMixedPrecision").checked = Boolean(isph.mixed_precision ?? isph.mixedPrecision ?? false);
    if ($("chkIsphImplicitVisc")) $("chkIsphImplicitVisc").checked = Boolean(isph.implicit_viscous ?? isph.implicitViscous ?? false);
    if ($("inpIsphImplTheta")) $("inpIsphImplTheta").value = isph.implicit_viscous_theta ?? isph.implicitViscousTheta ?? 0.5;
    if ($("inpIsphImplIters")) $("inpIsphImplIters").value = isph.implicit_viscous_iters ?? isph.implicitViscousIters ?? 4;
    if ($("inpIsphCflConv")) $("inpIsphCflConv").value = isph.cfl_convective ?? isph.cflConvective ?? 0.1;
    if ($("inpIsphCflVisc")) $("inpIsphCflVisc").value = isph.cfl_viscous ?? isph.cflViscous ?? 0.125;
    if ($("inpIsphCflForce")) $("inpIsphCflForce").value = isph.cfl_force ?? isph.cflForce ?? 0.25;
    const fdt = isph.fixed_dt ?? isph.fixedDt;
    if ($("inpIsphFixedDt")) $("inpIsphFixedDt").value = (fdt == null || fdt === "") ? "" : fdt;
    const mdt = isph.max_dt ?? isph.maxDt;
    if ($("inpIsphMaxDt")) $("inpIsphMaxDt").value = (mdt == null || mdt === "" || !Number.isFinite(Number(mdt))) ? "" : mdt;
    updateTimeSteppingFieldsVisibility();

    // GPU
    const g = sp.gpu || {};
    $("chkDualGPU").checked = !!g.dualGPU;
    $("inpCellSub").value = g.cellSubdivision ?? 1;
    $("inpXCellSub").value = g.xCellSubdivision ?? 4;
    $("inpRebuildSkin").value = g.rebuildSkin ?? 0;
    $("chkUseGraph").checked = g.useGraph !== false;
    $("chkDoublePos").checked = Boolean(g.doublePosition);
    $("chkOriginShift").checked = g.originShift !== false;
    $("chkTIC").checked = Boolean(g.tensileInstabilityControl);
    $("chkBoundaryForces").checked = Boolean(g.boundaryForces);
    $("inpTsDiagEvery").value = Math.max(0, Math.round(Number(g.timestepDiagnosticsEvery) || 0));
    $("chkSingleVtk").checked = g.exportSingleVTKHDF !== false;
    $("chkExportGrid").checked = Boolean(g.exportGridCells);

    const activeVars = new Set(g.outputVariables || ["Velocity", "Pressure", "Density", "Type", "GroupMarker"]);
    $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
      cb.checked = activeVars.has(cb.value);
    });
    updateOutputVariablesUI();

    updateDxStepTooltips();
    updateSnapStatus();
    for (const row of document.querySelectorAll(".sweep-row")) refreshSweepFields(row);
    updateSweepCount();
    renderRegionsList();
    renderProbeList();
    renderInspector();
  }

  const MIN_DX = 1e-6;

  function computeAnchoredDx(anchor, steps) {
    const raw = anchor.baseDx * Math.pow(2, -steps / anchor.dim);
    if (steps === 0) return anchor.baseDx;
    if (steps % anchor.dim === 0) {
      return Number(raw.toPrecision(8));
    }
    return Number(raw.toPrecision(5));
  }

  function updateDxStepTooltips() {
    const is3D = Number(state.spec.dimensions) === 3;
    const dimTag = is3D ? "3D" : "2D";
    const coarserTitle = `Half particle count in ${dimTag} (coarser: Δx × ${is3D ? "∛2 ≈ ×1.260" : "√2 ≈ ×1.414"})`;
    const finerTitle = `Double particle count in ${dimTag} (finer: Δx ÷ ${is3D ? "∛2 ≈ ×0.794" : "√2 ≈ ×0.707"})`;
    for (const id of ["btnDxCoarser", "btnResHalf"]) {
      const el = $(id);
      if (el) el.title = coarserTitle;
    }
    for (const id of ["btnDxFiner", "btnResDouble"]) {
      const el = $(id);
      if (el) el.title = finerTitle;
    }
  }

  function scaleParticleResolution(deltaSteps) {
    const inpVal = Number($("inpDx").value);
    const specDx = Number(state.spec.dx);
    const currentDx = (Number.isFinite(inpVal) && inpVal > 0)
      ? inpVal
      : (Number.isFinite(specDx) && specDx > 0 ? specDx : 0.02);
    const dim = Number(state.spec.dimensions) === 3 ? 3 : 2;
    let anchor = state.dxScaleAnchor;
    const expected = anchor ? computeAnchoredDx(anchor, anchor.steps) : NaN;
    if (!anchor || anchor.dim !== dim || Math.abs(currentDx - expected) > Math.max(currentDx * 1e-5, 1e-9)) {
      anchor = { baseDx: currentDx, dim, steps: 0 };
      state.dxScaleAnchor = anchor;
    }
    const nextSteps = anchor.steps + deltaSteps;
    const nextDx = computeAnchoredDx(anchor, nextSteps);
    if (!Number.isFinite(nextDx) || nextDx < MIN_DX) {
      showToast(`Minimum particle spacing is <strong>${MIN_DX} m</strong>.`, "warn", 2500);
      return;
    }
    if (applyParameters(state.spec.geometryParameters, nextDx)) anchor.steps = nextSteps;
  }

  function updateKernelFieldsVisibility() {
    const mode = $("selHMode").value;
    $("rowHFactor").classList.toggle("hidden", mode !== "factor");
    $("rowHExplicit").classList.toggle("hidden", mode !== "explicit");
  }

  function updateViscosityReynoldsHint() {
    const v = state.spec.viscosity || {};
    const re = Number(v.reynolds);
    const u = Number(v.characteristicVelocity);
    const l = Number(v.characteristicLength);
    const el = $("viscReNu0Hint");
    if (!el) return;
    if (Number.isFinite(re) && re > 0 && Number.isFinite(u) && u > 0 && Number.isFinite(l) && l > 0) {
      const nu0 = (u * l) / re;
      el.textContent = "ν₀ = U·L / Re = " + nu0.toPrecision(4) + " m²/s";
    } else {
      el.textContent = "Enter positive Re, U, and L";
    }
  }

  function updateViscosityFieldsVisibility() {
    const vtype = $("selViscosity").value;
    const isLaminar = vtype === "Laminar" || vtype === "LaminarSPS" || vtype === "MonaghanGingold";
    const supportsRiemann = vtype === "Laminar" || vtype === "LaminarSPS";
    const nu0Mode = $("selViscNu0Mode").value || "nu0";
    $("viscArtificialFields").classList.toggle("hidden", vtype !== "ArtificialViscosity");
    $("viscLaminarFields").classList.toggle("hidden", !isLaminar);
    $("viscNu0DirectFields").classList.toggle("hidden", !isLaminar || nu0Mode !== "nu0");
    if ($("viscRiemannField")) $("viscRiemannField").classList.toggle("hidden", !supportsRiemann);
    $("viscReynoldsFields").classList.toggle("hidden", !isLaminar || nu0Mode !== "reynolds");
    $("viscSpsExtra").classList.toggle("hidden", vtype !== "LaminarSPS");
    updateViscosityReynoldsHint();
  }

  function updateTimeSteppingFieldsVisibility() {
    const isIsph = $("selSolver").value === "ISPHTimeStepping";
    $("rowTimeStepping").classList.toggle("hidden", isIsph);
    const fsOn = isIsph && $("chkIsphFreeSurface").checked;
    const isGeo = fsOn && $("selIsphFsDetection").value === "geometric";
    $("isphFields").classList.toggle("hidden", !isIsph);
    $("rowIsphFsDetection").classList.toggle("hidden", !fsOn);
    $("rowIsphFsThreshold").classList.toggle("hidden", !(fsOn && !isGeo));
    $("rowIsphFsLambda").classList.toggle("hidden", !isGeo);
    $("rowIsphDensityRelax").classList.toggle("hidden", !(isIsph && $("chkIsphDensityInvariant").checked));
    $("rowIsphRenormMinEig").classList.toggle("hidden", !(isIsph && $("chkIsphKernelGradRenorm").checked));
    if ($("rowIsphImplicitVisc")) {
      $("rowIsphImplicitVisc").classList.toggle("hidden", !(isIsph && $("chkIsphImplicitVisc")?.checked));
    }
  }

  function updateOutputVariablesUI() {
    const bm = state.spec.boundaryMode || "NoMDBC";
    const isNoGhost = bm === "NoMDBC" || bm === "SalihBC";
    let kernelOut = false;
    $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
      const isGhost = cb.value === "GhostPoints" || cb.value === "GhostNormals";
      if (isGhost) {
        cb.disabled = isNoGhost;
        if (cb.parentElement) cb.parentElement.style.opacity = isNoGhost ? "0.45" : "";
      }
      if ((cb.value === "Kernel" || cb.value === "KernelGradient") && cb.checked) {
        kernelOut = true;
      }
    });
    const hints = [];
    if (kernelOut) hints.push("StoreKernelOutput enabled for Kernel / KernelGradient.");
    if (isNoGhost) hints.push("GhostPoints / GhostNormals require an mDBC boundary mode (not used by DBC or SalihBC).");
    const hintEl = $("outVarHint");
    if (hintEl) hintEl.textContent = hints.join(" ");
  }

  function bindRightSidebarEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => showSettingsTab(btn.dataset.tab));
    });

    const wire = (id, fn, needsDiscretize = true) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("change", () => {
        pushUndo();
        fn(el);
        syncAllUIFromSpec();
        renderCanvas();
        if (needsDiscretize) scheduleDiscretize();
      });
    };

    wire("inpSimName", (e) => { state.spec.simulationName = e.value.trim() || "CustomSPHCase"; }, false);
    wire("inpCaseNotes", (e) => { state.spec.notes = e.value; }, false);
    wire("selDimensions", (e) => {
      const nextDim = Number(e.value);
      state.spec.dimensions = nextDim;
      if (nextDim === 2 && state.spec.inlet?.mode === "spinning") state.spec.inlet.mode = "off";
      if (nextDim === 3 && state.spec.inlet) {
        const f = state.spec.inlet;
        if (f.mode === "jet") f.mode = "off";
        f.yMin ??= inletDefaults.yMin;
        f.yMax ??= inletDefaults.yMax;
      }
      if (nextDim === 2 && state.spec.periodicity?.mode === "z") state.spec.periodicity.mode = "off";
      if (nextDim === 3) {
        if (state.viewMode === "xy") state.viewMode = "split";
      } else {
        state.viewMode = "xy";
      }
      fitToGeometry();
    }, true);
    wire("selFloatType", (e) => { state.spec.floatType = e.value; }, true);
    $("inpDx").addEventListener("change", e => {
      const v = Number(e.target.value);
      if (!Number.isFinite(v) || v < MIN_DX) {
        e.target.value = state.spec.dx;
        showToast("Enter a positive particle spacing of at least 0.000001 m.", "warn");
        return;
      }
      if (applyParameters(state.spec.geometryParameters, v)) state.dxScaleAnchor = null;
    });
    $("btnDxCoarser").addEventListener("click", () => scaleParticleResolution(-1));
    $("btnDxFiner").addEventListener("click", () => scaleParticleResolution(+1));
    $("btnResHalf").addEventListener("click", () => scaleParticleResolution(-1));
    $("btnResDouble").addEventListener("click", () => scaleParticleResolution(+1));
    $("inpDx").addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowUp") {
        ev.preventDefault();
        scaleParticleResolution(-1);
      } else if (ev.key === "ArrowDown") {
        ev.preventDefault();
        scaleParticleResolution(+1);
      }
    });
    wire("inpSimTime", (e) => { state.spec.simulationTime = Math.max(0.001, Number(e.value) || 1.0); }, false);
    wire("inpOutTimes", (e) => { state.spec.outputTimes = Math.max(0.0001, Number(e.value) || 0.01); }, false);
    wire("inpSaveLoc", (e) => { state.spec.saveLocation = e.value.trim(); }, false);

    wire("inpRho0", (e) => { state.spec.constants.rho0 = Math.max(1, Number(e.value) || 1000); }, true);
    wire("densityReference", e => { state.spec.densityReference = e.value; });
    wire("maxInitialDensity", e => {
      state.spec.maxInitialDensity = e.value === "" ? null : Number(e.value);
    });
    const ensureIfield = () => (state.spec.initialField = state.spec.initialField || { mode: "none" });
    wire("selInitialField", (e) => {
      const f = ensureIfield();
      f.mode = e.value;
      $("ifieldTGParams").style.display = (e.value === "taylor_green" || e.value === "shear_flow" || e.value === "vortex") ? "" : "none";
      $("ifieldUniformParams").style.display = e.value === "uniform_velocity" ? "" : "none";
      $("ifieldVortexParams").style.display = e.value === "vortex" ? "" : "none";
    }, true);
    wire("inpIfieldU0", (e) => { ensureIfield().U0 = Number(e.value) || 0; }, true);
    wire("inpIfieldL", (e) => { ensureIfield().L = Math.max(1e-4, Number(e.value) || 1); }, true);
    wire("inpIfieldRe", (e) => { ensureIfield().Re = Math.max(1e-4, Number(e.value) || 100); }, true);
    wire("inpIfieldMa", (e) => { ensureIfield().Ma = Math.max(1e-4, Number(e.value) || 0.1); }, true);
    wire("chkIfieldWC", (e) => { ensureIfield().weaklyCompressible = !!e.checked; }, true);
    wire("inpIfieldVx", (e) => { ensureIfield().vx = Number(e.value) || 0; }, true);
    wire("inpIfieldVy", (e) => { ensureIfield().vy = Number(e.value) || 0; }, true);
    wire("inpIfieldVz", (e) => { ensureIfield().vz = Number(e.value) || 0; }, true);
    wire("inpIfieldCx", (e) => { ensureIfield().cx = Number(e.value) || 0; }, true);
    wire("inpIfieldCy", (e) => { ensureIfield().cy = Number(e.value) || 0; }, true);
    wire("inpIfieldRadius", (e) => { ensureIfield().radius = Math.max(1e-4, Number(e.value) || 0.25); }, true);
    wire("inpG", (e) => { state.spec.constants.g = Number(e.value) || 0; }, true);
    wire("inpC0", (e) => { state.spec.constants.c0 = Math.max(0.1, Number(e.value) || 35); }, true);
    wire("inpGamma", (e) => { state.spec.constants.gamma = Math.max(1, Number(e.value) || 7); }, true);
    wire("inpCFL", (e) => { state.spec.constants.CFL = Math.max(0.01, Number(e.value) || 0.2); }, false);
    wire("inpDeltaPhi", (e) => { state.spec.constants.deltaPhi = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpBgPressure", (e) => { state.spec.constants.backgroundPressure = Number(e.value) || 0; }, true);

    $("btnAutoC0").addEventListener("click", () => {
      const rec = state.discretization && state.discretization.recommendedC0 ? state.discretization.recommendedC0 : 35.0;
      pushUndo();
      state.spec.constants.c0 = rec;
      $("inpC0").value = rec;
      showToast(`Set c₀ = <strong>${rec} m/s</strong> from current fluid depth.`, "success", 2600);
      scheduleDiscretize();
    });

    wire("selKernel", (e) => { state.spec.kernel.type = e.value; }, true);
    wire("selHMode", (e) => { state.spec.kernel.hMode = e.value; updateKernelFieldsVisibility(); }, true);
    wire("inpHFactor", (e) => { state.spec.kernel.hFactor = Math.max(0.5, Number(e.value) || 1.3); }, true);
    wire("inpHExplicit", (e) => { state.spec.kernel.h = Math.max(0.001, Number(e.value) || 0.036); }, true);
    wire("selBoundaryMode", (e) => { state.spec.boundaryMode = e.value; updateOutputVariablesUI(); }, true);
    wire("selInlet", e => {
      const old = state.spec.inlet;
      const f = state.spec.inlet = { ...inletDefaults, ...old, mode: e.value };
      if (e.value === "ports" && old?.mode === "channel") {
        f.inAngle = f.outAngle = f.inTilt = f.outTilt = 0;
        f.inX = f.left;
        f.outX = f.right;
        f.inSpan = f.outSpan = f.level - f.firstHeight;
        f.outSpeed = f.velocity;
        f.inY = f.outY = (f.level + f.firstHeight)/2;
        if (Number(state.spec.dimensions) === 3) {
          f.inZ = f.outZ = f.inY;
          f.inY = f.outY = (f.yMin+f.yMax)/2;
          f.inWidth = f.outWidth = f.yMax-f.yMin;
        }
      }
    });
    for (const key of Object.keys(inletDefaults)) {
      wire("inlet_" + key, e => {
        state.spec.inlet[key] = e.value === "" ? null : Number(e.value);
      }, false);
    }
    wire("inletHydrostatic", e => { state.spec.inlet.hydrostatic = e.checked; }, false);
    wire("selPeriodic", e => {
      const cfg = state.spec.periodicity ??= {};
      cfg.mode = e.value;
      for (const axis of periodicAxes) cfg[axis] ??= { min: 0, max: 1, shift: 0 };
    }, false);
    for (const axis of periodicAxes) {
      for (const key of ["Min", "Max", "Shift"]) {
        wire("periodic" + key + axis, e => {
          const row = state.spec.periodicity[axis] ??= {};
          row[key.toLowerCase()] = e.value === "" ? (key === "Shift" ? 0 : null) : Number(e.value);
        }, false);
      }
    }

    wire("selViscosity", (e) => { state.spec.viscosity.type = e.value; updateViscosityFieldsVisibility(); }, false);
    wire("inpViscAlpha", (e) => { state.spec.viscosity.alpha = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpViscBF", (e) => { state.spec.viscosity.boundaryFactor = Math.max(0, Number(e.value) || 0); }, false);
    wire("selViscNu0Mode", (e) => {
      state.spec.viscosity.nu0Mode = e.value;
      if (state.spec.viscosity.reynolds == null) state.spec.viscosity.reynolds = 100.0;
      if (state.spec.viscosity.characteristicVelocity == null) state.spec.viscosity.characteristicVelocity = 1.0;
      if (state.spec.viscosity.characteristicLength == null) state.spec.viscosity.characteristicLength = 1.0;
      updateViscosityFieldsVisibility();
    }, false);
    wire("inpViscNu0", (e) => { state.spec.viscosity.nu0 = Math.max(0, Number(e.value) || 0); }, false);
    if ($("inpViscRiemann")) wire("inpViscRiemann", (e) => { state.spec.viscosity.riemannDissipation = Math.max(0, Number(e.value) || 0); }, false);
    wire("inpViscRe", (e) => {
      const val = Number(e.value);
      if (Number.isFinite(val) && val > 0) state.spec.viscosity.reynolds = val;
      updateViscosityReynoldsHint();
    }, false);
    wire("inpViscCharVel", (e) => {
      const val = Number(e.value);
      if (Number.isFinite(val) && val > 0) state.spec.viscosity.characteristicVelocity = val;
      updateViscosityReynoldsHint();
    }, false);
    wire("inpViscCharLen", (e) => {
      const val = Number(e.value);
      if (Number.isFinite(val) && val > 0) state.spec.viscosity.characteristicLength = val;
      updateViscosityReynoldsHint();
    }, false);
    wire("inpViscSmag", (e) => { state.spec.viscosity.smagorinsky = Math.max(0, Number(e.value) || 0); }, false);
    if ($("inpViscBlin")) wire("inpViscBlin", (e) => { state.spec.viscosity.blin = Math.max(0, Number(e.value) || 0); }, false);

    wire("selDensityDiff", (e) => { state.spec.densityDiffusion = { type: e.value }; }, false);
    wire("selShifting", (e) => { state.spec.shiftingMode = e.value; }, true);
    const ensureDivClean = () => {
      if (!state.spec.divergenceCleaning) {
        state.spec.divergenceCleaning = { enabled: false, kappa: 20.0, courant: 0.2, gradient: "symmetric" };
      }
      return state.spec.divergenceCleaning;
    };
    wire("chkDivClean", (e) => {
      const dc = ensureDivClean();
      dc.enabled = e.checked;
      $("divCleanFields").classList.toggle("hidden", !e.checked);
    }, false);
    wire("inpDivCleanKappa", (e) => { ensureDivClean().kappa = Math.max(0.1, Number(e.value) || 20.0); }, false);
    wire("inpDivCleanCourant", (e) => { ensureDivClean().courant = Math.min(0.5, Math.max(0.01, Number(e.value) || 0.2)); }, false);
    wire("selDivCleanGrad", (e) => { ensureDivClean().gradient = e.value; }, false);
    const defaultConsPress = () => ({
      enabled: true,
      freeSurface: "auto",
      iterations: 2,
      solveEvery: 2,
      maxCorrectionRatio: 0.5,
      applyToDensity: false,
      bulkViscosity: 0.15,
      shiftingMode: "conservative_ale",
      conservativeViscosity: 0.0,
      salihConsistentOperators: true,
    });
    const ensureConsPress = () => {
      if (!state.spec.conservativePressure) {
        state.spec.conservativePressure = { ...defaultConsPress(), enabled: false };
      }
      return state.spec.conservativePressure;
    };
    wire("chkConsPress", (e) => {
      const cp = ensureConsPress();
      cp.enabled = e.checked;
      $("consPressFields").classList.toggle("hidden", !e.checked);
      if (e.checked) syncAllUIFromSpec();
    }, false);
    if ($("btnConsPressDefaults")) {
      $("btnConsPressDefaults").addEventListener("click", () => {
        pushUndo();
        state.spec.conservativePressure = defaultConsPress();
        syncAllUIFromSpec();
      });
    }
    if ($("selConsPressDomain")) wire("selConsPressDomain", (e) => {
      const cp = ensureConsPress();
      cp.freeSurface = e.value === "true" ? true : e.value === "false" ? false : "auto";
    }, false);
    if ($("selConsPressShift")) wire("selConsPressShift", (e) => {
      const cp = ensureConsPress();
      if (e.value === "off") {
        cp.shifting = "off";
        delete cp.shiftingMode;
      } else {
        delete cp.shifting;
        cp.shiftingMode = e.value;
      }
    }, false);
    wire("inpConsPressIters", (e) => { ensureConsPress().iterations = Math.max(0, Math.min(64, Math.round(Number(e.value) || 0))); }, false);
    if ($("inpConsPressEvery")) wire("inpConsPressEvery", (e) => { ensureConsPress().solveEvery = Math.max(1, Math.min(16, Math.round(Number(e.value) || 2))); }, false);
    wire("inpConsPressFs", (e) => {
      const cp = ensureConsPress();
      const s = String(e.value).trim();
      if (s === "") {
        delete cp.freeSurfaceThreshold;
        delete cp.free_surface_threshold;
      } else {
        cp.freeSurfaceThreshold = Math.min(1.0, Math.max(0.0, Number(s) || 0.0));
      }
    }, false);
    wire("inpConsPressBeta", (e) => { ensureConsPress().maxCorrectionRatio = Math.max(0.05, Number(e.value) || 0.5); }, false);
    wire("inpConsPressBulk", (e) => { ensureConsPress().bulkViscosity = Math.max(0.0, Number(e.value) || 0.0); }, false);
    if ($("inpConsPressCVisc")) wire("inpConsPressCVisc", (e) => { ensureConsPress().conservativeViscosity = Math.min(1.0, Math.max(0.0, Number(e.value) || 0.0)); }, false);
    if ($("chkConsPressSalih")) wire("chkConsPressSalih", (e) => { ensureConsPress().salihConsistentOperators = e.checked; }, false);
    wire("chkConsPressDensity", (e) => { ensureConsPress().applyToDensity = e.checked; }, false);
    wire("selSolver", (e) => {
      setTimeStepping(e.value === "WCSPH" ? $("selTimeStepping").value : e.value);
    }, true);
    wire("selTimeStepping", (e) => { setTimeStepping(e.value); }, true);
    const parseNonNeg = (raw, fallback) => {
      const s = String(raw).trim();
      if (s === "") return fallback;
      const v = Number(s);
      return (Number.isFinite(v) && v >= 0) ? v : fallback;
    };
    const parsePos = (raw, fallback) => {
      const s = String(raw).trim();
      if (s === "") return fallback;
      const v = Number(s);
      return (Number.isFinite(v) && v > 0) ? v : fallback;
    };
    wire("selIsphBoundaryBC", (e) => { ensureIsphSpec().boundary_pressure_bc = e.value; }, false);
    wire("selIsphPressureGrad", (e) => { ensureIsphSpec().pressure_gradient = e.value; }, false);
    wire("inpIsphRtol", (e) => { ensureIsphSpec().rtol = parsePos(e.value, 1e-3); }, false);
    wire("inpIsphMaxiter", (e) => {
      const v = parsePos(e.value, 150);
      ensureIsphSpec().maxiter = Math.max(1, Math.round(v));
    }, false);
    function applyIsphFlowPreset(freeSurface) {
      pushUndo();
      const defaults = defaultIsphSpec();
      // Match Periodicity2d.jl for free surfaces without resetting PCG tuning.
      Object.assign(ensureIsphSpec(), {
        free_surface: freeSurface,
        free_surface_detection: freeSurface ? "geometric" : defaults.free_surface_detection,
        density_invariant: freeSurface,
        boundary_pressure_bc: freeSurface ? "adami" : defaults.boundary_pressure_bc,
        shifting_strength: freeSurface ? 0.2 : defaults.shifting_strength,
      });
      syncAllUIFromSpec();
    }
    $("btnIsphInternal").addEventListener("click", () => applyIsphFlowPreset(false));
    $("btnIsphFreeSurface").addEventListener("click", () => applyIsphFlowPreset(true));

    wire("chkIsphFreeSurface", (e) => {
      const isph = ensureIsphSpec();
      isph.free_surface = e.checked;
      isph.density_invariant = e.checked;
      $("chkIsphDensityInvariant").checked = e.checked;
      updateTimeSteppingFieldsVisibility();
    }, false);
    wire("selIsphFsDetection", (e) => {
      ensureIsphSpec().free_surface_detection = e.value;
      updateTimeSteppingFieldsVisibility();
    }, false);
    wire("inpIsphFsThreshold", (e) => { ensureIsphSpec().free_surface_threshold = parsePos(e.value, 0.75); }, false);
    wire("inpIsphFsLambdaLow", (e) => { ensureIsphSpec().free_surface_lambda_low = parseNonNeg(e.value, 0.20); }, false);
    wire("inpIsphFsLambdaHigh", (e) => { ensureIsphSpec().free_surface_lambda_high = parsePos(e.value, 0.75); }, false);
    wire("chkIsphDensityInvariant", (e) => {
      ensureIsphSpec().density_invariant = e.checked;
      updateTimeSteppingFieldsVisibility();
    }, false);
    wire("inpIsphDensityRelax", (e) => { ensureIsphSpec().density_relaxation = parseNonNeg(e.value, 0.01); }, false);
    wire("chkIsphKernelGradRenorm", (e) => {
      ensureIsphSpec().kernel_gradient_renormalization = e.checked;
      updateTimeSteppingFieldsVisibility();
    }, false);
    wire("inpIsphRenormMinEig", (e) => { ensureIsphSpec().renormalization_min_eigenvalue = parsePos(e.value, 0.25); }, false);
    wire("inpIsphShiftStrength", (e) => { ensureIsphSpec().shifting_strength = parseNonNeg(e.value, 0.5); }, false);
    wire("inpIsphMaxShift", (e) => { ensureIsphSpec().max_shift_fraction = parseNonNeg(e.value, 0.05); }, false);
    wire("selIsphPreconditioner", (e) => { ensureIsphSpec().preconditioner = e.value; }, false);
    wire("inpIsphCheckEvery", (e) => {
      const v = parsePos(e.value, 8);
      ensureIsphSpec().pcg_check_every = Math.max(1, Math.round(v));
    }, false);
    if ($("chkIsphIncremental")) wire("chkIsphIncremental", (e) => { ensureIsphSpec().pressure_incremental = e.checked; }, false);
    if ($("inpIsphIncWeight")) wire("inpIsphIncWeight", (e) => { ensureIsphSpec().incremental_pressure_weight = Math.min(1.0, parseNonNeg(e.value, 0.5)); }, false);
    if ($("selIsphWarmStart")) wire("selIsphWarmStart", (e) => { ensureIsphSpec().pressure_warm_start = e.value; }, false);
    if ($("chkIsphTrapezoidal")) wire("chkIsphTrapezoidal", (e) => { ensureIsphSpec().trapezoidal_predictor = e.checked; }, false);
    if ($("chkIsphAb2")) wire("chkIsphAb2", (e) => { ensureIsphSpec().predictor_ab2 = e.checked; }, false);
    if ($("chkIsphMixedPrecision")) wire("chkIsphMixedPrecision", (e) => { ensureIsphSpec().mixed_precision = e.checked; }, false);
    if ($("chkIsphImplicitVisc")) wire("chkIsphImplicitVisc", (e) => {
      ensureIsphSpec().implicit_viscous = e.checked;
      updateTimeSteppingFieldsVisibility();
    }, false);
    if ($("inpIsphImplTheta")) wire("inpIsphImplTheta", (e) => { ensureIsphSpec().implicit_viscous_theta = Math.min(1.0, parseNonNeg(e.value, 0.5)); }, false);
    if ($("inpIsphImplIters")) wire("inpIsphImplIters", (e) => { ensureIsphSpec().implicit_viscous_iters = Math.max(1, Math.round(parsePos(e.value, 4))); }, false);
    if ($("inpIsphCflConv")) wire("inpIsphCflConv", (e) => { ensureIsphSpec().cfl_convective = parsePos(e.value, 0.1); }, false);
    if ($("inpIsphCflVisc")) wire("inpIsphCflVisc", (e) => { ensureIsphSpec().cfl_viscous = parsePos(e.value, 0.125); }, false);
    if ($("inpIsphCflForce")) wire("inpIsphCflForce", (e) => { ensureIsphSpec().cfl_force = parsePos(e.value, 0.25); }, false);
    if ($("inpIsphFixedDt")) wire("inpIsphFixedDt", (e) => {
      const s = String(e.value).trim();
      if (s === "") delete ensureIsphSpec().fixed_dt;
      else ensureIsphSpec().fixed_dt = parsePos(s, 1e-4);
    }, false);
    if ($("inpIsphMaxDt")) wire("inpIsphMaxDt", (e) => {
      const s = String(e.value).trim();
      if (s === "") delete ensureIsphSpec().max_dt;
      else ensureIsphSpec().max_dt = parsePos(s, 1.0);
    }, false);

    wire("inpCellSub", (e) => { state.spec.gpu.cellSubdivision = Math.max(1, Math.round(Number(e.value) || 1)); }, true);
    wire("inpXCellSub", (e) => { state.spec.gpu.xCellSubdivision = Math.max(1, Math.round(Number(e.value) || 4)); }, false);
    wire("inpRebuildSkin", (e) => { state.spec.gpu.rebuildSkin = Math.max(0, Number(e.value) || 0); }, false);
    wire("chkUseGraph", (e) => { state.spec.gpu.useGraph = e.checked; }, false);
    wire("chkDualGPU", (e) => { state.spec.gpu.dualGPU = e.checked; }, false);
    wire("chkDoublePos", (e) => { state.spec.gpu.doublePosition = e.checked; }, true);
    wire("chkOriginShift", (e) => { state.spec.gpu.originShift = e.checked; }, false);
    wire("chkTIC", (e) => { state.spec.gpu.tensileInstabilityControl = e.checked; }, false);
    wire("chkBoundaryForces", (e) => { state.spec.gpu.boundaryForces = e.checked; }, false);
    wire("inpTsDiagEvery", (e) => { state.spec.gpu.timestepDiagnosticsEvery = Math.max(0, Math.round(Number(e.value) || 0)); }, false);
    wire("chkSingleVtk", (e) => { state.spec.gpu.exportSingleVTKHDF = e.checked; }, false);
    wire("chkExportGrid", (e) => { state.spec.gpu.exportGridCells = e.checked; }, false);

    function syncOutputVariablesFromCheckboxes() {
      const selected = [];
      $("outVarGrid").querySelectorAll("input[type='checkbox']:checked").forEach((c) => {
        if (!c.disabled) selected.push(c.value);
      });
      state.spec.gpu.outputVariables = selected;
      updateOutputVariablesUI();
    }

    function applyOutputVariablePreset(vars) {
      const set = new Set(vars);
      $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
        cb.checked = !cb.disabled && set.has(cb.value);
      });
      syncOutputVariablesFromCheckboxes();
    }

    $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
      cb.addEventListener("change", syncOutputVariablesFromCheckboxes);
    });
    $("btnOutVarDefault").addEventListener("click", () => {
      applyOutputVariablePreset(["Velocity", "Density", "Pressure", "ID", "Type", "GroupMarker"]);
    });
    $("btnOutVarSlim").addEventListener("click", () => {
      applyOutputVariablePreset(["Velocity", "Pressure", "Type"]);
    });
    $("btnOutVarAll").addEventListener("click", () => {
      const all = [];
      $("outVarGrid").querySelectorAll("input[type='checkbox']").forEach((cb) => {
        if (!cb.disabled) all.push(cb.value);
      });
      applyOutputVariablePreset(all);
    });

    function addProbes(line) {
      let points;
      try {
        points = buildProbePoints(state.spec, {
          type: $("selProbeDefaultType").value,
          prefix: $("probePrefix").value,
          start: $("probeStart").value,
          end: line ? $("probeEnd").value : undefined,
          samples: $("probeCount").value,
        });
      } catch (error) {
        showToast(escapeHtml(error.message), "warn");
        return;
      }
      pushUndo();
      for (const point of points) {
        point.id = makeId("probe");
        state.spec.probes.push(point);
      }
      state.selection = { kind: "probe", id: points[0].id };
      renderProbeList();
      renderInspector();
      renderCanvas();
    }
    $("btnAddProbe").addEventListener("click", () => addProbes(false));
    $("btnAddProbeLine").addEventListener("click", () => addProbes(true));
  }

  // ---------------------------------------------------------------------------
  // Backend API Integration (/api/builder/*)
  // ---------------------------------------------------------------------------
  function scheduleDiscretize(immediate = false) {
    if (state.colorMode === "completeness") {
      state.discretizeAbort?.abort();
      if (state.discretization?.particles) delete state.discretization.particles.completeness;
      updateSupportLegend(null, immediate || state.autoDiscretize ? "Calculating Cᵢ…" : "Discretize to update Cᵢ.");
      renderCanvas();
    }
    if (state.discretizeTimer) {
      clearTimeout(state.discretizeTimer);
      state.discretizeTimer = null;
    }
    if (!immediate && !state.autoDiscretize) return;
    const delay = immediate ? 0 : 250;
    state.discretizeTimer = setTimeout(() => {
      runDiscretize();
    }, delay);
  }

  async function runDiscretize() {
    if (state.discretizeAbort) {
      state.discretizeAbort.abort();
    }
    const ctrl = new AbortController();
    state.discretizeAbort = ctrl;
    state.discretizing = true;
    $("densitySummary").textContent = "";
    $("hudDiscretizeInfo").textContent = "Discretizing in Julia…";
    $("hudDiscretizeInfo").className = "";

    const t0 = performance.now();
    try {
      const resp = await fetch("/api/builder/discretize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.colorMode === "completeness" ? { ...state.spec, previewCompleteness: true } : state.spec),
        signal: ctrl.signal,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (ctrl.signal.aborted) return;
      state.discretizeMs = Math.round(performance.now() - t0);
      state.discretization = data;
      updateDiscretizationUI(data);
      renderRegionsList();
      renderCanvas();
    } catch (err) {
      if (err.name === "AbortError") return;
      updateSupportLegend(null, "Calculation failed. Check the preview error.");
      $("hudDiscretizeInfo").textContent = `Error: ${err.message}`;
      $("hudDiscretizeInfo").className = "pill pill-error";
      showToast(`<strong>Discretization error:</strong> ${escapeHtml(err.message)}`, "error", 5500);
    } finally {
      if (state.discretizeAbort === ctrl) {
        state.discretizing = false;
      }
    }
  }

  function updateDiscretizationUI(d) {
    updateSupportLegend(d);
    $("densitySummary").textContent = d.maxInitialDensity == null
      ? (d.previewSkipped ? "Preview unavailable" : ["ports","spinning"].includes(state.spec.inlet?.mode) ? "Water supplied by inlet" : "No fluid particles")
      : `Highest ${d.dimensions === 3 ? "Z" : "Y"} = ${d.highestFluidElevation.toFixed(5)} m · Max ρ = ${d.maxInitialDensity.toFixed(4)} kg/m³`;
    const tc = d.typeCounts || {};
    if (d.previewSkipped) {
      $("stTotal").textContent = d.latticeEstimate ? `~${formatNumber(d.latticeEstimate)} est.` : "Preview off";
      $("stFluid").textContent = "--";
      $("stFixed").textContent = "--";
      $("stMoving").textContent = "--";
      $("stFloating").textContent = "--";
      $("stVram").textContent = "VRAM: --";
    } else {
      $("stTotal").textContent = `${formatNumber(d.totalParticles)} pts`;
      $("stFluid").textContent = formatNumber(tc.Fluid || 0);
      $("stFixed").textContent = formatNumber(tc.Fixed || 0);
      $("stMoving").textContent = formatNumber(tc.Moving || 0);
      $("stFloating").textContent = formatNumber(tc.Floating || 0);
      $("stVram").textContent = `VRAM: ~${formatBytes(d.estimatedVramBytes || 0)}`;
    }

    $("sumH").textContent = d.h ? `${Number(d.h).toFixed(4)} m` : "--";
    $("sumSupport").textContent = d.H ? `${Number(d.H).toFixed(4)} m` : "--";
    $("sumRecC0").textContent = d.recommendedC0 ? `${d.recommendedC0} m/s` : "--";
    if (d.previewSkipped) {
      $("sumStride").textContent = `Skipped (> ${formatNumber(d.previewLimit || 2000000)} lattice)`;
    } else {
      $("sumStride").textContent = d.stride > 1 ? `${d.stride}× (${formatNumber(d.previewCount)} shown)` : "1× (exact)";
    }
    if (d.bounds && d.bounds.min && d.bounds.max) {
      const lo = d.bounds.min.map((v) => Number(v).toFixed(2)).join(",");
      const hi = d.bounds.max.map((v) => Number(v).toFixed(2)).join(",");
      $("sumBounds").textContent = `[${lo}]→[${hi}]`;
    }

    if (d.previewSkipped) {
      $("hudDiscretizeInfo").textContent = `Preview skipped (~${formatNumber(d.latticeEstimate || 0)} lattice nodes; Δx = ${d.dx} saved for export/run)`;
      $("hudDiscretizeInfo").className = "muted";
    } else {
      const gCount = (d.ghosts && d.ghosts.px) ? d.ghosts.px.length : 0;
      const ghostTag = gCount > 0 ? ` · ${formatNumber(gCount)} ghosts` : "";
      $("hudDiscretizeInfo").textContent = `Julia: ${state.discretizeMs} ms · ${formatNumber(d.totalParticles)} pts${ghostTag}`;
      $("hudDiscretizeInfo").className = "muted";
    }

    const warnBadge = $("stWarnBadge");
    const warns = Array.isArray(d.warnings) ? d.warnings : [];
    if (warns.length > 0) {
      warnBadge.textContent = `${warns.length} warn`;
      warnBadge.classList.remove("hidden");
    } else {
      warnBadge.classList.add("hidden");
    }

    $("pressureLegend").classList.toggle("hidden", state.colorMode !== "pressure" || !d.totalParticles);
  }

  const draftKey = "sph.builder.draft.v1";
  const draftFields = [
    "selection", "viewMode", "cam", "camXZ", "camYZ", "orbit",
    "undoStack", "redoStack", "measureLine", "measureSnap", "transformPivot", "dxScaleAnchor",
  ];

  function saveViewerDraft(event) {
    if (!event.target.closest('a[href="/#builder-draft"]') || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const rows = Array.from(document.querySelectorAll(".sweep-row"), row => ({
      parameter: row.selection.path, raw: row.querySelector("input").value,
    }));
    try {
      sessionStorage.setItem(draftKey, JSON.stringify({
        spec: state.spec, rows, allGPUs: $("sweepAllGPUs").checked,
        editor: Object.fromEntries(draftFields.map(key => [key, state[key]])),
      }));
    } catch {
      event.preventDefault();
      showToast("Could not save this draft in browser storage. Open Live Viewer in a new tab to keep your work.", "warn");
    }
  }

  async function readViewerSetup(mode) {
    if (mode === "draft") {
      const saved = sessionStorage.getItem(draftKey);
      if (saved) return JSON.parse(saved);
    }
    if (mode !== "viewer" && mode !== "draft") return null;
    const response = await fetch("/api/builder/setup", {
      cache: "no-store", headers: { "X-Builder-Restore": "1" },
    });
    if (!response.ok) throw Error(`HTTP ${response.status}`);
    const setup = await response.json();
    if (!setup) return null;
    // Keep sweep axes out of the next ordinary single-run request.
    const { sweep, ...spec } = setup;
    return { spec, rows: sweep?.parameters, allGPUs: sweep?.allGPUs };
  }

  function restoreViewerSetup(saved) {
    applyTemplate(saved, false);
    if (saved.editor) {
      for (const key of draftFields) {
        if (key in saved.editor) state[key] = saved.editor[key];
      }
      updateUndoButtons();
      syncAllUIFromSpec();
      renderCanvas();
    }
    if (saved.rows?.length) {
      $("sweepRows").replaceChildren();
      const groups = sweepFields(state.spec);
      for (const axis of saved.rows) {
        const row = addSweepRow();
        const match = [...groups].find(([, group]) => group.fields.some(f => f.path === axis.parameter));
        if (!match) continue;
        row.querySelector(".sweep-group").value = match[0];
        refreshSweepFields(row);
        row.querySelector(".sweep-parameter").value = axis.parameter;
        refreshSweepFields(row);
        row.querySelector("input").value = axis.raw ?? axis.values.join(", ");
      }
      $("sweepAllGPUs").checked = !!saved.allGPUs;
      $("sweepAllGPUs").dispatchEvent(new Event("change"));
      updateSweepCount();
    }
  }

  async function loadTemplates() {
    const mode = new URLSearchParams(location.search).get("restore");
    let restored = false;
    try {
      const setup = await readViewerSetup(mode);
      if (setup) {
        restoreViewerSetup(setup);
        restored = true;
        showToast("Restored the editable setup from Live Viewer.", "success");
      } else if (mode) {
        showToast("No editable builder setup is attached to this viewer. Opening the default preset.", "warn");
      }
    } catch (err) {
      showToast(`Could not restore the setup: ${escapeHtml(err.message)}. Opening the default preset.`, "warn");
    }
    try {
      const resp = await fetch("/api/builder/templates");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.templates = Array.isArray(data.templates) ? data.templates : [];
      const sel = $("selTemplate");
      sel.innerHTML = `<option value="">Load Preset…</option>`;
      const starters = state.templates.filter((t) => (t.category || "starter") === "starter");
      const isphPresets = state.templates.filter((t) => t.category === "isph");
      const wcsphSalihPresets = state.templates.filter((t) => t.category === "wcsph_salih");
      const validations = state.templates.filter((t) => t.category === "validation");
      const appendGroup = (label, items) => {
        if (!items.length) return;
        const grp = document.createElement("optgroup");
        grp.label = label;
        for (const tpl of items) {
          const opt = document.createElement("option");
          opt.value = tpl.id;
          opt.textContent = tpl.title;
          grp.appendChild(opt);
        }
        sel.appendChild(grp);
      };
      appendGroup("Starter Presets", starters);
      appendGroup("ISPH", isphPresets);
      appendGroup("Improved WCSPH (SalihBC)", wcsphSalihPresets);
      appendGroup("SPHERIC Validation Cases", validations);
      const first = state.templates.find((t) => t.id === "dam_break_2d") || state.templates[0];
      if (first && !restored) {
        sel.value = first.id;
        applyTemplate(first, false);
      }
    } catch (err) {
      showToast(`Could not load templates from server (${escapeHtml(err.message)}).`, "warn");
      if (restored) return;
      syncAllUIFromSpec();
      fitToGeometry();
      scheduleDiscretize(true);
    }
  }

  function applyTemplate(tpl, recordUndo = true) {
    if (!tpl || !tpl.spec) return;
    const next = deepClone(tpl.spec);
    if (next.geometryParameters || next.shapes?.some(s => s.formulas) || next.probes?.some(p => p.formulas)) {
      GeometryParameters.resolve(next);
    }
    if (recordUndo) pushUndo();
    state.spec = next;
    displayParameters(true);
    if (!state.spec.notes && tpl.description) state.spec.notes = tpl.description;
    if (!state.spec.noteCategory && tpl.category) state.spec.noteCategory = tpl.category;
    state.viewMode = Number(state.spec.dimensions) === 3 ? "split" : "xy";
    state.selection = null;
    if (tpl.id === "wave_paddle_2d") state.selection = { kind:"shape", id:"piston" };
    state.draft = null;
    syncAllUIFromSpec();
    if (tpl.id === "wave_paddle_2d") $("shMMode")?.scrollIntoView({block:"start"});
    fitToGeometry();
    scheduleDiscretize(true);
  }

  const JULIA_KEYWORDS = new Set([
    "using", "import", "export", "let", "end", "begin", "if", "else", "elseif",
    "for", "while", "in", "function", "return", "const", "local", "global",
    "struct", "mutable", "module", "baremodule", "do", "try", "catch", "finally",
    "break", "continue", "where", "abstract", "primitive", "type", "macro",
    "quote", "isa",
  ]);
  const JULIA_CONSTANTS = new Set([
    "true", "false", "nothing", "missing", "Inf", "NaN", "pi", "π",
  ]);
  const JL_IDENT_RE = /^[\p{L}_][\p{L}\p{N}_!\u2080-\u209C\u1D62-\u1D6A]*/u;
  const JL_NUM_RE = /^(?:0x[0-9a-fA-F_]+|0b[01_]+|0o[0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eEfF][+-]?\d+)?)/;

  function highlightJulia(code) {
    const tokens = [];
    const n = code.length;
    let i = 0;
    let prevNonWs = "";

    const push = (cls, text) => {
      if (!text) return;
      if (!cls) {
        tokens.push(escapeHtml(text));
        return;
      }
      if (text.includes("\n")) {
        tokens.push(
          text
            .split("\n")
            .map((part) => (part ? `<span class="${cls}">${escapeHtml(part)}</span>` : ""))
            .join("\n")
        );
      } else {
        tokens.push(`<span class="${cls}">${escapeHtml(text)}</span>`);
      }
    };

    while (i < n) {
      const ch = code[i];

      // Block comment #= ... =# (supports nesting)
      if (ch === "#" && code[i + 1] === "=") {
        let j = i + 2;
        let depth = 1;
        while (j < n && depth > 0) {
          if (code[j] === "#" && code[j + 1] === "=") { depth++; j += 2; }
          else if (code[j] === "=" && code[j + 1] === "#") { depth--; j += 2; }
          else { j++; }
        }
        push("jl-comment", code.slice(i, j));
        i = j;
        continue;
      }

      // Line comment # ...
      if (ch === "#") {
        let j = code.indexOf("\n", i);
        if (j === -1) j = n;
        push("jl-comment", code.slice(i, j));
        i = j;
        continue;
      }

      // Triple-quoted or regular string
      if (ch === '"') {
        const triple = code.startsWith('"""', i);
        let j = i + (triple ? 3 : 1);
        while (j < n) {
          if (code[j] === "\\") { j += 2; continue; }
          if (triple ? code.startsWith('"""', j) : code[j] === '"') {
            j += triple ? 3 : 1;
            break;
          }
          j++;
        }
        push("jl-string", code.slice(i, j));
        prevNonWs = '"';
        i = j;
        continue;
      }

      // Character literal (not transpose after identifier/number/closing bracket)
      if (ch === "'" && !/[A-Za-z0-9_)\]}]/.test(prevNonWs)) {
        let j = i + 1;
        if (j < n && code[j] === "\\") j += 2;
        else j += 1;
        if (j < n && code[j] === "'") {
          j++;
          push("jl-string", code.slice(i, j));
          prevNonWs = "'";
          i = j;
          continue;
        }
      }

      // Macro @name
      if (ch === "@") {
        const m = JL_IDENT_RE.exec(code.slice(i + 1));
        if (m) {
          const text = "@" + m[0];
          push("jl-macro", text);
          prevNonWs = text;
          i += text.length;
          continue;
        }
      }

      // Symbol :name (avoid range operator like 1:10 or a:b)
      if (ch === ":" && code[i + 1] !== ":" && !/[A-Za-z0-9_)\]}]/.test(prevNonWs)) {
        const m = JL_IDENT_RE.exec(code.slice(i + 1));
        if (m) {
          const text = ":" + m[0];
          push("jl-symbol", text);
          prevNonWs = text;
          i += text.length;
          continue;
        }
      }

      // Numbers
      if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < n && code[i + 1] >= "0" && code[i + 1] <= "9")) {
        const m = JL_NUM_RE.exec(code.slice(i));
        if (m) {
          push("jl-number", m[0]);
          prevNonWs = m[0];
          i += m[0].length;
          continue;
        }
      }

      // Identifiers, keywords, constants, types, function calls
      const idMatch = JL_IDENT_RE.exec(code.slice(i));
      if (idMatch) {
        const word = idMatch[0];
        const nextCh = code[i + word.length] || "";
        let cls = null;
        if (JULIA_KEYWORDS.has(word)) {
          cls = "jl-keyword";
        } else if (JULIA_CONSTANTS.has(word)) {
          cls = "jl-const";
        } else if (/^[A-Z]/.test(word)) {
          cls = "jl-type";
        } else if (nextCh === "(") {
          cls = "jl-fn";
        }
        push(cls, word);
        prevNonWs = word;
        i += word.length;
        continue;
      }

      // Multi-char and single-char operators
      if ("=<>!+-*/^%&|:".includes(ch)) {
        let j = i + 1;
        while (j < n && "=<>!&|:".includes(code[j])) j++;
        const op = code.slice(i, j);
        push("jl-op", op);
        prevNonWs = op;
        i = j;
        continue;
      }

      // Whitespace or other punctuation
      push(null, ch);
      if (ch !== " " && ch !== "\t" && ch !== "\r") {
        prevNonWs = ch === "\n" ? "" : ch;
      }
      i++;
    }

    // Wrap each line so CSS counter-based line numbers align cleanly
    const html = tokens.join("");
    return html
      .split("\n")
      .map((line) => `<span class="jl-line">${line}</span>`)
      .join("\n");
  }

  async function openExportScriptModal() {
    try {
      const resp = await fetch("/api/builder/export_script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.spec),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      state.lastScriptFilename = data.filename || "CustomSPHCase.jl";
      state.lastScriptText = data.script || "";
      const lineCount = state.lastScriptText.split("\n").length;
      $("modalScriptTitle").textContent = state.lastScriptFilename;
      $("modalScriptMeta").textContent = `${lineCount} lines · Validation-case layout · Ready for julia --project=gpu_version`;
      $("modalRunCmd").textContent = `julia --project=gpu_version ${state.lastScriptFilename}`;
      $("scriptCodePre").innerHTML = highlightJulia(state.lastScriptText);
      $("scriptModal").classList.remove("hidden");
    } catch (err) {
      showToast(`<strong>Script export failed:</strong> ${escapeHtml(err.message)}`, "error");
    }
  }

  // Traverse the same JSON that Run sends, including individual vector components.
  function sweepFields(spec) {
    const groups = new Map();
    const reserved = new Set(["id", "name", "path", "simulationName", "saveLocation",
      "sweep", "geometryParameters", "formulas", "exportSingleVTKHDF", "wcsphTimeStepping"]);
    function visit(value, path, group, title, field) {
      if (value !== null && typeof value === "object") {
        for (const [k, child] of Object.entries(value)) {
          if (reserved.has(k) || k.includes(".")) continue;
          const label = Array.isArray(value) ? `${field}[${k}]` : field ? field + "." + k : k;
          visit(child, path + "." + k, group, title, label);
        }
      } else if (value !== undefined) {
        if (!groups.has(group)) groups.set(group, { title, fields: [] });
        groups.get(group).fields.push({ path, field, value });
      }
    }
    for (const [key, value] of Object.entries(spec)) {
      if (reserved.has(key)) continue;
      if (Array.isArray(value) && (key === "shapes" || key === "probes")) {
        value.forEach((item, i) => {
          const title = (key === "shapes" ? "Shape " : "Probe ") + (i + 1) + " · " + (item.name || item.id || "");
          visit(item, key + "." + i, key + ":" + (item.id || i), title, "");
        });
      } else if (value && typeof value === "object") {
        visit(value, key, key, key, "");
      } else {
        visit(value, key, "case", "Case", key);
      }
    }
    return groups;
  }

  function sweepValues(raw, current) {
    const tokens = raw.split(",").map(x => x.trim());
    if (tokens.length < 2 || tokens.some(x => !x)) throw Error("Enter at least two comma-separated values.");
    if (typeof current === "string") return tokens;
    if (typeof current === "boolean") {
      if (tokens.some(x => !/^(true|false)$/i.test(x))) throw Error("Enter true or false.");
      return tokens.map(x => x.toLowerCase() === "true");
    }
    const values = tokens.map(Number);
    if (!values.every(Number.isFinite)) throw Error("Enter finite numbers separated by commas.");
    return values;
  }

  function sweepLabel(key) {
    const labels = {
      dx: "Spacing Δx", simulationTime: "End Time T", outputTimes: "Output Interval",
      rho0: "Density ρ₀", c0: "Sound Speed c₀", g: "Gravity g", gamma: "EOS Exponent γ",
      deltaPhi: "Diffusion δᵩ", alpha: "Viscosity α", nu0: "Kinematic Viscosity ν₀",
      h: "Smoothing Length h", hFactor: "Coefficient Cₕ", hMode: "Smoothing Length Mode",
      reynolds: "Reynolds Number Re", isph: "ISPH", gpu: "GPU",
    };
    return labels[key] ?? key.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/\b[a-z]/g, c => c.toUpperCase());
  }

  function refreshSweepFields(row, reset = false) {
    const group = row.querySelector(".sweep-group"), param = row.querySelector(".sweep-parameter");
    const groups = sweepFields(state.spec);
    const previousGroup = group.value || "viscosity";
    const previousPath = param.value || "viscosity.alpha";
    group.replaceChildren(...Array.from(groups, ([id, g]) => new Option(id === g.title ? sweepLabel(id) : g.title, id)));
    if (groups.has(previousGroup)) group.value = previousGroup;
    const fields = groups.get(group.value).fields;
    param.replaceChildren(...fields.map(f => new Option(sweepLabel(f.field), f.path)));
    const selected = fields.find(f => f.path === previousPath) || fields[0];
    param.value = selected.path;
    const input = row.querySelector("input");
    if (reset || selected.path !== previousPath) input.value = "";
    const controls = {
      "kernel.type": "selKernel", "kernel.hMode": "selHMode", "viscosity.type": "selViscosity",
      "viscosity.nu0Mode": "selViscNu0Mode",
      "densityDiffusion.type": "selDensityDiff", boundaryMode: "selBoundaryMode",
      shiftingMode: "selShifting", floatType: "selFloatType", timeStepping: "selTimeStepping",
    };
    const menu = controls[selected.path] ? $(controls[selected.path]) : null;
    const choices = menu ? Array.from(menu.options, opt => opt.value) : [];
    if (selected.path === "timeStepping") choices.push("ISPHTimeStepping");
    const hint = typeof selected.value === "boolean" ? "true, false" :
      choices.length ? choices.join(", ") : typeof selected.value === "string" ? "Text values" : "Numbers";
    input.placeholder = hint;
    const viscType = state.spec.viscosity?.type || "ArtificialViscosity";
    const isLaminar = viscType === "Laminar" || viscType === "LaminarSPS";
    const nu0Mode = state.spec.viscosity?.nu0Mode || "nu0";
    const inactive = (selected.path.startsWith("isph.") &&
        (state.spec.timeStepping?.type || state.spec.timeStepping) !== "ISPHTimeStepping") ||
      (selected.path === "kernel.h" && state.spec.kernel.hMode !== "explicit") ||
      (selected.path === "kernel.hFactor" && (state.spec.kernel.hMode || "factor") !== "factor") ||
      (selected.path === "viscosity.nu0" && (!isLaminar || nu0Mode === "reynolds")) ||
      (["viscosity.reynolds", "viscosity.characteristicVelocity", "viscosity.characteristicLength"].includes(selected.path) &&
        (!isLaminar || nu0Mode !== "reynolds"));
    row.querySelector("small").textContent = inactive ? "Activate this setting under Physics before sweeping." :
      "Current value " + (selected.value ?? "automatic") + " · " + hint;
    row.selection = { ...selected, inactive };
  }

  function sweepParameters(rows) {
    const seen = new Set();
    return rows.map(row => {
      const { path, value, inactive } = row.selection;
      if (inactive) throw Error("Activate " + path + " under Physics before sweeping.");
      if (seen.has(path)) throw Error("Select each parameter only once.");
      seen.add(path);
      return { parameter: path, values: sweepValues(row.querySelector("input").value, value) };
    });
  }

  function updateSweepCount() {
    const rows = [...document.querySelectorAll(".sweep-row")];
    if (!rows.length) return;
    rows.forEach((row, i) => {
      row.querySelector("strong").textContent = "Parameter " + (i + 1);
      row.querySelector("button").hidden = rows.length === 1;
    });
    try {
      const parameters = sweepParameters(rows);
      const sizes = parameters.map(p => p.values.length);
      const count = sizes.reduce((n, size) => n * size, 1);
      if (!Number.isSafeInteger(count)) throw Error("Too many combinations.");
      $("sweepCount").textContent = (sizes.length > 1 ? sizes.join(" × ") + " = " : "") + count + " runs";
      return { parameters, count };
    } catch (err) {
      $("sweepCount").textContent = err.message;
      return null;
    }
  }

  function addSweepRow() {
    const row = $("sweepRowTemplate").content.firstElementChild.cloneNode(true);
    const used = new Set([...document.querySelectorAll(".sweep-row")].map(r => r.selection.path));
    $("sweepRows").append(row);
    refreshSweepFields(row);
    if (!used.size && row.selection.path === "viscosity.alpha") row.querySelector("input").value = "0.01, 0.02, 0.05";
    if (used.size) {
      const groups = sweepFields(state.spec);
      const choices = [...groups].flatMap(([group, g]) => g.fields.map(f => ({ group, path: f.path })));
      const next = choices.find(f => f.path === "dx" && !used.has(f.path)) || choices.find(f => !used.has(f.path));
      if (next) {
        row.querySelector(".sweep-group").value = next.group;
        refreshSweepFields(row);
        row.querySelector(".sweep-parameter").value = next.path;
        refreshSweepFields(row, true);
      }
    }
    for (const select of row.querySelectorAll("select")) {
      select.addEventListener("pointerdown", () => refreshSweepFields(row));
      select.addEventListener("change", () => { refreshSweepFields(row, true); updateSweepCount(); });
    }
    row.querySelector("input").addEventListener("input", updateSweepCount);
    row.querySelector("button").addEventListener("click", () => { row.remove(); updateSweepCount(); });
    updateSweepCount();
    return row;
  }

  async function refreshSweeps() {
    const list = $("savedSweeps");
    try {
      const response = await fetch("/api/builder/sweeps", { cache: "no-store" });
      if (!response.ok) throw Error();
      const folders = await response.json();
      list.replaceChildren();
      for (const folder of folders) {
        const link = document.createElement("a");
        link.href = "/sweep.html?folder=" + encodeURIComponent(folder);
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = "Compare " + folder.slice(6) + " ↗";
        const row = document.createElement("div");
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "btn-danger-mini";
        remove.textContent = "Delete";
        remove.setAttribute("aria-label", "Delete comparison " + folder);
        remove.onclick = async () => {
          const { deleteSweep } = await import("./sweep_delete.js");
          if (await deleteSweep(folder)) await refreshSweeps();
        };
        row.append(link, remove);
        list.append(row);
      }
    } catch {
      list.textContent = "Could not load saved sweeps.";
    }
  }

  async function launchInLiveViewer(sweep = null) {
    const btn = $("btnRunLive");
    btn.disabled = true;
    $("btnSweep").disabled = true;
    try {
      const resp = await fetch("/api/builder/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sweep ? { ...state.spec, sweep } : state.spec),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      state.liveRunning = true;
      updateRunStatusPill({ ...data, running: true });
      showToast(
        (sweep ? `Started ${sweep.count} runs. Compare results under Parameter sweep when finished.<br/>` :
          `<strong>Launched ${escapeHtml(data.simulationName)}</strong> (${formatNumber(data.particleCount)} pts) on GPU!<br/>`) +
        `<a href="/" target="_blank" rel="noopener">Open WebGPU Live Viewer in new tab →</a> &nbsp;|&nbsp; <a href="/#builder-draft">Switch to Live Viewer →</a>`,
        "success",
        10000,
      );
      startStatusPolling();
    } catch (err) {
      showToast(`<strong>Launch failed:</strong> ${escapeHtml(err.message)}`, "error", 7000);
    } finally {
      btn.disabled = state.liveRunning;
      $("btnSweep").disabled = state.liveRunning;
    }
  }

  async function cancelSimulation() {
    const btn = $("btnCancelSimulation");
    btn.disabled = true;
    try {
      const resp = await fetch("/api/builder/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ runId: state.liveRunId }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      if (state.liveRunning && data.runId === state.liveRunId) updateRunStatusPill(data);
    } catch (err) {
      btn.disabled = false;
      showToast(escapeHtml(err.message), "error", 5000);
    }
  }

  function updateRunStatusPill({ running, simulationName: simName, lastError, runId, cancelling, cancelled }) {
    state.liveRunId = runId;
    $("btnRunLive").disabled = running;
    $("btnSweep").disabled = running;
    $("btnCancelSimulation").style.display = running ? "" : "none";
    $("btnCancelSimulation").disabled = Boolean(cancelling);
    const pill = $("runStatePill");
    const dot = $("builderDot");
    if (running) {
      pill.textContent = cancelling ? "Cancelling…" : `Running: ${simName || "GPU"}`;
      pill.className = "pill pill-running";
      dot.className = "brand-dot running";
    } else if (lastError) {
      pill.textContent = "Run Error";
      pill.className = "pill pill-error";
      dot.className = "brand-dot error";
    } else {
      pill.textContent = cancelled ? "Cancelled" : "Ready";
      pill.className = "pill pill-idle";
      dot.className = "brand-dot";
    }
  }

  function startStatusPolling() {
    if (state.statusPollTimer) return;
    state.statusPollTimer = setInterval(async () => {
      try {
        const resp = await fetch("/api/builder/status");
        if (!resp.ok) return;
        const st = await resp.json();
        updateRunStatusPill(st);
        if (!st.running) {
          refreshSweeps();
          clearInterval(state.statusPollTimer);
          state.statusPollTimer = null;
          if (state.liveRunning) {
            state.liveRunning = false;
            if (st.cancelled) {
              showToast("Simulation cancelled. Saved frames are available.", "success", 5000);
            } else if (st.lastError) {
              showToast(`<strong>Simulation error:</strong> ${escapeHtml(st.lastError)}`, "error", 9000);
            } else if (st.saveLocation && /[\\/]sweeps[\\/]sweep-/.test(st.saveLocation)) {
              const folder = st.saveLocation.split(/[\\/]/).pop();
              showToast(`Sweep finished! <a target="_blank" rel="noopener" href="/sweep.html?folder=${encodeURIComponent(folder)}">Compare all runs ↗</a>`, "success", 15000);
            } else {
              showToast(`<strong>${escapeHtml(st.simulationName)}</strong> finished! <a href="/">View final frame →</a>`, "success", 7000);
            }
          }
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1500);
  }

  // ---------------------------------------------------------------------------
  // Wire All UI Event Listeners
  // ---------------------------------------------------------------------------
  function setGizmoCoordinates(value) {
    state.gizmoCoordinates = value;
    $("gizmoCoordinates").value = value;
    setTool("select");
  }

  function initGizmo() {
    gizmo = createBuilderGizmo({
      state, ctx, editable, bounds: shapeAxisBounds, translate: translateShape,
      rotate: applyRotateShapeAround, scale: applyScaleShapeAround,
      snapStep: currentSnapStep, redraw: renderCanvas, refresh: refreshAfterGeometryEdit, pushUndo,
      project(pane, [x, y, z]) {
        if (pane.kind === "3d") return project3D(pane, makeOrbitBasis(), x, y, z);
        if (pane.kind === "xy") return worldToScreen(x, y);
        return elevWorldToScreen(pane, pane.kind[0], pane.kind === "xz" ? x : y, z);
      },
    });
    $("gizmoScope").addEventListener("change", (ev) => {
      state.gizmoScope = ev.target.value;
      setTool("select");
    });
    $("gizmoCoordinates").addEventListener("change", ev => setGizmoCoordinates(ev.target.value));
  }

  function initUI() {
    initParameters();
    initPortFields();
    document.addEventListener("click", saveViewerDraft);
    initGizmo();
    // Tool buttons
    document.querySelectorAll(".tool-btn").forEach((btn) => {
      btn.addEventListener("click", () => setTool(btn.dataset.tool));
    });

    // Topbar actions
    $("selTemplate").addEventListener("change", (ev) => {
      const tpl = state.templates.find((t) => t.id === ev.target.value);
      if (tpl) applyTemplate(tpl, true);
    });
    $("btnUndo").addEventListener("click", performUndo);
    $("btnRedo").addEventListener("click", performRedo);
    $("btnFitTop").addEventListener("click", fitToGeometry);
    $("btnFitHud").addEventListener("click", fitToGeometry);
    $("btnZoomIn").addEventListener("click", () => { state.cam.scale = Math.min(8000, state.cam.scale * 1.25); renderCanvas(); });
    $("btnZoomOut").addEventListener("click", () => { state.cam.scale = Math.max(8, state.cam.scale / 1.25); renderCanvas(); });
    $("btnResetOrigin").addEventListener("click", () => { state.cam.cx = 0; state.cam.cy = 0; renderCanvas(); });

    $("btnDiscretize").addEventListener("click", () => scheduleDiscretize(true));
    $("btnExportJl").addEventListener("click", openExportScriptModal);

    async function saveCurrentCase() {
      const defaultName = (state.spec.simulationName || "CustomSPHCase").trim() || "CustomSPHCase";
      try {
        const resp = await fetch("/api/builder/cases/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: defaultName, spec: state.spec }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        showToast(`Saved case "${escapeHtml(data.name)}" (${data.dimensions}D, Δx=${data.dx}).`, "success");
      } catch (err) {
        showToast(`Could not save case: ${escapeHtml(err.message)}`, "error");
      }
    }

    async function refreshSavedCasesList() {
      const list = $("savedCasesList");
      if (!list) return;
      list.innerHTML = `<div class="muted mono" style="font-size:11px;">Loading saved cases…</div>`;
      try {
        const resp = await fetch("/api/builder/cases");
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        const cases = Array.isArray(data.cases) ? data.cases : [];
        if (!cases.length) {
          list.innerHTML = `<div class="muted" style="font-size:12px; padding:8px 0;">No saved cases yet. Click <b>Save</b> in the top bar to save your current case.</div>`;
          return;
        }
        list.innerHTML = "";
        for (const c of cases) {
          const row = document.createElement("div");
          row.style.cssText = "display:flex; align-items:center; justify-content:space-between; gap:8px; padding:8px 10px; border:1px solid var(--border, #2a3342); border-radius:6px; background:rgba(255,255,255,0.02);";
          const info = document.createElement("div");
          info.innerHTML = `<div style="font-weight:600; font-size:12.5px;">${escapeHtml(c.name || c.id)}</div>` +
            `<div class="mono muted" style="font-size:10.5px;">${c.dimensions}D · Δx=${c.dx} · ${c.shapeCount} shapes${c.savedAt ? " · " + escapeHtml(c.savedAt) : ""}</div>`;
          const actions = document.createElement("div");
          actions.style.cssText = "display:flex; gap:6px; flex-shrink:0;";
          const btnOpen = document.createElement("button");
          btnOpen.className = "btn btn-accent";
          btnOpen.textContent = "Open";
          btnOpen.addEventListener("click", async () => {
            try {
              const r = await fetch("/api/builder/cases/open", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ id: c.id }),
              });
              const d = await r.json();
              if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
              applyTemplate({ spec: d.spec }, true);
              $("savedCasesModal").classList.add("hidden");
              showToast(`Opened saved case "${escapeHtml(d.name)}".`, "success");
            } catch (err) {
              showToast(`Could not open case: ${escapeHtml(err.message)}`, "error");
            }
          });
          const btnDel = document.createElement("button");
          btnDel.className = "btn";
          btnDel.textContent = "✕";
          btnDel.title = "Delete saved case";
          btnDel.addEventListener("click", async () => {
            try {
              const r = await fetch("/api/builder/cases", {
                method: "DELETE",
                headers: { "Content-Type": "application/json", "x-builder-delete": "1" },
                body: JSON.stringify({ id: c.id }),
              });
              const d = await r.json();
              if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
              refreshSavedCasesList();
            } catch (err) {
              showToast(`Could not delete case: ${escapeHtml(err.message)}`, "error");
            }
          });
          actions.append(btnOpen, btnDel);
          row.append(info, actions);
          list.appendChild(row);
        }
      } catch (err) {
        list.innerHTML = `<div class="muted" style="font-size:12px;">Could not load saved cases: ${escapeHtml(err.message)}</div>`;
      }
    }

    $("btnSaveCase")?.addEventListener("click", saveCurrentCase);
    $("btnOpenCase")?.addEventListener("click", () => {
      $("savedCasesModal")?.classList.remove("hidden");
      refreshSavedCasesList();
    });
    $("btnCloseSavedCases")?.addEventListener("click", () => $("savedCasesModal")?.classList.add("hidden"));

    const MAX_BATCH_SELECT = 5;
    const batchSelectionsByCategory = {
      isph: new Set(),
      wcsph_salih: new Set(),
    };
    const BATCH_MODE_META = {
      isph: {
        label: "ISPH",
        title: "ISPH Cases · List-Group Selector",
        subtitle: "Select 1 to 5 pre-configured ISPH cases across groups (no manual WCSPH ↔ ISPH switching)",
        cliHint: "gpu_version/example/ISPH/RunISPH.jl",
        stripPrefix: /^ISPH\s*·\s*/,
      },
      wcsph_salih: {
        label: "Improved WCSPH (SalihBC)",
        title: "Improved WCSPH (SalihBC) · List-Group Selector",
        subtitle: "Select 1 to 5 pre-configured SalihBC + ConservativePressure WCSPH cases across groups",
        cliHint: "gpu_version/example/WCSPH/RunWCSPH.jl",
        stripPrefix: /^WCSPH\s*\(SalihBC\)\s*·\s*/,
      },
    };
    let activeBatchCategory = "isph";

    function currentBatchSet() {
      return batchSelectionsByCategory[activeBatchCategory] || batchSelectionsByCategory.isph;
    }

    function updateIsphBatchControls() {
      const selSet = currentBatchSet();
      const n = selSet.size;
      const badge = $("isphBatchCountBadge");
      if (badge) badge.textContent = `${n} / ${MAX_BATCH_SELECT} selected`;
      const btnLoad = $("btnLoadSingleIsph");
      if (btnLoad) btnLoad.disabled = n !== 1;
      const btnRun = $("btnRunIsphBatch");
      if (btnRun) btnRun.disabled = n < 1 || n > MAX_BATCH_SELECT || state.liveRunning;
      const host = $("isphListGroupContainer");
      if (host && host.querySelectorAll) {
        for (const cb of host.querySelectorAll("input[type='checkbox'][data-isph-id]")) {
          const checked = selSet.has(cb.dataset.isphId);
          cb.checked = checked;
          cb.disabled = !checked && n >= MAX_BATCH_SELECT;
          cb.closest(".isph-list-item")?.classList.toggle("is-selected", checked);
        }
      }
    }

    function renderIsphListGroup(category = activeBatchCategory) {
      activeBatchCategory = category;
      const meta = BATCH_MODE_META[category] || BATCH_MODE_META.isph;
      const selSet = currentBatchSet();
      if ($("isphBatchModalTitle")) $("isphBatchModalTitle").textContent = meta.title;
      if ($("isphBatchModalSubtitle")) $("isphBatchModalSubtitle").textContent = meta.subtitle;
      if ($("isphBatchCliHint")) $("isphBatchCliHint").textContent = meta.cliHint;

      const host = $("isphListGroupContainer");
      if (!host) return;
      host.innerHTML = "";
      const itemsAll = state.templates.filter((t) => t.category === category);
      if (!itemsAll.length) {
        host.innerHTML = `<div class="muted" style="font-size:12px;">No ${escapeHtml(meta.label)} presets loaded from server.</div>`;
        updateIsphBatchControls();
        return;
      }
      const groups = new Map();
      for (const tpl of itemsAll) {
        const g = tpl.group || `${meta.label} Cases`;
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push(tpl);
      }
      for (const [groupName, items] of groups.entries()) {
        const header = document.createElement("div");
        header.className = "isph-list-group-header";
        header.textContent = `${groupName} (${items.length})`;
        host.appendChild(header);
        for (const tpl of items) {
          const row = document.createElement("label");
          row.className = "isph-list-item";
          if (selSet.has(tpl.id)) row.classList.add("is-selected");
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.dataset.isphId = tpl.id;
          cb.checked = selSet.has(tpl.id);
          cb.addEventListener("change", () => {
            if (cb.checked) {
              if (selSet.size >= MAX_BATCH_SELECT) {
                cb.checked = false;
                showToast(`Select up to ${MAX_BATCH_SELECT} ${meta.label} cases at a time.`, "warn");
                return;
              }
              selSet.add(tpl.id);
            } else {
              selSet.delete(tpl.id);
            }
            updateIsphBatchControls();
          });
          const body = document.createElement("div");
          body.className = "isph-list-item-body";
          const cleanTitle = String(tpl.title || tpl.id).replace(meta.stripPrefix, "");
          const dims = tpl.spec?.dimensions || 2;
          body.innerHTML = `<div class="isph-list-item-title">${escapeHtml(cleanTitle)} <span class="mono muted">${dims}D</span></div>` +
            `<div class="isph-list-item-desc">${escapeHtml(tpl.description || "")}</div>`;
          row.appendChild(cb);
          row.appendChild(body);
          host.appendChild(row);
        }
      }
      updateIsphBatchControls();
    }

    $("btnIsphListGroup")?.addEventListener("click", () => {
      renderIsphListGroup("isph");
      $("isphBatchModal")?.classList.remove("hidden");
    });
    $("btnWcsphListGroup")?.addEventListener("click", () => {
      renderIsphListGroup("wcsph_salih");
      $("isphBatchModal")?.classList.remove("hidden");
    });
    $("btnCloseIsphBatch")?.addEventListener("click", () => $("isphBatchModal")?.classList.add("hidden"));
    $("btnClearIsphBatch")?.addEventListener("click", () => {
      currentBatchSet().clear();
      updateIsphBatchControls();
    });
    $("btnLoadSingleIsph")?.addEventListener("click", () => {
      const selSet = currentBatchSet();
      if (selSet.size !== 1) return;
      const [id] = selSet;
      const tpl = state.templates.find((t) => t.id === id);
      if (tpl) {
        const meta = BATCH_MODE_META[activeBatchCategory] || BATCH_MODE_META.isph;
        $("selTemplate").value = tpl.id;
        applyTemplate(tpl, true);
        $("isphBatchModal")?.classList.add("hidden");
        showToast(`Loaded ${meta.label} case "${escapeHtml(tpl.title)}".`, "success");
      }
    });
    $("btnRunIsphBatch")?.addEventListener("click", async () => {
      const meta = BATCH_MODE_META[activeBatchCategory] || BATCH_MODE_META.isph;
      const selected = Array.from(currentBatchSet())
        .map((id) => state.templates.find((t) => t.id === id))
        .filter(Boolean);
      if (selected.length < 1 || selected.length > MAX_BATCH_SELECT) {
        showToast(`Select 1 to ${MAX_BATCH_SELECT} ${meta.label} cases.`, "warn");
        return;
      }
      const btnRun = $("btnRunIsphBatch");
      btnRun.disabled = true;
      try {
        const cases = selected.map((tpl) => {
          const spec = deepClone(tpl.spec);
          if (spec.geometryParameters || spec.shapes?.some((s) => s.formulas) || spec.probes?.some((p) => p.formulas)) {
            GeometryParameters.resolve(spec);
          }
          return spec;
        });
        const resp = await fetch("/api/builder/run_batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cases }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        applyTemplate(selected[0], true);
        $("isphBatchModal")?.classList.add("hidden");
        state.liveRunning = true;
        updateRunStatusPill({ ...data, running: true });
        showToast(
          `<strong>Launched ${selected.length} ${escapeHtml(meta.label)} case(s)</strong> on GPU!<br/>` +
          `<a href="/" target="_blank" rel="noopener">Open WebGPU Live Viewer in new tab →</a> &nbsp;|&nbsp; <a href="/#builder-draft">Switch to Live Viewer →</a>`,
          "success",
          10000,
        );
        startStatusPolling();
      } catch (err) {
        showToast(`<strong>${escapeHtml(meta.label)} batch launch failed:</strong> ${escapeHtml(err.message)}`, "error", 7000);
      } finally {
        updateIsphBatchControls();
      }
    });
    $("btnExportCaseJson")?.addEventListener("click", () => {
      const name = (state.spec.simulationName || "CustomSPHCase").replace(/[^A-Za-z0-9_-]/g, "_");
      const blob = new Blob([JSON.stringify({ name: state.spec.simulationName || name, spec: state.spec }, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${name}.json`;
      a.click();
      URL.revokeObjectURL(a.href);
    });
    $("btnImportCaseJson")?.addEventListener("click", () => $("inpImportCaseJson")?.click());
    $("inpImportCaseJson")?.addEventListener("change", (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result || "{}"));
          const spec = parsed && typeof parsed === "object" && parsed.spec ? parsed.spec : parsed;
          if (!spec || typeof spec !== "object" || !Array.isArray(spec.shapes)) {
            throw new Error("Invalid case JSON (missing 'shapes' array)");
          }
          applyTemplate({ spec }, true);
          $("savedCasesModal")?.classList.add("hidden");
          showToast(`Imported case "${escapeHtml(spec.simulationName || file.name)}".`, "success");
        } catch (err) {
          showToast(`Could not import case JSON: ${escapeHtml(err.message)}`, "error");
        }
        ev.target.value = "";
      };
      reader.readAsText(file);
    });
    $("btnRunLive").addEventListener("click", () => launchInLiveViewer());
    $("sweepAllGPUs").addEventListener("change", () => {
      $("sweepGpuHint").textContent = $("sweepAllGPUs").checked
        ? "One run per GPU. Live preview follows the first GPU. Compare all results after completion."
        : "Runs sequentially. Results stay in output/sweeps.";
    });
    addSweepRow();
    $("addSweepRow").addEventListener("click", addSweepRow);
    $("btnSweep").addEventListener("click", () => {
      for (const row of document.querySelectorAll(".sweep-row")) refreshSweepFields(row);
      const sweep = updateSweepCount();
      if (!sweep) return;
      const allGPUs = $("sweepAllGPUs").checked;
      if (allGPUs && (state.spec.gpu?.dualGPU || sweep.parameters.some(p => p.parameter === "gpu.dualGPU"))) {
        showToast("Disable Dual-GPU in the GPU tab to assign one run to each device.", "error");
        return;
      }
      launchInLiveViewer({ ...sweep, allGPUs });
    });
    $("btnCancelSimulation").addEventListener("click", cancelSimulation);
    $("btnDeleteSelected").addEventListener("click", deleteSelected);

    // Auto-Tune modal (Speed / Precision, <= 10s)
    let builderTunerPromise = null;
    $("btnAutoTune").addEventListener("click", async () => {
      if (!builderTunerPromise) {
        builderTunerPromise = import("/tuner_modal.js").then(({ initTunerModal }) =>
          initTunerModal({
            runTune: async (mode, opts = {}) => {
              const resp = await fetch("/api/builder/tune", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  spec: state.spec,
                  mode,
                  enforceTimeBudget: opts.enforceTimeBudget ?? true,
                  maxSeconds: opts.maxSeconds ?? 10.0,
                }),
              });
              const data = await resp.json();
              if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
              return data;
            },
            onApply: (res) => {
              const sug = res?.suggestedParams || {};
              if (sug.timeStepping) {
                setTimeStepping(sug.timeStepping);
                syncAllUIFromSpec();
                scheduleDiscretize();
              }
              state.spec.gpu = state.spec.gpu || {};
              if (sug.GPUCellSubdivision != null) {
                state.spec.gpu.cellSubdivision = sug.GPUCellSubdivision;
                $("inpCellSub").value = sug.GPUCellSubdivision;
              }
              if (sug.GPUXCellSubdivision != null) {
                state.spec.gpu.xCellSubdivision = sug.GPUXCellSubdivision;
                $("inpXCellSub").value = sug.GPUXCellSubdivision;
              }
              if (sug.GPUUseGraph != null) {
                state.spec.gpu.useGraph = !!sug.GPUUseGraph;
                $("chkUseGraph").checked = !!sug.GPUUseGraph;
              }
              if (sug.GPUDoublePosition != null) {
                state.spec.gpu.doublePosition = !!sug.GPUDoublePosition;
                $("chkDoublePos").checked = !!sug.GPUDoublePosition;
              }
              if (sug.GPUOriginShift != null) {
                state.spec.gpu.originShift = !!sug.GPUOriginShift;
                $("chkOriginShift").checked = !!sug.GPUOriginShift;
              }
            },
          })
        );
      }
      const modal = await builderTunerPromise;
      modal.open();
    });

    // Grid & Preview options
    $("chkSnap").addEventListener("change", (e) => { state.snapEnabled = e.target.checked; updateSnapStatus(); });
    $("selSnapStep").addEventListener("change", (e) => { state.snapMode = e.target.value; updateSnapStatus(); });
    $("showGuides").addEventListener("change", () => { renderGuideTransform(); renderCanvas(); });
    $("chkAutoDiscretize").addEventListener("change", (e) => { state.autoDiscretize = e.target.checked; });
    $("selColorMode").addEventListener("change", (e) => {
      state.colorMode = e.target.value;
      if (state.colorMode === "completeness") scheduleDiscretize(true);
      else updateSupportLegend(null);
      $("pressureLegend").classList.toggle("hidden", state.colorMode !== "pressure" || !state.discretization || !state.discretization.totalParticles);
      renderCanvas();
    });
    $("chkShowOutlines").addEventListener("change", (e) => { state.showOutlines = e.target.checked; renderCanvas(); });
    $("stlDisplay").addEventListener("change", renderCanvas);
    $("chkShowParticles").addEventListener("change", (e) => { state.showParticles = e.target.checked; updateSupportLegend(state.discretization); renderCanvas(); });
    $("chkShowGhosts").addEventListener("change", (e) => { state.showGhosts = e.target.checked; renderCanvas(); });
    $("chkShowProbes").addEventListener("change", (e) => { state.showProbes = e.target.checked; renderCanvas(); });
    $("chkHighlightShapes").addEventListener("change", (e) => { state.highlightShapes = e.target.checked; renderCanvas(); });
    $("sldDotSize").addEventListener("input", (e) => {
      state.dotSize = Number(e.target.value) || 3;
      $("lblDotSize").textContent = `${state.dotSize.toFixed(1)} px`;
      renderCanvas();
    });

    // Warning badge click shows all warnings in a toast
    $("stWarnBadge").addEventListener("click", () => {
      const warns = (state.discretization && state.discretization.warnings) || [];
      if (!warns.length) return;
      showToast(`<strong>Warnings:</strong><br/>• ${warns.map(escapeHtml).join("<br/>• ")}`, "warn", 8000);
    });

    // Script modal controls
    $("btnCloseModal").addEventListener("click", () => $("scriptModal").classList.add("hidden"));
    $("scriptModal").addEventListener("click", (ev) => {
      if (ev.target === $("scriptModal")) $("scriptModal").classList.add("hidden");
    });

    // 3D View Switcher & Orbit Presets
    document.querySelectorAll("#viewModeBar .view-btn").forEach((btn) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.view));
    });
    document.querySelectorAll("#orbitPresetBar .orbit-btn").forEach((btn) => {
      btn.addEventListener("click", () => setOrbitPreset(btn.dataset.orbit));
    });

    // 3D Default Z-Range inputs
    $("inpDefZMin").addEventListener("change", () => {
      const v = Number($("inpDefZMin").value);
      if (Number.isFinite(v)) state.defaultZMin = v;
    });
    $("inpDefZMax").addEventListener("change", () => {
      const v = Number($("inpDefZMax").value);
      if (Number.isFinite(v)) state.defaultZMax = v;
    });
    $("inpDefProbeZ").addEventListener("change", () => {
      const v = Number($("inpDefProbeZ").value);
      if (Number.isFinite(v)) state.defaultProbeZ = v;
    });

    // Quick 3D Builders
    const closeTank3d = () => $("tank3dModal").classList.add("hidden");
    $("btnQuickTank3D").addEventListener("click", () => {
      const dx = Number(state.spec.dx) || 0.04;
      $("t3dThick").value = roundCoord(Math.max(2 * dx, 0.04));
      $("tank3dModal").classList.remove("hidden");
    });
    $("btnCloseTank3d").addEventListener("click", closeTank3d);
    $("btnCancelTank3d").addEventListener("click", closeTank3d);
    $("tank3dModal").addEventListener("click", (ev) => {
      if (ev.target === $("tank3dModal")) closeTank3d();
    });
    $("t3dAddWater").addEventListener("change", () => {
      $("t3dWaterFields").classList.toggle("hidden", !$("t3dAddWater").checked);
    });
    $("btnCreateTank3d").addEventListener("click", () => {
      const x0 = Number($("t3dX").value) || 0;
      const y0 = Number($("t3dY").value) || 0;
      const w = Math.max(0.05, Number($("t3dW").value) || 1.6);
      const l = Math.max(0.05, Number($("t3dL").value) || 0.8);
      const h = Math.max(0.05, Number($("t3dH").value) || 0.6);
      const t = Math.max(0.01, Number($("t3dThick").value) || 0.08);
      const addWater = $("t3dAddWater").checked;
      const ww = Math.max(0.02, Math.min(w, Number($("t3dWaterW").value) || 0.6));
      const wh = Math.max(0.02, Math.min(h, Number($("t3dWaterH").value) || 0.32));

      pushUndo();
      const floor = makeNewShapeBase("rectangle", "Fixed");
      floor.name = "TankFloor";
      floor.groupMarker = 1;
      floor.x = roundCoord(x0 - t);
      floor.y = roundCoord(y0 - t);
      floor.width = roundCoord(w + 2 * t);
      floor.height = roundCoord(l + 2 * t);
      floor.zMin = roundCoord(-t);
      floor.zMax = 0.0;

      const walls = makeNewShapeBase("polyline", "Fixed");
      walls.name = "TankWalls";
      walls.groupMarker = 1;
      walls.points = [
        [roundCoord(x0), roundCoord(y0)],
        [roundCoord(x0 + w), roundCoord(y0)],
        [roundCoord(x0 + w), roundCoord(y0 + l)],
        [roundCoord(x0), roundCoord(y0 + l)],
      ];
      walls.thickness = roundCoord(t);
      walls.side = "outward";
      walls.closed = true;
      walls.zMin = 0.0;
      walls.zMax = roundCoord(h);

      state.spec.shapes.unshift(walls);
      state.spec.shapes.unshift(floor);

      if (addWater) {
        const water = makeNewShapeBase("rectangle", "Fluid");
        water.name = "WaterBox";
        water.groupMarker = 2;
        water.x = roundCoord(x0);
        water.y = roundCoord(y0);
        water.width = roundCoord(ww);
        water.height = roundCoord(l);
        water.zMin = 0.0;
        water.zMax = roundCoord(wh);
        water.hydrostatic = true;
        state.spec.shapes.push(water);
        state.selection = { kind: "shape", id: water.id };
      } else {
        state.selection = { kind: "shape", id: walls.id };
      }

      closeTank3d();
      fitToGeometry();
      refreshAfterGeometryEdit();
      showToast(`Created 3D Open Tank (${w}×${l}×${h} m)${addWater ? " + Water Box" : ""}.`, "success");
    });

    $("btnQuickWater3D").addEventListener("click", () => {
      pushUndo();
      const s = makeNewShapeBase("rectangle", "Fluid");
      s.name = `WaterBox_${state.spec.shapes.length + 1}`;
      s.x = 0.0;
      s.y = 0.0;
      s.width = 0.6;
      s.height = 0.6;
      s.zMin = Number.isFinite(state.defaultZMin) ? state.defaultZMin : 0.0;
      s.zMax = Number.isFinite(state.defaultZMax) && state.defaultZMax > s.zMin ? state.defaultZMax : s.zMin + 0.32;
      s.hydrostatic = true;
      state.spec.shapes.push(s);
      state.selection = { kind: "shape", id: s.id };
      fitToGeometry();
      refreshAfterGeometryEdit();
    });

    $("btnQuickCyl3D").addEventListener("click", () => {
      pushUndo();
      const type = $("selDrawType").value === "Fluid" ? "Fixed" : $("selDrawType").value;
      const s = makeNewShapeBase("circle", type);
      s.name = `Cylinder_${state.spec.shapes.length + 1}`;
      s.cx = roundCoord(state.cam.cx);
      s.cy = roundCoord(state.cam.cy);
      s.radius = 0.12;
      s.segments = 48;
      s.zMin = Number.isFinite(state.defaultZMin) ? state.defaultZMin : 0.0;
      s.zMax = Number.isFinite(state.defaultZMax) && state.defaultZMax > s.zMin ? state.defaultZMax : s.zMin + 0.4;
      const firstFluidIdx = state.spec.shapes.findIndex((sh) => sh.type === "Fluid");
      if (type !== "Fluid" && firstFluidIdx >= 0) state.spec.shapes.splice(firstFluidIdx, 0, s);
      else state.spec.shapes.push(s);
      state.selection = { kind: "shape", id: s.id };
      fitToGeometry();
      refreshAfterGeometryEdit();
    });

    const inpStlFile = $("inpStlFile");
    const btnImportStl = $("btnImportStl");
    if (btnImportStl && inpStlFile) {
      btnImportStl.addEventListener("click", () => {
        state.stlReplaceTargetId = null;
        inpStlFile.value = "";
        inpStlFile.click();
      });
      inpStlFile.addEventListener("change", async (ev) => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) return;
        try {
          const isOBJ = /\.obj$/i.test(file.name);
          if (!isOBJ && !/\.stl$/i.test(file.name)) throw Error("Export the CAD model as STL or triangulated OBJ.");
          const unitScale = await BuilderSTL.declaredScale(file, isOBJ);
          const mesh = isOBJ ? BuilderSTL.triangulatedOBJ(await file.text()) : file;
          const filename = isOBJ ? file.name.replace(/\.obj$/i, ".stl") : file.name;
          const b64 = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
              const res = String(reader.result || "");
              const comma = res.indexOf(",");
              resolve(comma >= 0 ? res.slice(comma + 1) : res);
            };
            reader.onerror = () => reject(reader.error || new Error("Failed to read STL file"));
            reader.readAsDataURL(mesh);
          });
          const resp = await fetch("/api/builder/upload_stl", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename, contentBase64: b64 }),
          });
          const rawText = await resp.text();
          let data;
          try {
            data = JSON.parse(rawText);
          } catch (_) {
            throw new Error(rawText || `HTTP ${resp.status} ${resp.statusText}`);
          }
          if (!resp.ok) throw new Error(data.error || "STL upload failed");

          BuilderSTL.store(data);
          pushUndo();
          state.spec.dimensions = 3;
          if (state.viewMode === "xy") state.viewMode = "split";
          if ($("stlDisplay").value === "off") $("stlDisplay").value = "surface";

          const targetId = state.stlReplaceTargetId;
          state.stlReplaceTargetId = null;
          if (targetId) {
            const existing = state.spec.shapes.find((sh) => sh.id === targetId);
            if (existing) {
              existing.path = data.path;
              if (unitScale !== null) existing.scale = unitScale;
              existing.stlBounds = data.bounds;
              existing.triangleCount = data.triangleCount;
              existing.checkClosed = data.closed !== false;
            }
          } else {
            const type = $("selDrawType").value === "Fluid" ? "Fixed" : $("selDrawType").value;
            const s = makeNewShapeBase("stl", type);
            const stem = String(data.filename || "STLMesh").replace(/\.[^.]+$/, "");
            s.name = stem || `STL_${state.spec.shapes.length + 1}`;
            s.path = data.path;
            s.scale = unitScale ?? 1.0;
            s.tx = 0.0; s.ty = 0.0; s.tz = 0.0;
            s.rx = 0.0; s.ry = 0.0; s.rz = 0.0;
            s.checkClosed = data.closed !== false;
            s.sampling = "lattice";
            s.layers = null;
            s.iterations = 30;
            s.stlBounds = data.bounds;
            s.triangleCount = data.triangleCount;
            const firstFluidIdx = state.spec.shapes.findIndex((sh) => sh.type === "Fluid");
            if (type !== "Fluid" && firstFluidIdx >= 0) state.spec.shapes.splice(firstFluidIdx, 0, s);
            else state.spec.shapes.push(s);
            state.selection = { kind: "shape", id: s.id };
          }
          syncAllUIFromSpec();
          if (data.warning) {
            showToast(`STL loaded (${data.triangleCount} tris) with warning: ${data.warning}`, "warn", 5000);
          } else {
            showToast(`Loaded ${data.filename} (${data.triangleCount} triangles).`, "success", 3000);
          }
          fitToGeometry();
          refreshAfterGeometryEdit();
        } catch (err) {
          showToast(`STL import failed: ${err.message || err}`, "error", 5000);
        }
      });
    }
    $("btnCopyScript").addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(state.lastScriptText);
        } else {
          const ta = document.createElement("textarea");
          ta.value = state.lastScriptText;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        showToast("Copied Julia script to clipboard.", "success", 2400);
      } catch (err) {
        showToast(`Copy failed: ${escapeHtml(err.message)}`, "error");
      }
    });
    $("btnDownloadScript").addEventListener("click", () => {
      const blob = new Blob([state.lastScriptText], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = state.lastScriptFilename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });

    bindRightSidebarEvents();
    setTool("select");

    const ro = new ResizeObserver(() => resizeCanvas());
    ro.observe(canvasStage);
    resizeCanvas();

    loadTemplates();
    // Check if a run is already active
    refreshSweeps();
    window.addEventListener("focus", refreshSweeps);
    fetch("/api/builder/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((st) => {
        if (st && st.running) {
          state.liveRunning = true;
          updateRunStatusPill(st);
          startStatusPolling();
        }
      })
      .catch(() => {});
  }

  document.addEventListener("DOMContentLoaded", initUI);
})();
