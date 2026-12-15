// Measurement Points Overlay & Full-Simulation Interactive Graphs
// Handles live WebSocket measurement_sample / measurement_history and VTKHDF
// measurementHistory for PressureProbes, VelocityProbes, WaterColumnProbes & FreeSurface.

import { projectWorldToScreen } from "./kernel_probe.js";

const SERIES_PALETTE = [
  "#38bdf8", // sky
  "#34d399", // emerald
  "#fbbf24", // amber
  "#f472b6", // pink
  "#a78bfa", // violet
  "#fb7185", // rose
  "#22d3ee", // cyan
  "#a3e635", // lime
  "#fb923c", // orange
  "#60a5fa", // blue
];

function pushLine(arr, ax, ay, az, bx, by, bz, r, g, b, a) {
  arr.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
}

function pushDiamond(arr, pos, r, col, is3D) {
  const [x, y, z] = pos;
  const [cr, cg, cb, ca] = col;
  if (!is3D) {
    pushLine(arr, x, y + r, z, x + r, y, z, cr, cg, cb, ca);
    pushLine(arr, x + r, y, z, x, y - r, z, cr, cg, cb, ca);
    pushLine(arr, x, y - r, z, x - r, y, z, cr, cg, cb, ca);
    pushLine(arr, x - r, y, z, x, y + r, z, cr, cg, cb, ca);
    pushLine(arr, x - r * 1.4, y, z, x + r * 1.4, y, z, cr, cg, cb, ca * 0.65);
    pushLine(arr, x, y - r * 1.4, z, x, y + r * 1.4, z, cr, cg, cb, ca * 0.65);
    return;
  }
  // 3D Octahedron + crosshair
  const pts = [
    [x + r, y, z], [x - r, y, z],
    [x, y + r, z], [x, y - r, z],
    [x, y, z + r], [x, y, z - r],
  ];
  const eq = [pts[0], pts[2], pts[1], pts[3]];
  for (let i = 0; i < 4; i++) {
    const a = eq[i];
    const b = eq[(i + 1) % 4];
    pushLine(arr, a[0], a[1], a[2], b[0], b[1], b[2], cr, cg, cb, ca);
    pushLine(arr, pts[4][0], pts[4][1], pts[4][2], a[0], a[1], a[2], cr, cg, cb, ca);
    pushLine(arr, pts[5][0], pts[5][1], pts[5][2], a[0], a[1], a[2], cr, cg, cb, ca);
  }
  pushLine(arr, x - r * 1.5, y, z, x + r * 1.5, y, z, cr, cg, cb, ca * 0.55);
  pushLine(arr, x, y - r * 1.5, z, x, y + r * 1.5, z, cr, cg, cb, ca * 0.55);
  pushLine(arr, x, y, z - r * 1.5, x, y, z + r * 1.5, cr, cg, cb, ca * 0.55);
}

function pushHorizontalCircle(arr, center, radius, vAx, is3D, segments, col) {
  const [cx, cy, cz] = center;
  const [cr, cg, cb, ca] = col;
  if (!is3D) {
    // In 2D, horizontal search radius is a line segment perpendicular to vAx
    const hAx = vAx === 1 ? 0 : 1;
    const p0 = [cx, cy, cz];
    const p1 = [cx, cy, cz];
    p0[hAx] -= radius;
    p1[hAx] += radius;
    pushLine(arr, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], cr, cg, cb, ca);
    return;
  }
  const axes = [0, 1, 2].filter((a) => a !== vAx);
  const a0 = axes[0], a1 = axes[1];
  const step = (Math.PI * 2) / segments;
  for (let i = 0; i < segments; i++) {
    const t0 = i * step;
    const t1 = (i + 1) * step;
    const p0 = [cx, cy, cz];
    const p1 = [cx, cy, cz];
    p0[a0] += Math.cos(t0) * radius;
    p0[a1] += Math.sin(t0) * radius;
    p1[a0] += Math.cos(t1) * radius;
    p1[a1] += Math.sin(t1) * radius;
    pushLine(arr, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], cr, cg, cb, ca);
  }
}

function fmtCompact(v) {
  if (!Number.isFinite(v)) return "--";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e5 || (a > 0 && a < 1e-3)) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  if (a >= 10) return v.toFixed(2);
  return v.toFixed(3);
}

function fmtPressureShort(pa) {
  if (!Number.isFinite(pa)) return "--";
  if (Math.abs(pa) >= 1000) return `${(pa / 1000).toFixed(2)} kPa`;
  return `${pa.toFixed(1)} Pa`;
}

function niceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  let span = maxVal - minVal;
  if (!(span > 0)) {
    const pad = Math.abs(minVal) > 1e-6 ? Math.abs(minVal) * 0.1 : 1;
    minVal -= pad;
    maxVal += pad;
    span = maxVal - minVal;
  }
  const raw = span / Math.max(targetCount, 2);
  const exp = Math.pow(10, Math.floor(Math.log10(raw)));
  const frac = raw / exp;
  let step;
  if (frac <= 1.2) step = exp;
  else if (frac <= 2.5) step = 2 * exp;
  else if (frac <= 5.5) step = 5 * exp;
  else step = 10 * exp;

  const start = Math.ceil(minVal / step) * step;
  const ticks = [];
  for (let v = start; v <= maxVal + step * 1e-6 && ticks.length < 24; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  if (ticks.length < 2) {
    return [minVal, 0.5 * (minVal + maxVal), maxVal];
  }
  return ticks;
}

function findNearestIndex(arr, target) {
  const n = arr.length;
  if (n === 0) return -1;
  if (n === 1 || target <= arr[0]) return 0;
  if (target >= arr[n - 1]) return n - 1;
  let lo = 0, hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= target) lo = mid;
    else hi = mid;
  }
  return Math.abs(arr[lo] - target) <= Math.abs(arr[hi] - target) ? lo : hi;
}

function toNum(v) {
  if (v === null || v === undefined) return NaN;
  const n = Number(v);
  return Number.isFinite(n) ? n : NaN;
}

function toVec3(v) {
  if (!Array.isArray(v) || v.length < 2) return [NaN, NaN, NaN];
  return [toNum(v[0]), toNum(v[1]), v.length >= 3 ? toNum(v[2]) : 0];
}

function extractVelComponent(vec, comp) {
  if (!Array.isArray(vec)) return NaN;
  const vx = toNum(vec[0]);
  const vy = toNum(vec[1]);
  const vz = vec.length >= 3 ? toNum(vec[2]) : 0;
  if (!Number.isFinite(vx) || !Number.isFinite(vy)) return NaN;
  if (comp === "vx") return vx;
  if (comp === "vy") return vy;
  if (comp === "vz") return Number.isFinite(vz) ? vz : 0;
  return Math.hypot(vx, vy, Number.isFinite(vz) ? vz : 0);
}

export class MeasurementsPanel {
  constructor({ onOverlayChange, onSeekTime }) {
    this.onOverlayChange = onOverlayChange;
    this.onSeekTime = onSeekTime;

    this.simName = "simulation";
    this.dimensions = 3;
    this.measurements = null;
    this.history = this._emptyHistory();

    this.drawerOpen = false;
    this.expanded = false;
    this.drawerHeight = 250;
    this.activeCategory = "pressure"; // pressure | velocity | waterColumn | freeSurface
    this.velComponent = "mag"; // mag | vx | vy | vz
    this.fsMode = "profile"; // profile | timeseries

    this.selectedIndices = {
      pressure: new Set(),
      velocity: new Set(),
      waterColumn: new Set(),
      freeSurface: new Set(),
    };

    this.currentTime = 0;
    this.hoverInfo = null; // { canvasX, canvasY, xVal, sampleIdx, rows }
    this.referenceOverlay = null; // { id, label, x, y }
    this._initReferenceSelector();
    this._plotLayout = null;
    this._bound = false;
  }

  _emptyHistory() {
    return {
      times: [],
      sampled: [],
      pressure: [],
      pressureLocations: [],
      velocity: [],
      velocityLocations: [],
      waterColumn: [],
      waterColumnLocations: [],
      freeSurface: [],
    };
  }

  snapshotState() {
    return {
      simName: this.simName,
      dimensions: this.dimensions,
      measurements: this.measurements,
      history: this.history,
      activeCategory: this.activeCategory,
      selectedIndices: {
        pressure: new Set(this.selectedIndices.pressure),
        velocity: new Set(this.selectedIndices.velocity),
        waterColumn: new Set(this.selectedIndices.waterColumn),
        freeSurface: new Set(this.selectedIndices.freeSurface),
      },
    };
  }

  _syncVelComponentOptions() {
    const is3D = this.dimensions === 3;
    const selVel = document.getElementById("selMeasVelComp");
    if (selVel) {
      const vzOpt = selVel.querySelector('option[value="vz"]');
      if (vzOpt) {
        vzOpt.hidden = !is3D;
        vzOpt.disabled = !is3D;
      }
      if (!is3D && this.velComponent === "vz") {
        this.velComponent = "mag";
        selVel.value = "mag";
      }
    }
  }

  restoreState(snap) {
    if (!snap) return;
    this.simName = snap.simName;
    this.dimensions = snap.dimensions;
    this.measurements = snap.measurements;
    this.history = snap.history || this._emptyHistory();
    this.activeCategory = snap.activeCategory || "pressure";
    if (snap.selectedIndices) {
      this.selectedIndices = {
        pressure: new Set(snap.selectedIndices.pressure),
        velocity: new Set(snap.selectedIndices.velocity),
        waterColumn: new Set(snap.selectedIndices.waterColumn),
        freeSurface: new Set(snap.selectedIndices.freeSurface),
      };
    }
    this._syncVelComponentOptions();
    this._updateBadgesAndTabs();
    this._renderChips();
    this.drawChart();
    this.onOverlayChange(true);
  }

  reset(simName = "simulation", dimensions = 3) {
    this.simName = simName;
    this.dimensions = dimensions;
    this.measurements = null;
    this.history = this._emptyHistory();
    this.selectedIndices = {
      pressure: new Set(),
      velocity: new Set(),
      waterColumn: new Set(),
      freeSurface: new Set(),
    };
    this.hoverInfo = null;
    this._syncVelComponentOptions();
    this._updateBadgesAndTabs();
    this._renderChips();
    this.drawChart();
    this.onOverlayChange(true);
  }

  getTotalProbeCount() {
    const m = this.measurements;
    if (!m) return 0;
    const np = Array.isArray(m.pressureProbes) ? m.pressureProbes.length : 0;
    const nv = Array.isArray(m.velocityProbes) ? m.velocityProbes.length : 0;
    const nw = Array.isArray(m.waterColumnProbes) ? m.waterColumnProbes.length : 0;
    const nf = m.freeSurface ? 1 : 0;
    return np + nv + nw + nf;
  }

  setMetadata(measurements, simName, dimensions) {
    if (simName) this.simName = simName;
    if (dimensions) this.dimensions = dimensions;
    this.measurements = measurements || null;
    this._syncVelComponentOptions();
    this._initDefaultSelections();
    this._pickBestCategory();
    this._updateBadgesAndTabs();
    this._renderChips();
    this.drawChart();
    this.onOverlayChange(true);
  }

  _initDefaultSelections() {
    const m = this.measurements;
    this.selectedIndices.pressure.clear();
    this.selectedIndices.velocity.clear();
    this.selectedIndices.waterColumn.clear();
    this.selectedIndices.freeSurface.clear();
    if (!m) return;
    const np = Array.isArray(m.pressureProbes) ? m.pressureProbes.length : 0;
    for (let i = 0; i < np; i++) this.selectedIndices.pressure.add(i);
    const nv = Array.isArray(m.velocityProbes) ? m.velocityProbes.length : 0;
    for (let i = 0; i < nv; i++) this.selectedIndices.velocity.add(i);
    const nw = Array.isArray(m.waterColumnProbes) ? m.waterColumnProbes.length : 0;
    for (let i = 0; i < nw; i++) this.selectedIndices.waterColumn.add(i);
    if (m.freeSurface && Array.isArray(m.freeSurface.locations)) {
      const nb = m.freeSurface.locations.length;
      if (nb > 0) {
        const count = Math.min(nb, 6);
        for (let k = 0; k < count; k++) {
          const idx = count === 1 ? 0 : Math.round((k * (nb - 1)) / (count - 1));
          this.selectedIndices.freeSurface.add(idx);
        }
      }
    }
  }

  _categoryCount(cat) {
    const m = this.measurements;
    if (!m) return 0;
    if (cat === "pressure") return Array.isArray(m.pressureProbes) ? m.pressureProbes.length : 0;
    if (cat === "velocity") return Array.isArray(m.velocityProbes) ? m.velocityProbes.length : 0;
    if (cat === "waterColumn") return Array.isArray(m.waterColumnProbes) ? m.waterColumnProbes.length : 0;
    if (cat === "freeSurface") return m.freeSurface && Array.isArray(m.freeSurface.locations) ? m.freeSurface.locations.length : 0;
    return 0;
  }

  _pickBestCategory() {
    if (this._categoryCount(this.activeCategory) > 0) return;
    for (const cat of ["pressure", "velocity", "waterColumn", "freeSurface"]) {
      if (this._categoryCount(cat) > 0) {
        this.activeCategory = cat;
        return;
      }
    }
  }

  loadHistory(msg) {
    if (!msg) return;
    if (msg.measurements) {
      this.measurements = msg.measurements;
      this._initDefaultSelections();
    }
    const h = this._emptyHistory();
    const times = Array.isArray(msg.times) ? msg.times.map(toNum) : [];
    const n = times.length;
    h.times = times;
    h.sampled = Array.isArray(msg.sampled) ? msg.sampled.slice(0, n) : new Array(n).fill(true);

    const copyFrameArray = (src, mapper) => {
      if (!Array.isArray(src) || src.length === 0) return [];
      const out = new Array(Math.min(src.length, n));
      for (let i = 0; i < out.length; i++) {
        out[i] = Array.isArray(src[i]) ? src[i].map(mapper) : [];
      }
      return out;
    };

    h.pressure = copyFrameArray(msg.pressure, toNum);
    h.pressureLocations = copyFrameArray(msg.pressureLocations, toVec3);
    h.velocity = copyFrameArray(msg.velocity, toVec3);
    h.velocityLocations = copyFrameArray(msg.velocityLocations, toVec3);
    h.waterColumn = copyFrameArray(msg.waterColumn, toNum);
    h.waterColumnLocations = copyFrameArray(msg.waterColumnLocations, toVec3);
    h.freeSurface = copyFrameArray(msg.freeSurface, toNum);

    this.history = h;

    // Synthesize probe metadata if history arrived before/without simInit.measurements
    if (!this.measurements && n > 0) {
      this._synthesizeMetadataFromHistory();
    }

    this._pickBestCategory();
    this._updateBadgesAndTabs();
    this._renderChips();
    this.drawChart();
    this.onOverlayChange(true);
  }

  _synthesizeMetadataFromHistory() {
    const h = this.history;
    const np = h.pressure[0] ? h.pressure[0].length : 0;
    const nv = h.velocity[0] ? h.velocity[0].length : 0;
    const nw = h.waterColumn[0] ? h.waterColumn[0].length : 0;
    const nf = h.freeSurface[0] ? h.freeSurface[0].length : 0;
    if (np + nv + nw + nf === 0) return;
    this.measurements = {
      verticalAxis: this.dimensions,
      sampleEvery: 1,
      pressureProbes: Array.from({ length: np }, (_, i) => ({
        name: `P${i + 1}`,
        location: (h.pressureLocations[0] && h.pressureLocations[0][i]) || [0, 0, 0],
        moving: false,
      })),
      velocityProbes: Array.from({ length: nv }, (_, i) => ({
        name: `V${i + 1}`,
        location: (h.velocityLocations[0] && h.velocityLocations[0][i]) || [0, 0, 0],
        moving: false,
      })),
      waterColumnProbes: Array.from({ length: nw }, (_, i) => ({
        name: `H${i + 1}`,
        location: (h.waterColumnLocations[0] && h.waterColumnLocations[0][i]) || [0, 0, 0],
        radius: 0,
      })),
      freeSurface: nf > 0 ? { lower: [0, 0, 0], upper: [1, 1, 1], spacing: 1, shape: [nf], axes: [1], locations: Array.from({ length: nf }, (_, i) => [i, 0, 0]) } : null,
    };
    this._initDefaultSelections();
  }

  pushSample(msg) {
    if (!msg) return;
    const t = toNum(msg.time);
    if (!Number.isFinite(t)) return;
    const h = this.history;
    const replaceLast = h.times.length > 0 && Math.abs(h.times[h.times.length - 1] - t) < 1e-12;
    const idx = replaceLast ? h.times.length - 1 : h.times.length;

    h.times[idx] = t;
    h.sampled[idx] = msg.sampled !== undefined ? Boolean(msg.sampled) : true;
    if (Array.isArray(msg.pressure)) h.pressure[idx] = msg.pressure.map(toNum);
    if (Array.isArray(msg.pressureLocations)) h.pressureLocations[idx] = msg.pressureLocations.map(toVec3);
    if (Array.isArray(msg.velocity)) h.velocity[idx] = msg.velocity.map(toVec3);
    if (Array.isArray(msg.velocityLocations)) h.velocityLocations[idx] = msg.velocityLocations.map(toVec3);
    if (Array.isArray(msg.waterColumn)) h.waterColumn[idx] = msg.waterColumn.map(toNum);
    if (Array.isArray(msg.waterColumnLocations)) h.waterColumnLocations[idx] = msg.waterColumnLocations.map(toVec3);
    if (Array.isArray(msg.freeSurface)) h.freeSurface[idx] = msg.freeSurface.map(toNum);

    if (!this.measurements) {
      this._synthesizeMetadataFromHistory();
      this._pickBestCategory();
      this._updateBadgesAndTabs();
      this._renderChips();
    }

    if (this.drawerOpen) {
      this.drawChart();
    }
    this.onOverlayChange(true);
  }

  setCurrentTime(t) {
    if (!Number.isFinite(t)) return;
    if (Math.abs(this.currentTime - t) < 1e-12) return;
    this.currentTime = t;
    if (this.drawerOpen) {
      this.drawChart();
    }
  }

  toggleDrawer(forceState = null) {
    const next = forceState === null ? !this.drawerOpen : Boolean(forceState);
    if (this.drawerOpen === next) return;
    this.drawerOpen = next;
    const drawer = document.getElementById("measurementsDrawer");
    const btn = document.getElementById("btnMeasurements");
    if (drawer) {
      drawer.classList.toggle("hidden", !next);
      drawer.style.height = `${this.expanded ? 420 : this.drawerHeight}px`;
    }
    if (btn) btn.classList.toggle("active", next);
    if (next) {
      this._updateBadgesAndTabs();
      this._renderChips();
      requestAnimationFrame(() => this.drawChart());
    }
  }

  bindUI() {
    if (this._bound) return;
    this._bound = true;

    const btnToggle = document.getElementById("btnMeasurements");
    if (btnToggle) {
      btnToggle.addEventListener("click", () => this.toggleDrawer());
    }
    const btnClose = document.getElementById("btnMeasClose");
    if (btnClose) {
      btnClose.addEventListener("click", () => this.toggleDrawer(false));
    }
    const btnExpand = document.getElementById("btnMeasExpand");
    if (btnExpand) {
      btnExpand.addEventListener("click", () => {
        this.expanded = !this.expanded;
        const drawer = document.getElementById("measurementsDrawer");
        if (drawer) drawer.style.height = `${this.expanded ? 420 : this.drawerHeight}px`;
        btnExpand.textContent = this.expanded ? "Compact" : "Expand";
        requestAnimationFrame(() => this.drawChart());
      });
    }
    const btnCsv = document.getElementById("btnMeasCsv");
    if (btnCsv) {
      btnCsv.addEventListener("click", () => this.exportCSV());
    }

    // Category tabs
    document.querySelectorAll("[data-meas-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeCategory = btn.dataset.measCat;
        this.hoverInfo = null;
        this._updateBadgesAndTabs();
        this._renderChips();
        this.drawChart();
      });
    });

    // Velocity component selector
    const selVel = document.getElementById("selMeasVelComp");
    if (selVel) {
      selVel.addEventListener("change", (e) => {
        this.velComponent = e.target.value;
        this.drawChart();
      });
    }

    // Free surface mode selector
    const selFs = document.getElementById("selMeasFsMode");
    if (selFs) {
      selFs.addEventListener("change", (e) => {
        this.fsMode = e.target.value;
        this.hoverInfo = null;
        this._renderChips();
        this.drawChart();
      });
    }

    // All / None buttons
    const btnAll = document.getElementById("btnMeasAll");
    if (btnAll) {
      btnAll.addEventListener("click", () => {
        const count = this._categoryCount(this.activeCategory);
        const set = this.selectedIndices[this.activeCategory];
        set.clear();
        const cap = this.activeCategory === "freeSurface" ? Math.min(count, 24) : count;
        for (let i = 0; i < cap; i++) set.add(i);
        this._renderChips();
        this.drawChart();
      });
    }
    const btnNone = document.getElementById("btnMeasNone");
    if (btnNone) {
      btnNone.addEventListener("click", () => {
        this.selectedIndices[this.activeCategory].clear();
        this._renderChips();
        this.drawChart();
      });
    }

    // Drag resize handle on top of drawer
    const handle = document.getElementById("measResizeHandle");
    const drawer = document.getElementById("measurementsDrawer");
    if (handle && drawer) {
      let resizing = false;
      let startY = 0;
      let startH = 250;
      handle.addEventListener("mousedown", (e) => {
        resizing = true;
        startY = e.clientY;
        startH = drawer.getBoundingClientRect().height;
        document.body.style.cursor = "ns-resize";
        e.preventDefault();
      });
      window.addEventListener("mousemove", (e) => {
        if (!resizing) return;
        const maxH = Math.max(200, Math.floor(window.innerHeight * 0.65));
        const nextH = Math.max(165, Math.min(maxH, Math.round(startH - (e.clientY - startY))));
        this.drawerHeight = nextH;
        this.expanded = false;
        drawer.style.height = `${nextH}px`;
        if (btnExpand) btnExpand.textContent = "Expand";
        this.drawChart();
      });
      window.addEventListener("mouseup", () => {
        if (!resizing) return;
        resizing = false;
        document.body.style.cursor = "";
      });
    }

    // Chart hover & click-to-seek
    const canvas = document.getElementById("measChartCanvas");
    if (canvas) {
      canvas.addEventListener("mousemove", (e) => this._handleChartHover(e, canvas));
      canvas.addEventListener("mouseleave", () => {
        this.hoverInfo = null;
        const tip = document.getElementById("measTooltip");
        if (tip) tip.classList.add("hidden");
        this.drawChart();
      });
      canvas.addEventListener("click", (e) => this._handleChartClick(e, canvas));

      const ro = new ResizeObserver(() => {
        if (this.drawerOpen) this.drawChart();
      });
      ro.observe(canvas);
    }
  }

  _updateBadgesAndTabs() {
    if (typeof document === "undefined") return;
    const total = this.getTotalProbeCount();
    const badge = document.getElementById("measCountBadge");
    if (badge) {
      badge.textContent = String(total);
      badge.classList.toggle("hidden", total === 0);
    }

    document.querySelectorAll("[data-meas-cat]").forEach((btn) => {
      const cat = btn.dataset.measCat;
      const cnt = this._categoryCount(cat);
      btn.classList.toggle("active", cat === this.activeCategory);
      btn.classList.toggle("empty", cnt === 0);
      const span = btn.querySelector(".cat-cnt");
      if (span) span.textContent = cnt > 0 ? `(${cnt})` : "";
    });

    const velWrap = document.getElementById("measVelCompWrap");
    if (velWrap) velWrap.classList.toggle("hidden", this.activeCategory !== "velocity");
    const fsWrap = document.getElementById("measFsModeWrap");
    if (fsWrap) fsWrap.classList.toggle("hidden", this.activeCategory !== "freeSurface");
  }

  _probeNamesForCategory(cat) {
    const m = this.measurements;
    if (!m) return [];
    if (cat === "pressure") return (m.pressureProbes || []).map((p, i) => p.name || `P${i + 1}`);
    if (cat === "velocity") return (m.velocityProbes || []).map((p, i) => p.name || `V${i + 1}`);
    if (cat === "waterColumn") return (m.waterColumnProbes || []).map((p, i) => p.name || `H${i + 1}`);
    if (cat === "freeSurface" && m.freeSurface && Array.isArray(m.freeSurface.locations)) {
      const axes = m.freeSurface.axes || [1];
      const ax0 = (axes[0] || 1) - 1;
      return m.freeSurface.locations.map((loc, i) => {
        const horizOnly = Array.isArray(loc) && loc.length === axes.length && loc.length < this.dimensions;
        const coordVal = Array.isArray(loc) ? (horizOnly ? loc[0] : loc[ax0]) : NaN;
        const coord = Number.isFinite(coordVal) ? coordVal.toFixed(2) : i;
        return `Bin ${i + 1} (${coord})`;
      });
    }
    return [];
  }

  _renderChips() {
    if (typeof document === "undefined") return;
    const container = document.getElementById("measChips");
    if (!container) return;
    container.innerHTML = "";
    const cat = this.activeCategory;
    if (cat === "freeSurface" && this.fsMode === "profile") {
      const span = document.createElement("span");
      span.className = "muted mono";
      span.style.fontSize = "11px";
      const nb = this._categoryCount("freeSurface");
      span.textContent = nb > 0
        ? `Spatial profile across ${nb} bins (shaded: min–max envelope across entire run)`
        : "No free-surface bins configured";
      container.appendChild(span);
      return;
    }

    const names = this._probeNamesForCategory(cat);
    const set = this.selectedIndices[cat];
    if (names.length === 0) {
      const span = document.createElement("span");
      span.className = "muted";
      span.style.fontSize = "11px";
      span.textContent = "No probes in this category";
      container.appendChild(span);
      return;
    }

    const maxChips = cat === "freeSurface" ? Math.min(names.length, 32) : names.length;
    for (let i = 0; i < maxChips; i++) {
      const chip = document.createElement("button");
      const active = set.has(i);
      const color = SERIES_PALETTE[i % SERIES_PALETTE.length];
      chip.className = "meas-chip" + (active ? " active" : "");
      chip.innerHTML = `<i class="chip-dot" style="background:${color}"></i><span>${names[i]}</span>`;
      chip.addEventListener("click", () => {
        if (set.has(i)) set.delete(i);
        else set.add(i);
        chip.classList.toggle("active", set.has(i));
        this.drawChart();
      });
      container.appendChild(chip);
    }
  }

  // ---------------------------------------------------------------------------
  // Series Extraction for Canvas2D Chart
  // ---------------------------------------------------------------------------
  _buildActiveSeries() {
    const cat = this.activeCategory;
    const h = this.history;
    const times = h.times;
    const names = this._probeNamesForCategory(cat);
    const selected = Array.from(this.selectedIndices[cat]).sort((a, b) => a - b);

    if (cat === "freeSurface" && this.fsMode === "profile") {
      const fs = this.measurements && this.measurements.freeSurface;
      const locs = fs && Array.isArray(fs.locations) ? fs.locations : [];
      const nb = locs.length;
      const axes = fs && Array.isArray(fs.axes) && fs.axes.length > 0 ? fs.axes : [1];
      const ax0 = axes[0] - 1;
      const xVals = locs.map((loc, i) => {
        if (!Array.isArray(loc)) return i;
        const horizOnly = loc.length === axes.length && loc.length < this.dimensions;
        const val = horizOnly ? loc[0] : loc[ax0];
        return Number.isFinite(val) ? val : i;
      });
      const sIdx = findNearestIndex(times, this.currentTime);
      const curRow = sIdx >= 0 && h.freeSurface[sIdx] ? h.freeSurface[sIdx] : [];
      const minEnv = new Array(nb).fill(Infinity);
      const maxEnv = new Array(nb).fill(-Infinity);
      for (let f = 0; f < h.freeSurface.length; f++) {
        const row = h.freeSurface[f];
        if (!row) continue;
        for (let b = 0; b < nb; b++) {
          const v = row[b];
          if (Number.isFinite(v)) {
            if (v < minEnv[b]) minEnv[b] = v;
            if (v > maxEnv[b]) maxEnv[b] = v;
          }
        }
      }
      return {
        mode: "profile",
        xLabel: "Horizontal coordinate (m)",
        yLabel: "Free Surface Elevation (m)",
        unit: "m",
        xVals,
        series: [{
          name: sIdx >= 0 ? `Surface @ t=${times[sIdx].toFixed(3)}s` : "Free Surface",
          color: "#22d3ee",
          values: Array.from({ length: nb }, (_, b) => (b < curRow.length ? curRow[b] : NaN)),
          minEnv: minEnv.map((v) => (Number.isFinite(v) ? v : NaN)),
          maxEnv: maxEnv.map((v) => (Number.isFinite(v) ? v : NaN)),
        }],
      };
    }

    let yLabel = "Value";
    let unit = "";
    if (cat === "pressure") { yLabel = "Pressure (Pa)"; unit = "Pa"; }
    else if (cat === "velocity") {
      const compLabel = { mag: "Speed ‖v‖", vx: "Velocity Vx", vy: "Velocity Vy", vz: "Velocity Vz" }[this.velComponent] || "Speed";
      yLabel = `${compLabel} (m/s)`;
      unit = "m/s";
    } else if (cat === "waterColumn") { yLabel = "Water Column Height (m)"; unit = "m"; }
    else if (cat === "freeSurface") { yLabel = "Free Surface Elevation (m)"; unit = "m"; }

    const nT = times.length;
    const series = [];
    for (const pIdx of selected) {
      const vals = new Array(nT);
      for (let f = 0; f < nT; f++) {
        if (cat === "pressure") {
          vals[f] = h.pressure[f] && pIdx < h.pressure[f].length ? h.pressure[f][pIdx] : NaN;
        } else if (cat === "velocity") {
          vals[f] = h.velocity[f] && pIdx < h.velocity[f].length ? extractVelComponent(h.velocity[f][pIdx], this.velComponent) : NaN;
        } else if (cat === "waterColumn") {
          vals[f] = h.waterColumn[f] && pIdx < h.waterColumn[f].length ? h.waterColumn[f][pIdx] : NaN;
        } else if (cat === "freeSurface") {
          vals[f] = h.freeSurface[f] && pIdx < h.freeSurface[f].length ? h.freeSurface[f][pIdx] : NaN;
        }
      }
      series.push({
        probeIdx: pIdx,
        name: names[pIdx] || `#${pIdx + 1}`,
        color: SERIES_PALETTE[pIdx % SERIES_PALETTE.length],
        values: vals,
      });
    }

    return {
      mode: "timeseries",
      xLabel: "Simulation Time (s)",
      yLabel,
      unit,
      xVals: times,
      series,
    };
  }

  // ---------------------------------------------------------------------------
  // High-DPI Canvas2D Scientific Chart Renderer
  // ---------------------------------------------------------------------------
  drawChart() {
    if (typeof document === "undefined") return;
    const canvas = document.getElementById("measChartCanvas");
    if (!canvas || !this.drawerOpen) return;
    const ctx = canvas.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(100, Math.floor(canvas.clientWidth));
    const h = Math.max(60, Math.floor(canvas.clientHeight));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const data = this._buildActiveSeries();
    const xVals = data.xVals;
    const series = data.series;

    const padL = 62;
    const padR = 16;
    const padT = 14;
    const padB = 28;
    const plotW = Math.max(20, w - padL - padR);
    const plotH = Math.max(20, h - padT - padB);

    // Background plot area
    ctx.fillStyle = "rgba(10, 15, 24, 0.72)";
    ctx.fillRect(padL, padT, plotW, plotH);
    ctx.strokeStyle = "rgba(35, 48, 71, 0.9)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

    if (xVals.length === 0 || series.length === 0) {
      ctx.fillStyle = "#8ea0bb";
      ctx.font = "12px 'Segoe UI', system-ui, sans-serif";
      ctx.textAlign = "center";
      const msg = this.getTotalProbeCount() === 0
        ? "No measurement probes configured for this simulation."
        : (xVals.length === 0 ? "Waiting for measurement samples…" : "Select one or more probes above to plot.");
      ctx.fillText(msg, padL + plotW * 0.5, padT + plotH * 0.5 + 4);
      ctx.restore();
      this._plotLayout = null;
      this._renderStatsTable(data, -1);
      return;
    }

    // Compute X & Y bounds
    let xMin = Infinity, xMax = -Infinity;
    for (let i = 0; i < xVals.length; i++) {
      if (Number.isFinite(xVals[i])) {
        if (xVals[i] < xMin) xMin = xVals[i];
        if (xVals[i] > xMax) xMax = xVals[i];
      }
    }
    if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) { xMin = 0; xMax = 1; }
    if (xMax - xMin < 1e-12) { xMax = xMin + 1; }

    let yMin = Infinity, yMax = -Infinity;
    for (const s of series) {
      for (let i = 0; i < s.values.length; i++) {
        const v = s.values[i];
        if (Number.isFinite(v)) {
          if (v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
      }
      if (s.minEnv) {
        for (let i = 0; i < s.minEnv.length; i++) {
          if (Number.isFinite(s.minEnv[i]) && s.minEnv[i] < yMin) yMin = s.minEnv[i];
          if (Number.isFinite(s.maxEnv[i]) && s.maxEnv[i] > yMax) yMax = s.maxEnv[i];
        }
      }
    }
    const refOv = this.referenceOverlay;
    if (refOv && Array.isArray(refOv.y) && refOv.y.length > 0) {
      for (let i = 0; i < refOv.y.length; i++) {
        const v = refOv.y[i];
        if (Number.isFinite(v)) {
          if (v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
      }
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = 0; yMax = 1; }
    const ySpan = yMax - yMin;
    if (ySpan < 1e-12) {
      const pad = Math.abs(yMin) > 1e-6 ? Math.abs(yMin) * 0.1 : 0.5;
      yMin -= pad;
      yMax += pad;
    } else {
      yMin -= ySpan * 0.08;
      yMax += ySpan * 0.08;
    }

    const mapX = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const mapY = (y) => padT + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

    this._plotLayout = { padL, padR, padT, padB, plotW, plotH, xMin, xMax, yMin, yMax, data };

    // Gridlines & ticks
    const yTicks = niceTicks(yMin, yMax, Math.max(3, Math.floor(plotH / 34)));
    const xTicks = niceTicks(xMin, xMax, Math.max(4, Math.floor(plotW / 95)));

    ctx.font = "10px 'Cascadia Code', Consolas, monospace";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;

    // Horizontal Y grid + labels
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yt of yTicks) {
      const py = mapY(yt);
      if (py < padT - 1 || py > padT + plotH + 1) continue;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
      ctx.fillStyle = "#8ea0bb";
      ctx.fillText(fmtCompact(yt), padL - 6, py);
    }

    // Zero baseline emphasis if in range
    if (yMin < 0 && yMax > 0) {
      const py0 = mapY(0);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.30)";
      ctx.beginPath();
      ctx.moveTo(padL, py0);
      ctx.lineTo(padL + plotW, py0);
      ctx.stroke();
    }

    // Vertical X grid + labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
    for (const xt of xTicks) {
      const px = mapX(xt);
      if (px < padL - 1 || px > padL + plotW + 1) continue;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = "#8ea0bb";
      ctx.fillText(fmtCompact(xt), px, padT + plotH + 5);
    }

    // Axis titles
    ctx.fillStyle = "#9fb3cf";
    ctx.font = "600 10px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(data.xLabel, padL + plotW, h - 1);

    ctx.save();
    ctx.translate(11, padT + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(data.yLabel, 0, 0);
    ctx.restore();

    // Clip to plot interior for series rendering
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Optional min-max envelope for Free Surface spatial profile
    if (data.mode === "profile" && series[0].minEnv) {
      const s = series[0];
      ctx.fillStyle = "rgba(34, 211, 238, 0.13)";
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < xVals.length; i++) {
        if (!Number.isFinite(s.maxEnv[i])) continue;
        const px = mapX(xVals[i]), py = mapY(s.maxEnv[i]);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      for (let i = xVals.length - 1; i >= 0; i--) {
        if (!Number.isFinite(s.minEnv[i])) continue;
        ctx.lineTo(mapX(xVals[i]), mapY(s.minEnv[i]));
      }
      if (started) {
        ctx.closePath();
        ctx.fill();
      }
    }

    // Draw each data series
    for (const s of series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < xVals.length; i++) {
        const xv = xVals[i];
        const yv = s.values[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
          penDown = false;
          continue;
        }
        const px = mapX(xv);
        const py = mapY(yv);
        if (!penDown) {
          ctx.moveTo(px, py);
          penDown = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();

      // Single-point markers if only 1 sample exists
      if (xVals.length === 1 && Number.isFinite(s.values[0])) {
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(mapX(xVals[0]), mapY(s.values[0]), 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Draw SPHERIC validation reference overlay (dashed gold curve) + live RMSE/MAE
    if (refOv && Array.isArray(refOv.x) && refOv.x.length > 1) {
      ctx.save();
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < refOv.x.length; i++) {
        const xv = refOv.x[i], yv = refOv.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) { penDown = false; continue; }
        const px = mapX(xv), py = mapY(yv);
        if (!penDown) { ctx.moveTo(px, py); penDown = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(17, 24, 38, 0.82)";
      const tag = `--- Ref: ${refOv.label}`;
      ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
      const tw = ctx.measureText(tag).width + 12;
      ctx.fillRect(padL + plotW - tw - 6, padT + 6, tw, 20);
      ctx.fillStyle = "#fbbf24";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, padL + plotW - 12, padT + 16);
      ctx.restore();
      this._updateReferenceMetrics(xVals, series[0]?.values, refOv);
    } else {
      const mEl = document.getElementById("measRefMetrics");
      if (mEl) mEl.style.display = "none";
    }

    // Current-frame vertical time cursor (time-series mode)
    const curSampleIdx = findNearestIndex(this.history.times, this.currentTime);
    if (data.mode === "timeseries" && this.currentTime >= xMin && this.currentTime <= xMax) {
      const cx = mapX(this.currentTime);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      if (curSampleIdx >= 0) {
        for (const s of series) {
          const v = s.values[curSampleIdx];
          if (!Number.isFinite(v)) continue;
          ctx.fillStyle = s.color;
          ctx.beginPath();
          ctx.arc(cx, mapY(v), 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Hover crosshair
    if (this.hoverInfo && this.hoverInfo.sampleIdx >= 0 && this.hoverInfo.sampleIdx < xVals.length) {
      const hx = mapX(xVals[this.hoverInfo.sampleIdx]);
      ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();

      for (const s of series) {
        const v = s.values[this.hoverInfo.sampleIdx];
        if (!Number.isFinite(v)) continue;
        ctx.fillStyle = "#0b1019";
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(hx, mapY(v), 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    ctx.restore();
    ctx.restore();

    this._renderStatsTable(data, curSampleIdx);
  }

  _handleChartHover(e, canvas) {
    const layout = this._plotLayout;
    const tip = document.getElementById("measTooltip");
    if (!layout) {
      if (tip) tip.classList.add("hidden");
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mx < layout.padL || mx > layout.padL + layout.plotW || my < layout.padT || my > layout.padT + layout.plotH) {
      this.hoverInfo = null;
      if (tip) tip.classList.add("hidden");
      this.drawChart();
      return;
    }
    const xVal = layout.xMin + ((mx - layout.padL) / layout.plotW) * (layout.xMax - layout.xMin);
    const sIdx = findNearestIndex(layout.data.xVals, xVal);
    if (sIdx < 0) return;

    this.hoverInfo = { sampleIdx: sIdx, xVal: layout.data.xVals[sIdx] };
    this.drawChart();

    if (tip) {
      const hdr = layout.data.mode === "profile"
        ? `x = ${fmtCompact(layout.data.xVals[sIdx])} m`
        : `t = ${layout.data.xVals[sIdx].toFixed(4)} s`;
      let rowsHtml = `<div class="tip-head mono">${hdr}</div>`;
      const maxRows = 8;
      const list = layout.data.series;
      for (let i = 0; i < Math.min(list.length, maxRows); i++) {
        const s = list[i];
        const v = s.values[sIdx];
        const valStr = this.activeCategory === "pressure" ? fmtPressureShort(v) : `${fmtCompact(v)} ${layout.data.unit}`;
        rowsHtml += `<div class="tip-row mono"><i style="background:${s.color}"></i><span>${s.name}</span><b>${valStr}</b></div>`;
      }
      if (list.length > maxRows) {
        rowsHtml += `<div class="tip-more">+${list.length - maxRows} more…</div>`;
      }
      tip.innerHTML = rowsHtml;
      tip.classList.remove("hidden");
      const tw = tip.offsetWidth || 150;
      const left = mx + 14 + tw > rect.width ? Math.max(8, mx - tw - 12) : mx + 14;
      const top = Math.max(6, Math.min(rect.height - (tip.offsetHeight || 60) - 6, my - 12));
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    }
  }

  _handleChartClick(e, canvas) {
    const layout = this._plotLayout;
    if (!layout || layout.data.mode !== "timeseries") return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < layout.padL || mx > layout.padL + layout.plotW) return;
    const tVal = layout.xMin + ((mx - layout.padL) / layout.plotW) * (layout.xMax - layout.xMin);
    if (Number.isFinite(tVal) && typeof this.onSeekTime === "function") {
      this.onSeekTime(tVal);
    }
  }

  _renderStatsTable(data, curSampleIdx) {
    if (typeof document === "undefined") return;
    const el = document.getElementById("measStatsRow");
    if (!el) return;
    if (!data || data.series.length === 0 || data.xVals.length === 0) {
      el.innerHTML = "";
      return;
    }
    const items = [];
    for (const s of data.series.slice(0, 12)) {
      let vmin = Infinity, vmax = -Infinity, sum = 0, cnt = 0;
      for (let i = 0; i < s.values.length; i++) {
        const v = s.values[i];
        if (Number.isFinite(v)) {
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
          sum += v;
          cnt++;
        }
      }
      const mean = cnt > 0 ? sum / cnt : NaN;
      const cur = data.mode === "timeseries" && curSampleIdx >= 0 ? s.values[curSampleIdx] : NaN;
      const fmt = (val) => (this.activeCategory === "pressure" ? fmtPressureShort(val) : fmtCompact(val));
      items.push(
        `<div class="meas-stat-pill mono">` +
        `<i style="background:${s.color}"></i><b>${s.name}</b>` +
        `<span>min ${fmt(vmin)}</span>` +
        `<span>max ${fmt(vmax)}</span>` +
        `<span>μ ${fmt(mean)}</span>` +
        (data.mode === "timeseries" ? `<span class="cur">now ${fmt(cur)}</span>` : "") +
        `</div>`
      );
    }
    el.innerHTML = items.join("");
  }

  // ---------------------------------------------------------------------------
  // SPHERIC Validation Reference Overlay & Live RMSE/MAE Comparison
  // ---------------------------------------------------------------------------
  async _initReferenceSelector() {
    if (typeof document === "undefined") return;
    const sel = document.getElementById("measRefSelect");
    if (!sel) return;
    try {
      const resp = await fetch("/api/builder/validation_refs");
      if (!resp.ok) return;
      const data = await resp.json();
      const refs = Array.isArray(data.refs) ? data.refs : [];
      const groups = new Map();
      for (const r of refs) {
        const g = r.group || "SPHERIC Validation";
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push(r);
      }
      sel.innerHTML = `<option value="">Compare Reference…</option>`;
      for (const [gName, items] of groups.entries()) {
        const grp = document.createElement("optgroup");
        grp.label = gName;
        for (const r of items) {
          const opt = document.createElement("option");
          opt.value = r.id;
          opt.textContent = r.label;
          grp.appendChild(opt);
        }
        sel.appendChild(grp);
      }
      sel.addEventListener("change", async () => {
        const id = sel.value;
        if (!id) {
          this.referenceOverlay = null;
          this.drawChart();
          return;
        }
        try {
          const r = await fetch(`/api/builder/validation_ref?id=${encodeURIComponent(id)}`);
          if (!r.ok) return;
          this.referenceOverlay = await r.json();
          this.drawChart();
        } catch (_) {
          this.referenceOverlay = null;
        }
      });
    } catch (_) {
      // Offline / static preview without server
    }
  }

  _updateReferenceMetrics(xVals, yVals, refOv) {
    const mEl = document.getElementById("measRefMetrics");
    if (!mEl) return;
    if (!Array.isArray(yVals) || !refOv || refOv.x.length < 2) {
      mEl.style.display = "none";
      return;
    }
    const rx = refOv.x, ry = refOv.y;
    const rMin = rx[0], rMax = rx[rx.length - 1];
    let sqSum = 0, absSum = 0, count = 0;
    let j = 0;
    for (let i = 0; i < xVals.length; i++) {
      const t = xVals[i], simY = yVals[i];
      if (!Number.isFinite(t) || !Number.isFinite(simY) || t < rMin || t > rMax) continue;
      while (j + 1 < rx.length && rx[j + 1] < t) j++;
      const x0 = rx[j], x1 = rx[Math.min(j + 1, rx.length - 1)];
      const y0 = ry[j], y1 = ry[Math.min(j + 1, ry.length - 1)];
      const refY = (x1 > x0) ? y0 + ((t - x0) / (x1 - x0)) * (y1 - y0) : y0;
      if (!Number.isFinite(refY)) continue;
      const d = simY - refY;
      sqSum += d * d;
      absSum += Math.abs(d);
      count++;
    }
    if (count === 0) {
      mEl.style.display = "none";
      return;
    }
    const rmse = Math.sqrt(sqSum / count);
    const mae = absSum / count;
    mEl.textContent = `RMSE: ${fmtCompact(rmse)} · MAE: ${fmtCompact(mae)}`;
    mEl.style.display = "";
  }

  // ---------------------------------------------------------------------------
  // CSV Export (full simulation measurement history for active category)
  // ---------------------------------------------------------------------------
  exportCSV() {
    const h = this.history;
    const cat = this.activeCategory;
    const names = this._probeNamesForCategory(cat);
    if (h.times.length === 0 || names.length === 0) return;

    const is3D = this.dimensions === 3;
    const cols = ["time", "sampled"];
    if (cat === "velocity") {
      for (const n of names) {
        const safe = n.replace(/,/g, "_");
        if (is3D) {
          cols.push(`${safe}_vx`, `${safe}_vy`, `${safe}_vz`, `${safe}_speed`);
        } else {
          cols.push(`${safe}_vx`, `${safe}_vy`, `${safe}_speed`);
        }
      }
    } else {
      for (const n of names) cols.push(n.replace(/,/g, "_"));
    }

    const lines = [cols.join(",")];
    for (let f = 0; f < h.times.length; f++) {
      const row = [h.times[f], h.sampled[f] ? 1 : 0];
      if (cat === "pressure") {
        const arr = h.pressure[f] || [];
        for (let p = 0; p < names.length; p++) row.push(Number.isFinite(arr[p]) ? arr[p] : "");
      } else if (cat === "velocity") {
        const arr = h.velocity[f] || [];
        for (let p = 0; p < names.length; p++) {
          const v = arr[p] || [NaN, NaN, NaN];
          const spd = extractVelComponent(v, "mag");
          if (is3D) {
            row.push(
              Number.isFinite(v[0]) ? v[0] : "",
              Number.isFinite(v[1]) ? v[1] : "",
              Number.isFinite(v[2]) ? v[2] : "",
              Number.isFinite(spd) ? spd : ""
            );
          } else {
            row.push(
              Number.isFinite(v[0]) ? v[0] : "",
              Number.isFinite(v[1]) ? v[1] : "",
              Number.isFinite(spd) ? spd : ""
            );
          }
        }
      } else if (cat === "waterColumn") {
        const arr = h.waterColumn[f] || [];
        for (let p = 0; p < names.length; p++) row.push(Number.isFinite(arr[p]) ? arr[p] : "");
      } else if (cat === "freeSurface") {
        const arr = h.freeSurface[f] || [];
        for (let p = 0; p < names.length; p++) row.push(Number.isFinite(arr[p]) ? arr[p] : "");
      }
      lines.push(row.join(","));
    }

    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeSim = (this.simName || "sph").replace(/[^a-zA-Z0-9_-]+/g, "_");
    a.href = url;
    a.download = `${safeSim}_${cat}_measurements.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---------------------------------------------------------------------------
  // 3D / 2D Viewport Markers & Projected Labels
  // ---------------------------------------------------------------------------
  _probePos(cat, pIdx, sIdx) {
    const m = this.measurements;
    const h = this.history;
    const is3D = this.dimensions === 3;
    const lift = (loc) => [loc[0] || 0, loc[1] || 0, is3D ? (loc[2] || 0) : 0];
    if (cat === "pressure") {
      if (sIdx >= 0 && h.pressureLocations[sIdx] && h.pressureLocations[sIdx][pIdx]) {
        const l = h.pressureLocations[sIdx][pIdx];
        if (Number.isFinite(l[0]) && Number.isFinite(l[1])) return lift(l);
      }
      const p = m && m.pressureProbes && m.pressureProbes[pIdx];
      return p && p.location ? lift(p.location) : null;
    }
    if (cat === "velocity") {
      if (sIdx >= 0 && h.velocityLocations[sIdx] && h.velocityLocations[sIdx][pIdx]) {
        const l = h.velocityLocations[sIdx][pIdx];
        if (Number.isFinite(l[0]) && Number.isFinite(l[1])) return lift(l);
      }
      const p = m && m.velocityProbes && m.velocityProbes[pIdx];
      return p && p.location ? lift(p.location) : null;
    }
    if (cat === "waterColumn") {
      const p = m && m.waterColumnProbes && m.waterColumnProbes[pIdx];
      return p && p.location ? lift(p.location) : null;
    }
    return null;
  }

  appendOverlayLines(arr, state) {
    if (!state.showMeasurements || !this.measurements) return;
    const m = this.measurements;
    const h = this.history;
    const is3D = state.dimensions === 3;
    const mn = state.domainMin;
    const mx = state.domainMax;
    const maxSpan = Math.max(mx[0] - mn[0], mx[1] - mn[1], is3D ? mx[2] - mn[2] : 0, 1e-6);
    const dx = (state.simInit && state.simInit.constants && state.simInit.constants.dx) || maxSpan * 0.01;
    const rMark = Math.max(maxSpan * 0.015, dx * 1.2, 1e-5);
    const zLift = is3D ? 0 : Math.max(dx * 0.12, 1e-6);
    const sIdx = findNearestIndex(h.times, this.currentTime);
    const vAx = Math.max(0, Math.min(is3D ? 2 : 1, (m.verticalAxis || state.dimensions) - 1));

    // 1. Pressure Probes (sky cyan diamonds + moving trails)
    const pProbes = m.pressureProbes || [];
    for (let i = 0; i < pProbes.length; i++) {
      const pos = this._probePos("pressure", i, sIdx);
      if (!pos) continue;
      if (!is3D) pos[2] = zLift;
      pushDiamond(arr, pos, rMark, [0.22, 0.74, 0.97, 0.95], is3D);

      if (pProbes[i].moving && h.pressureLocations.length > 1) {
        const end = sIdx >= 0 ? sIdx : h.pressureLocations.length - 1;
        for (let k = 1; k <= end; k++) {
          if ((k & 1) === 1) continue; // subtle dashed trail
          const a = h.pressureLocations[k - 1] && h.pressureLocations[k - 1][i];
          const b = h.pressureLocations[k] && h.pressureLocations[k][i];
          if (a && b && Number.isFinite(a[0]) && Number.isFinite(b[0])) {
            pushLine(arr, a[0], a[1], is3D ? a[2] : zLift, b[0], b[1], is3D ? b[2] : zLift, 0.22, 0.74, 0.97, 0.45);
          }
        }
      }
    }

    // 2. Velocity Probes (emerald diamonds + velocity vector arrows + trails)
    const vProbes = m.velocityProbes || [];
    for (let i = 0; i < vProbes.length; i++) {
      const pos = this._probePos("velocity", i, sIdx);
      if (!pos) continue;
      if (!is3D) pos[2] = zLift;
      pushDiamond(arr, pos, rMark, [0.20, 0.83, 0.60, 0.95], is3D);

      if (sIdx >= 0 && h.velocity[sIdx] && h.velocity[sIdx][i]) {
        const vel = h.velocity[sIdx][i];
        const vmag = extractVelComponent(vel, "mag");
        if (Number.isFinite(vmag) && vmag > 1e-5) {
          const arrowLen = Math.min(maxSpan * 0.14, Math.max(rMark * 1.8, vmag * maxSpan * 0.04));
          const scale = arrowLen / vmag;
          const ex = pos[0] + vel[0] * scale;
          const ey = pos[1] + vel[1] * scale;
          const ez = is3D ? pos[2] + (vel[2] || 0) * scale : zLift;
          pushLine(arr, pos[0], pos[1], pos[2], ex, ey, ez, 0.30, 0.98, 0.68, 0.98);
        }
      }

      if (vProbes[i].moving && h.velocityLocations.length > 1) {
        const end = sIdx >= 0 ? sIdx : h.velocityLocations.length - 1;
        for (let k = 1; k <= end; k++) {
          if ((k & 1) === 1) continue;
          const a = h.velocityLocations[k - 1] && h.velocityLocations[k - 1][i];
          const b = h.velocityLocations[k] && h.velocityLocations[k][i];
          if (a && b && Number.isFinite(a[0]) && Number.isFinite(b[0])) {
            pushLine(arr, a[0], a[1], is3D ? a[2] : zLift, b[0], b[1], is3D ? b[2] : zLift, 0.20, 0.83, 0.60, 0.45);
          }
        }
      }
    }

    // 3. Water Column Probes (amber vertical gauge + base radius + surface tick)
    const wProbes = m.waterColumnProbes || [];
    for (let i = 0; i < wProbes.length; i++) {
      const base = this._probePos("waterColumn", i, sIdx);
      if (!base) continue;
      if (!is3D) base[2] = zLift;
      const col = [0.98, 0.75, 0.14, 0.95];
      const rad = Number(wProbes[i].radius) || rMark;
      pushHorizontalCircle(arr, base, rad, vAx, is3D, 24, [0.98, 0.75, 0.14, 0.48]);

      const heightVal = sIdx >= 0 && h.waterColumn[sIdx] ? h.waterColumn[sIdx][i] : NaN;
      const top = [base[0], base[1], base[2]];
      if (Number.isFinite(heightVal) && heightVal >= 0) {
        top[vAx] = base[vAx] + heightVal;
      } else {
        top[vAx] = base[vAx] + maxSpan * 0.12;
      }
      // Vertical ruler stem
      pushLine(arr, base[0], base[1], base[2], top[0], top[1], top[2], col[0], col[1], col[2], Number.isFinite(heightVal) ? 0.95 : 0.40);
      // Surface tick crossbar
      const tickR = rMark * 1.1;
      const tAx = vAx === 0 ? 1 : 0;
      const ta = [top[0], top[1], top[2]], tb = [top[0], top[1], top[2]];
      ta[tAx] -= tickR; tb[tAx] += tickR;
      pushLine(arr, ta[0], ta[1], ta[2], tb[0], tb[1], tb[2], 1.0, 0.90, 0.35, 0.98);
      if (is3D) {
        const oAx = [0, 1, 2].find((a) => a !== vAx && a !== tAx);
        const tc = [top[0], top[1], top[2]], td = [top[0], top[1], top[2]];
        tc[oAx] -= tickR; td[oAx] += tickR;
        pushLine(arr, tc[0], tc[1], tc[2], td[0], td[1], td[2], 1.0, 0.90, 0.35, 0.98);
      }
    }

    // 4. Free Surface (aqua polyline in 2D, wireframe grid in 3D)
    const fs = m.freeSurface;
    if (fs && Array.isArray(fs.locations) && fs.locations.length > 0 && sIdx >= 0 && h.freeSurface[sIdx]) {
      const vals = h.freeSurface[sIdx];
      const locs = fs.locations;
      const axes = Array.isArray(fs.axes) ? fs.axes : (is3D ? [1, 2] : [1]);
      const pts = new Array(locs.length);
      for (let b = 0; b < locs.length; b++) {
        const v = vals[b];
        const loc = locs[b];
        if (!Number.isFinite(v) || !Array.isArray(loc)) {
          pts[b] = null;
          continue;
        }
        let p;
        if (loc.length === axes.length && loc.length < state.dimensions) {
          p = [0, 0, is3D ? 0 : zLift];
          for (let k = 0; k < axes.length; k++) {
            p[axes[k] - 1] = loc[k] || 0;
          }
        } else {
          p = [loc[0] || 0, loc[1] || 0, is3D ? (loc[2] || 0) : zLift];
        }
        p[vAx] = v;
        pts[b] = p;
      }
      const fsCol = [0.13, 0.83, 0.93, 0.88];
      const shape = Array.isArray(fs.shape) ? fs.shape : [locs.length];
      if (shape.length === 2 && shape[0] * shape[1] === locs.length) {
        const nx = shape[0], ny = shape[1];
        for (let iy = 0; iy < ny; iy++) {
          for (let ix = 0; ix < nx; ix++) {
            const idx = iy * nx + ix;
            const p = pts[idx];
            if (!p) continue;
            if (ix + 1 < nx && pts[idx + 1]) {
              const q = pts[idx + 1];
              pushLine(arr, p[0], p[1], p[2], q[0], q[1], q[2], fsCol[0], fsCol[1], fsCol[2], fsCol[3]);
            }
            if (iy + 1 < ny && pts[idx + nx]) {
              const q = pts[idx + nx];
              pushLine(arr, p[0], p[1], p[2], q[0], q[1], q[2], fsCol[0], fsCol[1], fsCol[2], fsCol[3]);
            }
          }
        }
      } else {
        for (let b = 0; b < pts.length - 1; b++) {
          if (pts[b] && pts[b + 1]) {
            const p = pts[b], q = pts[b + 1];
            pushLine(arr, p[0], p[1], p[2], q[0], q[1], q[2], fsCol[0], fsCol[1], fsCol[2], fsCol[3]);
          }
        }
      }
    }
  }

  drawCanvas2DLabels(ctx, viewProj, width, height, state) {
    if (!state.showMeasurements || !this.measurements) return;
    const m = this.measurements;
    const h = this.history;
    const is3D = state.dimensions === 3;
    const sIdx = findNearestIndex(h.times, this.currentTime);
    const vAx = Math.max(0, Math.min(is3D ? 2 : 1, (m.verticalAxis || state.dimensions) - 1));

    ctx.save();
    ctx.font = "600 10.5px 'Cascadia Code', Consolas, monospace";

    const drawBadge = (worldPos, dotColor, borderColor, text) => {
      const s = projectWorldToScreen(worldPos, viewProj, width, height);
      if (!s.visible) return;
      const tw = ctx.measureText(text).width;
      const padX = 6;
      const bh = 18;
      const bw = tw + padX * 2 + 9;
      let bx = Math.round(s.x + 8);
      let by = Math.round(s.y - bh - 4);
      if (bx + bw > width - 6) bx = Math.round(s.x - bw - 8);
      if (by < 40) by = Math.round(s.y + 8);

      ctx.fillStyle = "rgba(11, 16, 25, 0.84)";
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = dotColor;
      ctx.beginPath();
      ctx.arc(bx + 7, by + bh * 0.5, 3, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#e6edf7";
      ctx.fillText(text, bx + 13, by + 12.5);
    };

    // Pressure probes
    const pProbes = m.pressureProbes || [];
    for (let i = 0; i < pProbes.length; i++) {
      const pos = this._probePos("pressure", i, sIdx);
      if (!pos) continue;
      const val = sIdx >= 0 && h.pressure[sIdx] ? h.pressure[sIdx][i] : NaN;
      const txt = Number.isFinite(val) ? `${pProbes[i].name} · ${fmtPressureShort(val)}` : pProbes[i].name;
      drawBadge(pos, "#38bdf8", "rgba(56, 189, 248, 0.65)", txt);
    }

    // Velocity probes
    const vProbes = m.velocityProbes || [];
    for (let i = 0; i < vProbes.length; i++) {
      const pos = this._probePos("velocity", i, sIdx);
      if (!pos) continue;
      const val = sIdx >= 0 && h.velocity[sIdx] ? extractVelComponent(h.velocity[sIdx][i], "mag") : NaN;
      const txt = Number.isFinite(val) ? `${vProbes[i].name} · ${fmtCompact(val)} m/s` : vProbes[i].name;
      drawBadge(pos, "#34d399", "rgba(52, 211, 153, 0.65)", txt);
    }

    // Water column probes (label at surface height)
    const wProbes = m.waterColumnProbes || [];
    for (let i = 0; i < wProbes.length; i++) {
      const base = this._probePos("waterColumn", i, sIdx);
      if (!base) continue;
      const val = sIdx >= 0 && h.waterColumn[sIdx] ? h.waterColumn[sIdx][i] : NaN;
      const anchor = [base[0], base[1], is3D ? base[2] : 0];
      if (Number.isFinite(val) && val >= 0) anchor[vAx] += val;
      const txt = Number.isFinite(val) ? `${wProbes[i].name} · ${fmtCompact(val)} m` : wProbes[i].name;
      drawBadge(anchor, "#fbbf24", "rgba(251, 191, 36, 0.65)", txt);
    }

    ctx.restore();
  }
}
