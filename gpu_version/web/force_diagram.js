// =============================================================================
// SPHExampleGPU · Interactive Force Diagram & 3D Vector Overlay
// =============================================================================
// Visualizes force diagrams and all contributions (Fluid/SPH, Gravity, Spring,
// Constraint/Contact, Net) in all directions (Fx, Fy, Fz, |F|, and Torque) for
// both Floating and Moving objects in the Live WebGPU Viewer.

const CONTRIBUTION_META = [
  { key: "fluid",      label: "Fluid / SPH", color: "#38bdf8", rgba: [0.22, 0.74, 0.97, 0.96] },
  { key: "gravity",    label: "Gravity",     color: "#f43f5e", rgba: [0.96, 0.25, 0.37, 0.96] },
  { key: "spring",     label: "Spring",      color: "#a78bfa", rgba: [0.65, 0.55, 0.98, 0.96] },
  { key: "constraint", label: "Contact/Con", color: "#fb923c", rgba: [0.98, 0.57, 0.24, 0.96] },
  { key: "net",        label: "Net Force",   color: "#fbbf24", rgba: [0.98, 0.75, 0.14, 1.00] },
];

const DIR_COLORS = {
  x: { hex: "#f87171", rgba: [0.97, 0.44, 0.44, 0.78] },
  y: { hex: "#4ade80", rgba: [0.29, 0.87, 0.50, 0.78] },
  z: { hex: "#60a5fa", rgba: [0.38, 0.65, 0.98, 0.78] },
  mag: { hex: "#fbbf24", rgba: [0.98, 0.75, 0.14, 0.95] },
};

const MAX_HISTORY_SAMPLES = 4000;

function pushLine(arr, ax, ay, az, bx, by, bz, r, g, b, a) {
  arr.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
}

function pushArrow3D(arr, ox, oy, oz, dx, dy, dz, rgba, is3D) {
  const len = Math.hypot(dx, dy, is3D ? dz : 0);
  if (len < 1e-9) return;
  const ex = ox + dx;
  const ey = oy + dy;
  const ez = oz + (is3D ? dz : 0);
  const [r, g, b, a] = rgba;
  pushLine(arr, ox, oy, oz, ex, ey, ez, r, g, b, a);

  // Arrowhead fins
  const ux = dx / len;
  const uy = dy / len;
  const uz = is3D ? dz / len : 0;
  const headLen = Math.min(len * 0.26, Math.max(len * 0.14, 1e-5));
  const headW = headLen * 0.45;

  let px, py, pz;
  if (!is3D) {
    px = -uy; py = ux; pz = 0;
  } else {
    // Pick a perpendicular axis not parallel to u
    if (Math.abs(uz) < 0.9) {
      px = -uy; py = ux; pz = 0;
    } else {
      px = 0; py = -uz; pz = uy;
    }
    const plen = Math.hypot(px, py, pz) || 1;
    px /= plen; py /= plen; pz /= plen;
  }
  const bx = ex - ux * headLen;
  const by = ey - uy * headLen;
  const bz = ez - uz * headLen;
  pushLine(arr, ex, ey, ez, bx + px * headW, by + py * headW, bz + pz * headW, r, g, b, a);
  pushLine(arr, ex, ey, ez, bx - px * headW, by - py * headW, bz - pz * headW, r, g, b, a);

  if (is3D) {
    // Second orthogonal fin pair for 3D readability
    const qx = uy * pz - uz * py;
    const qy = uz * px - ux * pz;
    const qz = ux * py - uy * px;
    pushLine(arr, ex, ey, ez, bx + qx * headW, by + qy * headW, bz + qz * headW, r, g, b, a);
    pushLine(arr, ex, ey, ez, bx - qx * headW, by - qy * headW, bz - qz * headW, r, g, b, a);
  }
}

function fmtForce(v) {
  if (!Number.isFinite(v)) return "--";
  const av = Math.abs(v);
  if (av === 0) return "0.00";
  if (av >= 1e5 || (av > 0 && av < 1e-2)) return v.toExponential(2);
  if (av >= 100) return v.toFixed(1);
  return v.toFixed(2);
}

function vec3(v) {
  if (!Array.isArray(v)) return [0, 0, 0];
  return [Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0];
}

function norm3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function normalizeObject(raw, defaultKind) {
  const kind = raw.kind || defaultKind || "Floating";
  const gm = raw.groupMarker ?? raw.body ?? 0;
  const id = `${kind}:${gm}:${raw.body ?? 0}`;
  const load = vec3(raw.force);
  const c = raw.contributions || {};
  const fluid = c.fluid ? vec3(c.fluid) : load;
  const gravity = c.gravity ? vec3(c.gravity) : [0, 0, 0];
  const spring = c.spring ? vec3(c.spring) : [0, 0, 0];
  const constraint = c.constraint ? vec3(c.constraint) : [0, 0, 0];
  const net = raw.netForce
    ? vec3(raw.netForce)
    : [
        fluid[0] + gravity[0] + spring[0] + constraint[0],
        fluid[1] + gravity[1] + spring[1] + constraint[1],
        fluid[2] + gravity[2] + spring[2] + constraint[2],
      ];
  const torque = vec3(raw.torque);
  const tc = raw.torqueContributions || {};
  return {
    id,
    kind,
    body: raw.body ?? 1,
    groupMarker: gm,
    label: `${kind} #${raw.body ?? 1} (Grp ${gm})`,
    mass: raw.mass ?? null,
    particleCount: raw.particleCount ?? null,
    center: vec3(raw.center),
    velocity: vec3(raw.velocity),
    omega: vec3(raw.omega),
    force: load,
    netForce: net,
    torque,
    contributions: { fluid, gravity, spring, constraint, net },
    torqueContributions: {
      fluid: tc.fluid ? vec3(tc.fluid) : torque,
      spring: tc.spring ? vec3(tc.spring) : [0, 0, 0],
      constraint: tc.constraint ? vec3(tc.constraint) : [0, 0, 0],
      net: torque,
    },
  };
}

export class ForceDiagramPanel {
  constructor({ onOverlayChange, onSeekTime }) {
    this.onOverlayChange = onOverlayChange || (() => {});
    this.onSeekTime = onSeekTime || (() => {});
    this.drawerOpen = false;
    this.objects = [];
    this.selectedId = null;
    this.history = new Map(); // id -> { times:[], net:[], fluid:[], gravity:[], spring:[], constraint:[] }

    // Display options
    this.dimensions = 3;
    this.showIn3D = true;
    this.showComponents = true;
    this.showVelocity = true;
    this.vectorScale = 1.0;
    this.plane = "XY"; // "XY" | "XZ" | "YZ" | "ISO"
    this.chartMode = "directions"; // "directions" | "contributions"
    this.enabledContribs = {
      fluid: true,
      gravity: true,
      spring: true,
      constraint: true,
      net: true,
    };

    this.hoverTime = null;
    this._bindDOM();
  }

  setDimensions(dimensions) {
    this.dimensions = dimensions === 2 ? 2 : 3;
    const is3D = this.dimensions === 3;
    if (this.planeSelect) {
      for (const opt of this.planeSelect.options) {
        const isZPlane = opt.value !== "XY";
        opt.hidden = !is3D && isZPlane;
        opt.disabled = !is3D && isZPlane;
      }
      if (!is3D && this.plane !== "XY") {
        this.plane = "XY";
        this.planeSelect.value = "XY";
      }
    }
    if (this.chartModeSelect) {
      const dirOpt = this.chartModeSelect.querySelector('option[value="directions"]');
      if (dirOpt) {
        dirOpt.textContent = is3D ? "Chart: Fx / Fy / Fz / |F|" : "Chart: Fx / Fy / |F|";
      }
    }
    if (this.chk3D && this.chk3D.nextElementSibling) {
      this.chk3D.nextElementSibling.textContent = is3D ? "3D Arrows" : "2D Arrows";
    }
    if (this.chkComp && this.chkComp.nextElementSibling) {
      this.chkComp.nextElementSibling.textContent = is3D ? "X/Y/Z Legs" : "X/Y Legs";
    }
    if (this.tableBody) {
      const table = this.tableBody.closest("table");
      const fzHeader = table ? table.querySelector("thead th:nth-child(4)") : null;
      if (fzHeader) fzHeader.style.display = is3D ? "" : "none";
    }
    if (this.drawerOpen) {
      this.renderTable();
      this.renderChart();
    }
  }

  _bindDOM() {
    this.btnToggle = document.getElementById("btnForceDiagram");
    this.badge = document.getElementById("forceCountBadge");
    this.drawer = document.getElementById("forceDiagramDrawer");
    this.btnExportCsv = document.getElementById("btnForceExportCsv");
    this.btnClose = document.getElementById("btnForceClose");
    this.objSelect = document.getElementById("selForceObject");
    this.planeSelect = document.getElementById("selForcePlane");
    this.chartModeSelect = document.getElementById("selForceChartMode");
    this.chk3D = document.getElementById("chkForceShow3D");
    this.chkComp = document.getElementById("chkForceComponents");
    this.sldScale = document.getElementById("sldForceScale");
    this.lblScale = document.getElementById("lblForceScale");
    this.fbdCanvas = document.getElementById("fbdCanvas");
    this.chartCanvas = document.getElementById("forceChartCanvas");
    this.tableBody = document.getElementById("forceTableBody");
    this.summaryEl = document.getElementById("forceObjSummary");
    this.contribWrap = document.getElementById("forceContribToggles");

    if (this.btnToggle) {
      this.btnToggle.addEventListener("click", () => this.toggleDrawer());
    }
    if (this.btnExportCsv) {
      this.btnExportCsv.addEventListener("click", () => this.exportCSV());
    }
    if (this.btnClose) {
      this.btnClose.addEventListener("click", () => this.toggleDrawer(false));
    }
    if (this.objSelect) {
      this.objSelect.addEventListener("change", () => {
        this.selectedId = this.objSelect.value;
        this.render();
      });
    }
    if (this.planeSelect) {
      this.planeSelect.addEventListener("change", () => {
        this.plane = this.planeSelect.value;
        this.renderFBD();
      });
    }
    if (this.chartModeSelect) {
      this.chartModeSelect.addEventListener("change", () => {
        this.chartMode = this.chartModeSelect.value;
        this.renderChart();
      });
    }
    if (this.chk3D) {
      this.chk3D.addEventListener("change", () => {
        this.showIn3D = this.chk3D.checked;
        this.onOverlayChange();
      });
    }
    if (this.chkComp) {
      this.chkComp.addEventListener("change", () => {
        this.showComponents = this.chkComp.checked;
        this.onOverlayChange();
        this.renderFBD();
      });
    }
    if (this.sldScale) {
      this.sldScale.addEventListener("input", () => {
        this.vectorScale = parseFloat(this.sldScale.value) || 1.0;
        if (this.lblScale) this.lblScale.textContent = `${this.vectorScale.toFixed(1)}×`;
        this.onOverlayChange();
      });
    }

    // Build contribution toggle chips
    if (this.contribWrap) {
      this.contribWrap.innerHTML = "";
      for (const m of CONTRIBUTION_META) {
        const lbl = document.createElement("label");
        lbl.className = "force-chip";
        lbl.innerHTML = `<input type="checkbox" data-key="${m.key}" checked /><i style="background:${m.color}"></i><span>${m.label}</span>`;
        const cb = lbl.querySelector("input");
        cb.addEventListener("change", () => {
          this.enabledContribs[m.key] = cb.checked;
          this.onOverlayChange();
          this.render();
        });
        this.contribWrap.appendChild(lbl);
      }
    }

    // Chart hover crosshair & click-to-seek (rAF-coalesced hover redraws)
    if (this.chartCanvas) {
      this.chartCanvas.style.cursor = "crosshair";
      this._hoverRafId = 0;
      const scheduleChartRedraw = () => {
        if (this._hoverRafId) return;
        this._hoverRafId = requestAnimationFrame(() => {
          this._hoverRafId = 0;
          this.renderChart();
        });
      };
      this.chartCanvas.addEventListener("mousemove", (e) => {
        const rect = this.chartCanvas.getBoundingClientRect();
        this._hoverFrac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
        scheduleChartRedraw();
      });
      this.chartCanvas.addEventListener("mouseleave", () => {
        this._hoverFrac = null;
        scheduleChartRedraw();
      });
      this.chartCanvas.addEventListener("click", (e) => {
        const obj = this._getSelected();
        const hist = obj ? this.history.get(obj.id) : null;
        if (!hist || hist.times.length < 2) return;
        const rect = this.chartCanvas.getBoundingClientRect();
        const padL = 46, padR = 10;
        const pw = Math.max(10, rect.width - padL - padR);
        const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / pw));
        const tMin = hist.times[0];
        const tMax = hist.times[hist.times.length - 1];
        this.onSeekTime(tMin + frac * (tMax - tMin));
      });
    }

    window.addEventListener("resize", () => {
      if (this.drawerOpen) this.render();
    });
  }

  reset() {
    this.objects = [];
    this.selectedId = null;
    this.history.clear();
    this._syncBadgeAndSelect();
    if (this.drawerOpen) this.render();
  }

  toggleDrawer(forceState = null) {
    const next = forceState === null ? !this.drawerOpen : Boolean(forceState);
    this.drawerOpen = next;
    if (this.drawer) this.drawer.classList.toggle("hidden", !next);
    if (this.btnToggle) this.btnToggle.classList.toggle("active", next);
    if (next) {
      requestAnimationFrame(() => this.render());
    }
  }

  focusObject(id) {
    this.selectedId = id;
    if (this.objSelect) this.objSelect.value = id;
    this.toggleDrawer(true);
    this.render();
  }

  updateObjects(floatingList, movingList, simTime = null) {
    const combined = [];
    if (Array.isArray(floatingList)) {
      for (const b of floatingList) combined.push(normalizeObject(b, "Floating"));
    }
    if (Array.isArray(movingList)) {
      for (const m of movingList) combined.push(normalizeObject(m, "Moving"));
    }
    this.objects = combined;

    // Record time-series history
    if (Number.isFinite(simTime)) {
      for (const obj of combined) {
        let h = this.history.get(obj.id);
        if (!h) {
          h = { times: [], net: [], fluid: [], gravity: [], spring: [], constraint: [] };
          this.history.set(obj.id, h);
        }
        const n = h.times.length;
        if (n === 0 || simTime > h.times[n - 1] + 1e-12) {
          h.times.push(simTime);
          h.net.push(obj.contributions.net);
          h.fluid.push(obj.contributions.fluid);
          h.gravity.push(obj.contributions.gravity);
          h.spring.push(obj.contributions.spring);
          h.constraint.push(obj.contributions.constraint);
          if (h.times.length > MAX_HISTORY_SAMPLES) {
            h.times.shift();
            h.net.shift();
            h.fluid.shift();
            h.gravity.shift();
            h.spring.shift();
            h.constraint.shift();
          }
        }
      }
    }

    if (!this.selectedId || !combined.some((o) => o.id === this.selectedId)) {
      this.selectedId = combined.length > 0 ? combined[0].id : null;
    }

    this._syncBadgeAndSelect();
    if (this.drawerOpen) this.render();
    return combined;
  }

  _syncBadgeAndSelect() {
    const count = this.objects.length;
    if (this.badge) {
      this.badge.textContent = String(count);
      this.badge.classList.toggle("hidden", count === 0);
    }
    if (this.objSelect) {
      const prev = this.selectedId;
      this.objSelect.innerHTML = "";
      if (count === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No Floating / Moving objects";
        this.objSelect.appendChild(opt);
      } else {
        for (const obj of this.objects) {
          const opt = document.createElement("option");
          opt.value = obj.id;
          opt.textContent = obj.label;
          if (obj.id === prev) opt.selected = true;
          this.objSelect.appendChild(opt);
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 3D / 2D WebGPU Viewport Overlay Lines (arrows + directional projections)
  // ---------------------------------------------------------------------------
  appendOverlayLines(arr, state) {
    if (!state.showFloating || !this.showIn3D || this.objects.length === 0) return;
    const is3D = state.dimensions === 3;
    const maxSpan = state.maxSpan || 1.0;
    const dx = state.dx || 0.01;
    const crossR = Math.max(maxSpan * 0.025, 1e-6);

    // Find max force magnitude across all objects for consistent auto-scaling
    let maxF = 0;
    for (const obj of this.objects) {
      for (const m of CONTRIBUTION_META) {
        if (!this.enabledContribs[m.key]) continue;
        const mag = norm3(obj.contributions[m.key]);
        if (mag > maxF) maxF = mag;
      }
    }
    const targetLen = maxSpan * 0.16 * this.vectorScale;
    const fScale = maxF > 1e-9 ? targetLen / maxF : 0;

    for (const obj of this.objects) {
      const [cx, cy, cz] = obj.center;
      const zc = is3D ? cz : Math.max(dx * 0.15, 1e-6);

      // Center-of-mass crosshair (coral for Floating, cyan for Moving)
      const cCol = obj.kind === "Moving" ? [0.22, 0.74, 0.97, 0.95] : [0.98, 0.45, 0.35, 0.95];
      pushLine(arr, cx - crossR, cy, zc, cx + crossR, cy, zc, ...cCol);
      pushLine(arr, cx, cy - crossR, zc, cx, cy + crossR, zc, ...cCol);
      if (is3D) {
        pushLine(arr, cx, cy, zc - crossR, cx, cy, zc + crossR, ...cCol);
      }

      // Velocity vector (emerald)
      if (this.showVelocity) {
        const [vx, vy, vz] = obj.velocity;
        const vmag = Math.hypot(vx, vy, is3D ? vz : 0);
        if (vmag > 1e-4) {
          const vs = Math.min(maxSpan * 0.10, vmag * 0.12) / vmag;
          pushArrow3D(arr, cx, cy, zc, vx * vs, vy * vs, is3D ? vz * vs : 0, [0.20, 0.83, 0.60, 0.85], is3D);
        }
      }

      // Force contribution arrows
      if (fScale > 0) {
        for (const m of CONTRIBUTION_META) {
          if (!this.enabledContribs[m.key]) continue;
          const v = obj.contributions[m.key];
          const mag = Math.hypot(v[0], v[1], is3D ? v[2] : 0);
          if (mag < maxF * 1e-4) continue;
          const vx = v[0] * fScale;
          const vy = v[1] * fScale;
          const vz = is3D ? v[2] * fScale : 0;
          pushArrow3D(arr, cx, cy, zc, vx, vy, vz, m.rgba, is3D);
        }

        // Directional X / Y / Z component legs for Net Force
        if (this.showComponents && this.enabledContribs.net) {
          const net = obj.contributions.net;
          const nx = net[0] * fScale;
          const ny = net[1] * fScale;
          const nz = is3D ? net[2] * fScale : 0;
          if (Math.abs(nx) > 1e-6) {
            pushLine(arr, cx, cy, zc, cx + nx, cy, zc, ...DIR_COLORS.x.rgba);
          }
          if (Math.abs(ny) > 1e-6) {
            pushLine(arr, cx + nx, cy, zc, cx + nx, cy + ny, zc, ...DIR_COLORS.y.rgba);
          }
          if (is3D && Math.abs(nz) > 1e-6) {
            pushLine(arr, cx + nx, cy + ny, zc, cx + nx, cy + ny, zc + nz, ...DIR_COLORS.z.rgba);
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Drawer Rendering (FBD Canvas + Breakdown Table + Time-Series Chart)
  // ---------------------------------------------------------------------------
  render() {
    this.renderFBD();
    this.renderTable();
    this.renderChart();
  }

  _getSelected() {
    return this.objects.find((o) => o.id === this.selectedId) || this.objects[0] || null;
  }

  _project2D(v) {
    const [x, y, z] = v;
    if (this.plane === "XZ") return [x, z, "X", "Z"];
    if (this.plane === "YZ") return [y, z, "Y", "Z"];
    if (this.plane === "ISO") {
      // Isometric projection: X right-down, Y left-down, Z up
      const px = 0.866 * x - 0.866 * y;
      const py = 0.5 * x + 0.5 * y + z;
      return [px, py, "X/Y", "Z"];
    }
    return [x, y, "X", "Y"];
  }

  renderFBD() {
    const canvas = this.fbdCanvas;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 280;
    const h = canvas.clientHeight || 200;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Background grid
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    const obj = this._getSelected();
    if (!obj) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("No Floating or Moving objects active", w / 2, h / 2);
      ctx.restore();
      return;
    }

    const cx = w * 0.5;
    const cy = h * 0.52;
    const radius = Math.min(w, h) * 0.36;

    // Concentric reference rings
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    for (const frac of [0.33, 0.66, 1.0]) {
      ctx.beginPath();
      ctx.arc(cx, cy, radius * frac, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Axes
    const [, , axH, axV] = this._project2D([0, 0, 0]);
    ctx.strokeStyle = "rgba(148,163,184,0.28)";
    ctx.beginPath();
    ctx.moveTo(cx - radius - 14, cy);
    ctx.lineTo(cx + radius + 14, cy);
    ctx.moveTo(cx, cy - radius - 14);
    ctx.lineTo(cx, cy + radius + 14);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`+${axH}`, cx + radius + 24, cy - 4);
    ctx.textAlign = "left";
    ctx.fillText(`+${axV}`, cx + 5, cy - radius - 6);

    // Find max projected magnitude
    let maxMag = 0;
    for (const m of CONTRIBUTION_META) {
      if (!this.enabledContribs[m.key]) continue;
      const [px, py] = this._project2D(obj.contributions[m.key]);
      const mag = Math.hypot(px, py);
      if (mag > maxMag) maxMag = mag;
    }
    const scale = maxMag > 1e-12 ? radius / maxMag : 0;

    // Draw directional component projections for Net Force
    if (this.showComponents && this.enabledContribs.net && scale > 0) {
      const [px, py] = this._project2D(obj.contributions.net);
      const ex = cx + px * scale;
      const ey = cy - py * scale;
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = DIR_COLORS.x.hex;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, cy);
      ctx.stroke();
      ctx.strokeStyle = DIR_COLORS.y.hex;
      ctx.beginPath();
      ctx.moveTo(ex, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.restore();
    }

    // Draw each force contribution vector
    if (scale > 0) {
      for (const m of CONTRIBUTION_META) {
        if (!this.enabledContribs[m.key]) continue;
        const v = obj.contributions[m.key];
        const [px, py] = this._project2D(v);
        const mag = Math.hypot(px, py);
        if (mag < maxMag * 1e-4) continue;

        const ex = cx + px * scale;
        const ey = cy - py * scale;
        const isNet = m.key === "net";

        ctx.strokeStyle = m.color;
        ctx.fillStyle = m.color;
        ctx.lineWidth = isNet ? 2.8 : 2.0;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ex, ey);
        ctx.stroke();

        // Arrowhead
        const ang = Math.atan2(ey - cy, ex - cx);
        const hl = isNet ? 9 : 7;
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - hl * Math.cos(ang - 0.42), ey - hl * Math.sin(ang - 0.42));
        ctx.lineTo(ex - hl * Math.cos(ang + 0.42), ey - hl * Math.sin(ang + 0.42));
        ctx.closePath();
        ctx.fill();

        // Label near tip
        const lx = ex + Math.cos(ang) * 12;
        const ly = ey + Math.sin(ang) * 12;
        ctx.font = isNet ? "bold 10px ui-monospace, monospace" : "10px ui-monospace, monospace";
        ctx.textAlign = Math.cos(ang) >= 0 ? "left" : "right";
        ctx.fillText(`${m.label.split(" ")[0]} ${fmtForce(norm3(v))}N`, lx, ly + 3);
      }
    }

    // Torque curl indicator if non-zero
    const tz = obj.torque[2];
    const tmag = norm3(obj.torque);
    if (tmag > 1e-6) {
      const tr = 18;
      ctx.strokeStyle = "#e879f9";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      if (tz >= 0) {
        ctx.arc(cx, cy, tr, -Math.PI * 0.25, -Math.PI * 1.25, true);
      } else {
        ctx.arc(cx, cy, tr, -Math.PI * 0.75, Math.PI * 0.25, false);
      }
      ctx.stroke();
      ctx.fillStyle = "#e879f9";
      ctx.font = "9.5px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`τ ${fmtForce(tmag)} N·m`, 8, h - 8);
    }

    // Body center marker
    ctx.fillStyle = obj.kind === "Moving" ? "#38bdf8" : "#fb7185";
    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Scale legend
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`${this.plane} · max ${fmtForce(maxMag)} N`, 8, 14);
    ctx.restore();
  }

  renderTable() {
    if (!this.tableBody) return;
    const is3D = this.dimensions === 3;
    const obj = this._getSelected();
    if (!obj) {
      this.tableBody.innerHTML = `<tr><td colspan="${is3D ? 5 : 4}" class="muted" style="text-align:center;padding:12px;">No object selected</td></tr>`;
      if (this.summaryEl) this.summaryEl.textContent = "";
      return;
    }

    if (this.summaryEl) {
      const massStr = obj.mass ? ` · m = ${fmtForce(obj.mass)} kg` : "";
      const vmag = is3D ? norm3(obj.velocity) : Math.hypot(obj.velocity[0], obj.velocity[1]);
      this.summaryEl.textContent = `${obj.kind} Grp ${obj.groupMarker}${massStr} · |v| = ${vmag.toFixed(3)} m/s`;
    }

    let maxAbs = 1e-9;
    for (const m of CONTRIBUTION_META) {
      const v = obj.contributions[m.key];
      const mag = is3D ? norm3(v) : Math.hypot(v[0], v[1]);
      maxAbs = Math.max(maxAbs, Math.abs(v[0]), Math.abs(v[1]), is3D ? Math.abs(v[2]) : 0, mag);
    }

    let html = "";
    for (const m of CONTRIBUTION_META) {
      const v = obj.contributions[m.key];
      const mag = is3D ? norm3(v) : Math.hypot(v[0], v[1]);
      const pct = Math.min(100, (mag / maxAbs) * 100);
      const rowCls = m.key === "net" ? "force-row-net" : "";
      const fzCell = is3D ? `<td class="num">${fmtForce(v[2])}</td>` : "";
      html += `<tr class="${rowCls}">
        <td><span class="force-dot" style="background:${m.color}"></span>${m.label}</td>
        <td class="num">${fmtForce(v[0])}</td>
        <td class="num">${fmtForce(v[1])}</td>
        ${fzCell}
        <td class="num">
          <div class="force-bar-cell">
            <span>${fmtForce(mag)}</span>
            <div class="force-bar-track"><div class="force-bar-fill" style="width:${pct.toFixed(1)}%;background:${m.color}"></div></div>
          </div>
        </td>
      </tr>`;
    }
    // Torque summary row
    const tq = obj.torque;
    if (is3D) {
      html += `<tr class="force-row-torque">
        <td><span class="force-dot" style="background:#e879f9"></span>Torque (N·m)</td>
        <td class="num">${fmtForce(tq[0])}</td>
        <td class="num">${fmtForce(tq[1])}</td>
        <td class="num">${fmtForce(tq[2])}</td>
        <td class="num">${fmtForce(norm3(tq))}</td>
      </tr>`;
    } else {
      html += `<tr class="force-row-torque">
        <td><span class="force-dot" style="background:#e879f9"></span>Torque τz (N·m)</td>
        <td class="num muted">—</td>
        <td class="num muted">—</td>
        <td class="num">${fmtForce(tq[2])}</td>
      </tr>`;
    }

    this.tableBody.innerHTML = html;
  }

  renderChart() {
    const canvas = this.chartCanvas;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 200;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    const obj = this._getSelected();
    const hist = obj ? this.history.get(obj.id) : null;
    if (!hist || hist.times.length < 2) {
      ctx.fillStyle = "#64748b";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("Waiting for force time-series samples…", w / 2, h / 2);
      ctx.restore();
      return;
    }

    const padL = 46, padR = 10, padT = 20, padB = 22;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);
    const times = hist.times;
    const tMin = times[0];
    const tMax = Math.max(times[times.length - 1], tMin + 1e-6);

    // Build series list
    const is3D = this.dimensions === 3;
    const series = [];
    if (this.chartMode === "directions") {
      series.push({ label: "Fx", color: DIR_COLORS.x.hex, vals: hist.net.map((v) => v[0]) });
      series.push({ label: "Fy", color: DIR_COLORS.y.hex, vals: hist.net.map((v) => v[1]) });
      if (is3D) {
        series.push({ label: "Fz", color: DIR_COLORS.z.hex, vals: hist.net.map((v) => v[2]) });
      }
      series.push({ label: "|F|", color: DIR_COLORS.mag.hex, vals: hist.net.map((v) => (is3D ? norm3(v) : Math.hypot(v[0], v[1]))) });
    } else {
      for (const m of CONTRIBUTION_META) {
        if (!this.enabledContribs[m.key]) continue;
        series.push({ label: m.label.split(" ")[0], color: m.color, vals: hist[m.key].map((v) => (is3D ? norm3(v) : Math.hypot(v[0], v[1]))) });
      }
    }

    let yMin = Infinity, yMax = -Infinity;
    for (const s of series) {
      for (const v of s.vals) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = -1; yMax = 1; }
    if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad;
    yMax += yPad;

    const toX = (t) => padL + ((t - tMin) / (tMax - tMin)) * pw;
    const toY = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * ph;

    // Horizontal gridlines & y-axis labels
    ctx.strokeStyle = "rgba(148,163,184,0.14)";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9.5px ui-monospace, monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (i / 4) * (yMax - yMin);
      const y = toY(val);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(fmtForce(val), padL - 4, y + 3);
    }

    // Zero line
    if (yMin < 0 && yMax > 0) {
      const y0 = toY(0);
      ctx.strokeStyle = "rgba(148,163,184,0.35)";
      ctx.beginPath();
      ctx.moveTo(padL, y0);
      ctx.lineTo(w - padR, y0);
      ctx.stroke();
    }

    // Plot curves
    for (const s of series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < times.length; i++) {
        const x = toX(times[i]);
        const y = toY(s.vals[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Legend along top
    let lx = padL;
    ctx.font = "9.5px ui-monospace, monospace";
    ctx.textAlign = "left";
    for (const s of series) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 6, 8, 8);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(s.label, lx + 11, 13);
      lx += 11 + ctx.measureText(s.label).width + 10;
    }

    // X-axis time bounds
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "left";
    ctx.fillText(`${tMin.toFixed(2)}s`, padL, h - 6);
    ctx.textAlign = "right";
    ctx.fillText(`${tMax.toFixed(2)}s`, w - padR, h - 6);

    // Hover crosshair
    if (this._hoverFrac !== null && this._hoverFrac !== undefined) {
      const idx = Math.min(times.length - 1, Math.max(0, Math.round(this._hoverFrac * (times.length - 1))));
      const hx = toX(times[idx]);
      ctx.strokeStyle = "rgba(248,250,252,0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, h - padB);
      ctx.stroke();

      const tip = `t=${times[idx].toFixed(3)}s ` + series.map((s) => `${s.label}:${fmtForce(s.vals[idx])}`).join(" ");
      ctx.fillStyle = "rgba(15,23,42,0.88)";
      const tw = ctx.measureText(tip).width + 10;
      const tx = Math.min(w - tw - 4, Math.max(padL, hx - tw / 2));
      ctx.fillRect(tx, padT + 2, tw, 15);
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "left";
      ctx.fillText(tip, tx + 5, padT + 13);
    }

    ctx.restore();
  }

  exportCSV() {
    const obj = this._getSelected();
    const hist = obj ? this.history.get(obj.id) : null;
    if (!obj || !hist || hist.times.length === 0) return;

    const header = [
      "time_s",
      "net_fx", "net_fy", "net_fz", "net_mag",
      "fluid_fx", "fluid_fy", "fluid_fz", "fluid_mag",
      "gravity_fx", "gravity_fy", "gravity_fz", "gravity_mag",
      "spring_fx", "spring_fy", "spring_fz", "spring_mag",
      "constraint_fx", "constraint_fy", "constraint_fz", "constraint_mag",
    ].join(",");

    const lines = [header];
    const fmtVec = (v) => `${v[0]},${v[1]},${v[2]},${norm3(v)}`;
    for (let i = 0; i < hist.times.length; i++) {
      lines.push([
        hist.times[i],
        fmtVec(hist.net[i]),
        fmtVec(hist.fluid[i]),
        fmtVec(hist.gravity[i]),
        fmtVec(hist.spring[i]),
        fmtVec(hist.constraint[i]),
      ].join(","));
    }

    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `forces_${obj.kind.toLowerCase()}_grp${obj.groupMarker}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }
}
