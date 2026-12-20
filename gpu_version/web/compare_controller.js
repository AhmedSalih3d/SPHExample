// Side-by-Side & Swipe-Curtain Simulation Comparison Controller
// Loads a secondary .vtkhdf simulation (B) alongside the active Live or VTKHDF simulation (A),
// automatically syncing B's frame to A's simulation timestamp (or allowing manual B scrubbing).

const COMPARE_LRU_MAX_FRAMES = 32;
const COMPARE_LRU_MAX_BYTES = 128 * 1024 * 1024;

export class CompareController {
  constructor({ parseBinaryFrame, getMaxParticles, onStateChanged, onFrameBReady }) {
    this.parseBinaryFrame = parseBinaryFrame;
    this.getMaxParticles = getMaxParticles;
    this.onStateChanged = onStateChanged;
    this.onFrameBReady = onFrameBReady;

    this.active = false;
    this.mode = "split"; // "split" | "swipe"
    this.swipePos = 0.5; // 0.05..0.95
    this.syncTime = true;

    this.session = null; // { sessionId, filename, frameCount, times, simInit, ... }
    this.currentIdx = -1;
    this.currentFrame = null;
    this._seekSeq = 0;
    this._cacheGen = 0;
    this._seekAbort = null;
    this._seekAbortKey = null;
    this._scrubRafId = 0;
    this._pendingScrubIdx = -1;

    // LRU cache for Simulation B frames
    this.cache = new Map();
    this.cacheBytes = 0;
    this.inFlight = new Map();

    this._draggingSwipe = false;
    this._bound = false;
  }

  bindUI(openCompareModalFn) {
    if (this._bound) return;
    this._bound = true;
    this._openCompareModalFn = openCompareModalFn;

    const btnCompare = document.getElementById("btnCompare");
    if (btnCompare) {
      btnCompare.addEventListener("click", () => {
        if (this.active) {
          this.exitCompare();
        } else if (this._openCompareModalFn) {
          this._openCompareModalFn();
        }
      });
    }

    const btnModeSplit = document.getElementById("btnCompareSplit");
    const btnModeSwipe = document.getElementById("btnCompareSwipe");
    if (btnModeSplit) btnModeSplit.addEventListener("click", () => this.setMode("split"));
    if (btnModeSwipe) btnModeSwipe.addEventListener("click", () => this.setMode("swipe"));

    const chkSync = document.getElementById("chkCompareSync");
    if (chkSync) {
      chkSync.addEventListener("change", (e) => {
        this.syncTime = e.target.checked;
        this._updateControlsVisibility();
        if (this.onStateChanged) this.onStateChanged();
      });
    }

    const sldB = document.getElementById("sldCompareB");
    if (sldB) {
      sldB.addEventListener("input", (e) => {
        if (this.syncTime) {
          this.syncTime = false;
          if (chkSync) chkSync.checked = false;
          this._updateControlsVisibility();
        }
        this._pendingScrubIdx = Number(e.target.value);
        if (!this._scrubRafId) {
          this._scrubRafId = requestAnimationFrame(() => {
            this._scrubRafId = 0;
            const target = this._pendingScrubIdx;
            this._pendingScrubIdx = -1;
            if (target >= 0) this.seekFrame(target);
          });
        }
      });
    }

    const btnChangeB = document.getElementById("btnCompareChangeB");
    if (btnChangeB) {
      btnChangeB.addEventListener("click", () => {
        if (this._openCompareModalFn) this._openCompareModalFn();
      });
    }

    const btnExit = document.getElementById("btnCompareExit");
    if (btnExit) {
      btnExit.addEventListener("click", () => this.exitCompare());
    }

    // Draggable swipe curtain handle
    const divider = document.getElementById("compareDivider");
    const viewport = document.querySelector(".viewport-wrap");
    if (divider && viewport) {
      const startDrag = (e) => {
        if (!this.active || this.mode !== "swipe") return;
        e.preventDefault();
        e.stopPropagation();
        this._draggingSwipe = true;
        divider.classList.add("dragging");
      };
      const moveDrag = (e) => {
        if (!this._draggingSwipe) return;
        const rect = viewport.getBoundingClientRect();
        if (rect.width <= 0) return;
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const pos = Math.max(0.05, Math.min(0.95, (clientX - rect.left) / rect.width));
        this.swipePos = pos;
        this._updateDividerPosition();
        if (this.onStateChanged) this.onStateChanged();
      };
      const endDrag = () => {
        if (!this._draggingSwipe) return;
        this._draggingSwipe = false;
        divider.classList.remove("dragging");
      };

      divider.addEventListener("mousedown", startDrag);
      divider.addEventListener("touchstart", startDrag, { passive: false });
      window.addEventListener("mousemove", moveDrag);
      window.addEventListener("touchmove", moveDrag, { passive: true });
      window.addEventListener("mouseup", endDrag);
      window.addEventListener("touchend", endDrag);
    }

    // Best-effort cleanup of Compare B session on unload
    window.addEventListener("beforeunload", () => {
      if (this.session && this.session.sessionId) {
        try {
          fetch(`/api/vtkhdf/session?id=${encodeURIComponent(this.session.sessionId)}`, {
            method: "DELETE",
            keepalive: true,
          });
        } catch {}
      }
    });
  }

  activateSession(data, primarySimTime = null) {
    this._releaseSession();
    this.session = data;
    this.active = true;
    this.currentIdx = -1;
    this.currentFrame = null;
    this._clearCache();

    const sldB = document.getElementById("sldCompareB");
    if (sldB) {
      sldB.min = "0";
      sldB.max = String(Math.max(0, (data.frameCount || 1) - 1));
      sldB.value = "0";
    }

    this._updateUI();
    if (this.onStateChanged) this.onStateChanged();

    if (this.syncTime && Number.isFinite(primarySimTime)) {
      this.syncToTime(primarySimTime);
    } else {
      this.seekFrame(0);
    }
  }

  setMode(mode) {
    if (mode !== "split" && mode !== "swipe") return;
    this.mode = mode;
    this._updateUI();
    if (this.onStateChanged) this.onStateChanged();
  }

  exitCompare() {
    if (!this.active && !this.session) return;
    this._releaseSession();
    this.active = false;
    this.currentIdx = -1;
    this.currentFrame = null;
    this._clearCache();
    this._updateUI();
    if (this.onStateChanged) this.onStateChanged();
  }

  invalidateCacheForMaxParticles() {
    if (!this.active || !this.session) return;
    this._clearCache();
    if (this.currentIdx >= 0) {
      this.seekFrame(this.currentIdx);
    }
  }

  syncToTime(targetTime) {
    if (!this.active || !this.syncTime || !this.session || !Number.isFinite(targetTime)) return;
    const times = this.session.times;
    if (!times || times.length === 0) return;

    // Binary search for nearest timestamp in Simulation B
    let lo = 0;
    let hi = times.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (times[mid] < targetTime) lo = mid + 1;
      else hi = mid;
    }
    let best = lo;
    if (lo > 0 && Math.abs(times[lo - 1] - targetTime) <= Math.abs(times[lo] - targetTime)) {
      best = lo - 1;
    }
    if (best !== this.currentIdx || !this.currentFrame) {
      return this.seekFrame(best);
    }
  }

  async seekFrame(idx) {
    if (!this.active || !this.session) return false;
    const maxIdx = Math.max(0, (this.session.frameCount || 1) - 1);
    const clamped = Math.max(0, Math.min(maxIdx, idx | 0));
    const seq = ++this._seekSeq;

    const sid = this.session.sessionId;
    const maxP = this.getMaxParticles ? (this.getMaxParticles() || 0) : 0;
    const seekKey = `${sid}:${clamped}:${maxP}:${this._cacheGen}`;

    // Reuse an identical in-flight fetch instead of duplicating HTTP requests or orphaning AbortControllers
    const existing = this.inFlight.get(seekKey);
    if (existing) {
      if (this._seekAbort && this._seekAbortKey !== seekKey) {
        try { this._seekAbort.abort(); } catch {}
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      try {
        const frame = await existing;
        if (!this.active || seq !== this._seekSeq || !frame) return false;
        this.currentIdx = clamped;
        this.currentFrame = frame;
        const sldB = document.getElementById("sldCompareB");
        if (sldB) sldB.value = String(clamped);
        const lblB = document.getElementById("lblCompareBFrame");
        if (lblB) lblB.textContent = `${clamped + 1}/${this.session.frameCount}`;
        if (this.onFrameBReady) this.onFrameBReady(frame, clamped, this.session);
        return true;
      } catch (err) {
        if (err && err.name !== "AbortError") {
          console.warn("Compare B frame fetch failed:", err);
        }
        return false;
      }
    }

    if (this._seekAbort) {
      try { this._seekAbort.abort(); } catch {}
      this._seekAbort = null;
      this._seekAbortKey = null;
    }

    const ac = new AbortController();
    this._seekAbort = ac;
    this._seekAbortKey = seekKey;
    try {
      const frame = await this._fetchFrame(clamped, ac.signal);
      if (this._seekAbort === ac) {
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      if (!this.active || seq !== this._seekSeq || !frame) return false;
      this.currentIdx = clamped;
      this.currentFrame = frame;
      const sldB = document.getElementById("sldCompareB");
      if (sldB) sldB.value = String(clamped);
      const lblB = document.getElementById("lblCompareBFrame");
      if (lblB) lblB.textContent = `${clamped + 1}/${this.session.frameCount}`;
      if (this.onFrameBReady) this.onFrameBReady(frame, clamped, this.session);
      return true;
    } catch (err) {
      if (this._seekAbort === ac) {
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      if (err && err.name !== "AbortError") {
        console.warn("Compare B frame fetch failed:", err);
      }
      return false;
    }
  }

  async _fetchFrame(idx, signal = null) {
    if (!this.session) return null;
    const cached = this.cache.get(idx);
    if (cached) {
      this.cache.delete(idx);
      this.cache.set(idx, cached);
      return cached.frame;
    }

    const sid = this.session.sessionId;
    const maxP = this.getMaxParticles ? (this.getMaxParticles() || 0) : 0;
    const gen = this._cacheGen;
    const key = `${sid}:${idx}:${maxP}:${gen}`;
    if (this.inFlight.has(key)) return this.inFlight.get(key);

    const url = `/api/vtkhdf/frame?id=${encodeURIComponent(sid)}&frame=${idx}&maxParticles=${maxP}`;

    const promise = (async () => {
      const resp = await fetch(url, signal ? { cache: "no-store", signal } : { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const frame = this.parseBinaryFrame(buf);
      if (!frame) throw new Error("Invalid SPHV frame");
      if (this.session && this.session.sessionId === sid && this._cacheGen === gen) {
        this._putCache(idx, frame, buf.byteLength);
      }
      return frame;
    })().finally(() => {
      if (this.inFlight.get(key) === promise) {
        this.inFlight.delete(key);
      }
    });

    this.inFlight.set(key, promise);
    return promise;
  }

  _putCache(idx, frame, bytes) {
    if (this.cache.has(idx)) {
      const old = this.cache.get(idx);
      this.cacheBytes -= old.bytes;
      this.cache.delete(idx);
    }
    this.cache.set(idx, { frame, bytes });
    this.cacheBytes += bytes;
    while (this.cache.size > COMPARE_LRU_MAX_FRAMES || (this.cacheBytes > COMPARE_LRU_MAX_BYTES && this.cache.size > 2)) {
      const oldestKey = this.cache.keys().next().value;
      const oldest = this.cache.get(oldestKey);
      this.cacheBytes -= oldest.bytes;
      this.cache.delete(oldestKey);
    }
  }

  _clearCache() {
    this._cacheGen++;
    if (this._seekAbort) {
      try { this._seekAbort.abort(); } catch {}
      this._seekAbort = null;
      this._seekAbortKey = null;
    }
    this.cache.clear();
    this.cacheBytes = 0;
    this.inFlight.clear();
  }

  _releaseSession() {
    if (!this.session || !this.session.sessionId) return;
    const sid = this.session.sessionId;
    this.session = null;
    try {
      fetch(`/api/vtkhdf/session?id=${encodeURIComponent(sid)}`, { method: "DELETE" }).catch(() => {});
    } catch {}
  }

  _updateUI() {
    const btnCompare = document.getElementById("btnCompare");
    const bar = document.getElementById("compareBar");
    const badgeA = document.getElementById("compareBadgeA");
    const badgeB = document.getElementById("compareBadgeB");
    const divider = document.getElementById("compareDivider");
    const btnSplit = document.getElementById("btnCompareSplit");
    const btnSwipe = document.getElementById("btnCompareSwipe");

    if (btnCompare) {
      btnCompare.classList.toggle("active", this.active);
      btnCompare.textContent = this.active ? "Comparing" : "Compare";
    }
    if (bar) bar.classList.toggle("hidden", !this.active);
    if (badgeA) badgeA.classList.toggle("hidden", !this.active);
    if (badgeB) badgeB.classList.toggle("hidden", !this.active);
    if (divider) {
      divider.classList.toggle("hidden", !this.active);
      divider.classList.toggle("swipe-mode", this.active && this.mode === "swipe");
    }
    if (btnSplit) btnSplit.classList.toggle("active", this.mode === "split");
    if (btnSwipe) btnSwipe.classList.toggle("active", this.mode === "swipe");

    this._updateControlsVisibility();
    this._updateDividerPosition();
  }

  _updateControlsVisibility() {
    const scrubWrap = document.getElementById("compareBScrubWrap");
    if (scrubWrap) {
      scrubWrap.classList.toggle("hidden", this.syncTime);
    }
  }

  _updateDividerPosition() {
    const divider = document.getElementById("compareDivider");
    if (!divider) return;
    const pct = this.mode === "swipe" ? (this.swipePos * 100) : 50;
    divider.style.left = `${pct.toFixed(2)}%`;
  }

  updateBadges(labelA, frameA) {
    if (!this.active) return;
    const badgeA = document.getElementById("compareBadgeA");
    const badgeB = document.getElementById("compareBadgeB");
    if (badgeA) {
      const tA = frameA ? `t = ${frameA.simTime.toFixed(4)} s` : "waiting…";
      const nA = frameA ? `${frameA.particleCount.toLocaleString()} pts` : "--";
      badgeA.textContent = `A · ${labelA} · ${tA} · ${nA}`;
    }
    if (badgeB && this.session) {
      const fB = this.currentFrame;
      const tB = fB ? `t = ${fB.simTime.toFixed(4)} s` : "loading…";
      const nB = fB ? `${fB.particleCount.toLocaleString()} pts` : "--";
      let dtNote = "";
      if (frameA && fB) {
        const dt = fB.simTime - frameA.simTime;
        const sign = dt >= 0 ? "+" : "";
        dtNote = ` (Δt ${sign}${dt.toFixed(4)} s)`;
      }
      badgeB.textContent = `B · ${this.session.filename} · ${tB}${dtNote} · ${nB}`;
    }
  }
}
