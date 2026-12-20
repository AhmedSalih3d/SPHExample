// .vtkhdf File Upload, Local Workspace Browser & Full-Result VCR Playback Engine
// Connects to:
//   POST   /api/vtkhdf/upload?filename=<encodedName>
//   POST   /api/vtkhdf/open      (JSON { path })
//   GET    /api/vtkhdf/list
//   GET    /api/vtkhdf/frame?id=<sessionId>&frame=<idx>&maxParticles=<N>
//   DELETE /api/vtkhdf/session?id=<sessionId>

const LRU_MAX_FRAMES = 48;
const LRU_MAX_BYTES = 160 * 1024 * 1024;

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "--";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

function formatMtime(mtime) {
  if (!mtime) return "";
  try {
    const d = typeof mtime === "number"
      ? new Date(mtime > 1e12 ? mtime : mtime * 1000)
      : new Date(mtime);
    if (Number.isNaN(d.getTime())) return String(mtime);
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) +
      " " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

export class VtkhdfPlayer {
  constructor({ parseBinaryFrame, getMaxParticles, onSessionOpened, onFrameReady, onExitToLive, onPreloadFrame, onClearGpuPreload, getGpuPreloadStats }) {
    this.parseBinaryFrame = parseBinaryFrame;
    this.getMaxParticles = getMaxParticles;
    this.onSessionOpened = onSessionOpened;
    this.onFrameReady = onFrameReady;
    this.onExitToLive = onExitToLive;
    this.onPreloadFrame = onPreloadFrame;
    this.onClearGpuPreload = onClearGpuPreload;
    this.getGpuPreloadStats = getGpuPreloadStats;

    this.active = false;
    this.session = null; // { sessionId, filename, frameCount, times, simInit, measurementHistory, floatingFrames }
    this.currentIdx = 0;
    this.currentFrame = null;

    this.playing = false;
    this.loop = true;
    this.speed = 1; // 0.25 | 0.5 | 1 | 2 | 4 | "max"
    this._playTimer = null;
    this._seekSeq = 0;
    this._cacheGen = 0;
    this._seekAbort = null;
    this._seekAbortKey = null;
    this._scrubRafId = 0;
    this._pendingScrubIdx = -1;

    // LRU frame cache
    this.cache = new Map(); // idx -> { frame, bytes }
    this.cacheBytes = 0;
    this.inFlight = new Map(); // `${sessionId}:${idx}:${maxP}:${gen}` -> Promise<frame>

    // GPU-resident front-loaded frames (lightweight metadata only; particle bytes live in VRAM)
    this.gpuMeta = new Map(); // idx -> metadata frame object (gpuResident: true)
    this.preloading = false;
    this._preloadAbort = null;

    // Modal state
    this.modalOpen = false;
    this.activeTab = "upload"; // upload | local | path
    this.localFiles = [];
    this.localFilter = "";
    this._activeXhr = null;
    this._modalOnLoaded = null;
    this._bound = false;
  }

  bindUI() {
    if (this._bound) return;
    this._bound = true;

    const btnOpen = document.getElementById("btnOpenVtkhdf");
    if (btnOpen) btnOpen.addEventListener("click", () => this.openModal());

    const modal = document.getElementById("vtkhdfModal");
    const btnClose = document.getElementById("btnVtkModalClose");
    if (btnClose) btnClose.addEventListener("click", () => this.closeModal());
    if (modal) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) this.closeModal();
      });
    }

    // Modal tabs
    document.querySelectorAll("[data-vtk-tab]").forEach((btn) => {
      btn.addEventListener("click", () => this._switchTab(btn.dataset.vtkTab));
    });

    // File picker & modal dropzone
    const fileInput = document.getElementById("inpVtkFile");
    const dropZone = document.getElementById("vtkDropZone");
    if (dropZone && fileInput) {
      dropZone.addEventListener("click", () => fileInput.click());
      dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
      });
      dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
      dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove("drag-over");
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f) this.uploadFile(f);
      });
      fileInput.addEventListener("change", () => {
        const f = fileInput.files && fileInput.files[0];
        if (f) this.uploadFile(f);
        fileInput.value = "";
      });
    }

    // Local workspace search & refresh
    const searchInput = document.getElementById("inpVtkSearch");
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        this.localFilter = e.target.value.trim().toLowerCase();
        this._renderLocalFileList();
      });
    }
    const btnRefresh = document.getElementById("btnVtkRefresh");
    if (btnRefresh) btnRefresh.addEventListener("click", () => this.refreshLocalFiles());

    // Direct path open
    const pathInput = document.getElementById("inpVtkPath");
    const btnOpenPath = document.getElementById("btnVtkOpenPath");
    if (btnOpenPath && pathInput) {
      const submit = () => {
        const p = pathInput.value.trim();
        if (p) this.openLocalPath(p);
      };
      btnOpenPath.addEventListener("click", submit);
      pathInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") submit();
      });
    }

    // VCR timeline controls
    const btnBackLive = document.getElementById("btnBackToLive");
    if (btnBackLive) btnBackLive.addEventListener("click", () => this.exitToLive());

    const btnPlay = document.getElementById("btnVtkPlay");
    if (btnPlay) btnPlay.addEventListener("click", () => this.togglePlay());

    const btnPrev = document.getElementById("btnVtkPrev");
    if (btnPrev) btnPrev.addEventListener("click", () => { this.pause(); this.step(-1); });

    const btnNext = document.getElementById("btnVtkNext");
    if (btnNext) btnNext.addEventListener("click", () => { this.pause(); this.step(1); });

    const btnLoop = document.getElementById("btnVtkLoop");
    if (btnLoop) {
      btnLoop.addEventListener("click", () => {
        this.loop = !this.loop;
        btnLoop.classList.toggle("active", this.loop);
      });
    }

    const selSpeed = document.getElementById("selVtkSpeed");
    if (selSpeed) {
      selSpeed.addEventListener("change", (e) => {
        const v = e.target.value;
        this.speed = v === "max" ? "max" : (parseFloat(v) || 1);
      });
    }

    const scrubber = document.getElementById("sldVtkTimeline");
    if (scrubber) {
      scrubber.addEventListener("input", (e) => {
        this.pause();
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

    const btnPreload = document.getElementById("btnVtkPreloadGpu");
    if (btnPreload) {
      btnPreload.addEventListener("click", () => {
        if (this.preloading) {
          this.cancelPreload();
        } else if (this.gpuMeta.size > 0) {
          this.clearGpuPreload();
        } else {
          this.preloadToGpu();
        }
      });
    }

    // Full-window drag-and-drop overlay for instant .vtkhdf loading
    const globalOverlay = document.getElementById("globalDropOverlay");
    let dragDepth = 0;
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");

    window.addEventListener("dragenter", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth++;
      if (globalOverlay && !this.modalOpen) globalOverlay.classList.remove("hidden");
    });
    window.addEventListener("dragover", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
    });
    window.addEventListener("dragleave", (e) => {
      if (!hasFiles(e)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0 && globalOverlay) globalOverlay.classList.add("hidden");
    });
    window.addEventListener("drop", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth = 0;
      if (globalOverlay) globalOverlay.classList.add("hidden");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || files.length === 0) return;
      const vtkFile = Array.from(files).find((f) => /\.(vtkhdf|h5|hdf5)$/i.test(f.name)) || files[0];
      if (vtkFile) {
        this.openModal("upload");
        this.uploadFile(vtkFile);
      }
    });

    // Best-effort cleanup on page unload
    window.addEventListener("beforeunload", () => {
      if (this.session && this.session.sessionId && this.session.sessionId !== this.retainedId) {
        try {
          fetch(`/api/vtkhdf/session?id=${encodeURIComponent(this.session.sessionId)}`, {
            method: "DELETE",
            keepalive: true,
          });
        } catch {}
      }
    });
  }

  openModal(tab = null, opts = {}) {
    this.modalOpen = true;
    this._modalOnLoaded = typeof opts.onLoaded === "function" ? opts.onLoaded : null;
    const titleEl = document.getElementById("vtkModalTitle");
    const subEl = document.getElementById("vtkModalSub");
    if (titleEl) {
      titleEl.textContent = opts.title || "Open .vtkhdf Result File";
    }
    if (subEl) {
      subEl.textContent = opts.subtitle || "Upload a file, browse local workspace outputs, or open any path for full-result WebGPU playback.";
    }
    const modal = document.getElementById("vtkhdfModal");
    if (modal) modal.classList.remove("hidden");
    this._setStatus("", "");
    if (tab) this._switchTab(tab);
    else this._switchTab(this.activeTab);
    if (this.activeTab === "local" || this.localFiles.length === 0) {
      this.refreshLocalFiles();
    }
  }

  closeModal() {
    this.modalOpen = false;
    this._modalOnLoaded = null;
    const modal = document.getElementById("vtkhdfModal");
    if (modal) modal.classList.add("hidden");
  }

  _handleLoadedSession(data) {
    const cb = this._modalOnLoaded;
    this.closeModal();
    if (cb) {
      cb(data);
    } else {
      this._activateSession(data);
    }
  }

  _switchTab(tab) {
    this.activeTab = tab;
    document.querySelectorAll("[data-vtk-tab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.vtkTab === tab);
    });
    document.querySelectorAll(".vtk-tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `vtkTab-${tab}`);
    });
    if (tab === "local" && this.localFiles.length === 0) {
      this.refreshLocalFiles();
    }
  }

  _setStatus(text, kind = "") {
    const el = document.getElementById("vtkModalStatus");
    if (!el) return;
    el.textContent = text;
    el.className = "vtk-status" + (kind ? ` vtk-status-${kind}` : "") + (text ? "" : " hidden");
  }

  _setUploadProgress(pct, detail) {
    const wrap = document.getElementById("vtkUploadProgress");
    const bar = document.getElementById("vtkUploadBar");
    const lbl = document.getElementById("vtkUploadLabel");
    if (!wrap) return;
    if (pct === null) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    if (bar) bar.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
    if (lbl) lbl.textContent = detail || `${pct.toFixed(0)}%`;
  }

  // ---------------------------------------------------------------------------
  // Upload, List & Open REST API
  // ---------------------------------------------------------------------------
  uploadFile(file) {
    if (!file) return;
    if (this._activeXhr) {
      try { this._activeXhr.abort(); } catch {}
      this._activeXhr = null;
    }
    this._setStatus(`Uploading ${file.name} (${formatBytes(file.size)})…`, "info");
    this._setUploadProgress(0, `0% · 0 B / ${formatBytes(file.size)}`);

    const xhr = new XMLHttpRequest();
    this._activeXhr = xhr;
    const url = `/api/vtkhdf/upload?filename=${encodeURIComponent(file.name)}`;
    const tStart = performance.now();

    xhr.open("POST", url, true);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");

    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable) return;
      const pct = (ev.loaded / Math.max(ev.total, 1)) * 100;
      const elapsed = Math.max((performance.now() - tStart) / 1000, 0.05);
      const speed = ev.loaded / elapsed;
      if (pct >= 99.9) {
        this._setUploadProgress(100, `Uploaded ${formatBytes(ev.total)} · Indexing VTKHDF frames on server…`);
        this._setStatus("Indexing VTKHDF metadata & frames on server…", "info");
      } else {
        this._setUploadProgress(pct, `${pct.toFixed(0)}% · ${formatBytes(ev.loaded)} / ${formatBytes(ev.total)} (${formatBytes(speed)}/s)`);
      }
    };

    xhr.onload = () => {
      this._activeXhr = null;
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data = JSON.parse(xhr.responseText);
          this._setUploadProgress(null);
          this._handleLoadedSession(data);
        } catch (err) {
          this._setUploadProgress(null);
          this._setStatus(`Invalid server response: ${err.message}`, "error");
        }
      } else {
        this._setUploadProgress(null);
        this._setStatus(`Upload failed (HTTP ${xhr.status}): ${xhr.responseText || xhr.statusText}`, "error");
      }
    };

    xhr.onerror = () => {
      this._activeXhr = null;
      this._setUploadProgress(null);
      this._setStatus("Network error uploading .vtkhdf file. Is the LiveViewer server running?", "error");
    };

    xhr.send(file);
  }

  async refreshLocalFiles() {
    const listEl = document.getElementById("vtkLocalList");
    if (listEl) listEl.innerHTML = `<div class="vtk-empty">Scanning workspace for .vtkhdf files…</div>`;
    try {
      const resp = await fetch("/api/vtkhdf/list", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      this.localFiles = Array.isArray(data.files) ? data.files : [];
      this._renderLocalFileList();
    } catch (err) {
      if (listEl) {
        listEl.innerHTML = `<div class="vtk-empty vtk-err">Could not list workspace files: ${err.message}</div>`;
      }
    }
  }

  _renderLocalFileList() {
    const listEl = document.getElementById("vtkLocalList");
    const countEl = document.getElementById("vtkLocalCount");
    if (!listEl) return;

    const q = this.localFilter;
    const filtered = q
      ? this.localFiles.filter((f) =>
          (f.name && f.name.toLowerCase().includes(q)) ||
          (f.relPath && f.relPath.toLowerCase().includes(q)) ||
          (f.category && f.category.toLowerCase().includes(q))
        )
      : this.localFiles;

    if (countEl) countEl.textContent = `${filtered.length} / ${this.localFiles.length} files`;
    if (filtered.length === 0) {
      listEl.innerHTML = `<div class="vtk-empty">${this.localFiles.length === 0 ? "No .vtkhdf files found in workspace." : "No matching .vtkhdf files."}</div>`;
      return;
    }

    listEl.innerHTML = "";
    for (const f of filtered) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "vtk-file-row";
      const cat = f.category ? `<span class="vtk-cat-pill">${f.category}</span>` : "";
      row.innerHTML = `
        <div class="vtk-file-main">
          <div class="vtk-file-name">${f.name || f.path} ${cat}</div>
          <div class="vtk-file-path mono">${f.relPath || f.path}</div>
        </div>
        <div class="vtk-file-meta mono">
          <span>${formatBytes(f.sizeBytes)}</span>
          <span class="muted">${formatMtime(f.mtime)}</span>
        </div>
      `;
      row.addEventListener("click", () => this.openLocalPath(f.path));
      listEl.appendChild(row);
    }
  }

  async attachSessionById(sessionId) {
    if (!sessionId) return;
    try {
      const resp = await fetch(`/api/vtkhdf/session?id=${encodeURIComponent(sessionId)}`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      this._activateSession(data);
    } catch (err) {
      this._setStatus(`Failed to attach VTKHDF session ${sessionId}: ${err.message}`, "error");
    }
  }

  async openLocalPath(path) {
    this._setStatus(`Opening ${path}…`, "info");
    try {
      const resp = await fetch("/api/vtkhdf/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      if (!resp.ok) {
        const txt = await resp.text();
        throw new Error(txt || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      this._handleLoadedSession(data);
    } catch (err) {
      this._setStatus(`Failed to open file: ${err.message}`, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // Session Lifecycle, LRU Cache & Prefetching
  // ---------------------------------------------------------------------------
  _deleteServerSession(sessionId) {
    if (!sessionId || sessionId === this.retainedId) return;
    try {
      fetch(`/api/vtkhdf/session?id=${encodeURIComponent(sessionId)}`, { method: "DELETE" }).catch(() => {});
    } catch {}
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
    this.clearGpuPreload();
  }

  cancelPreload() {
    if (this._preloadAbort) {
      try { this._preloadAbort.abort(); } catch {}
      this._preloadAbort = null;
    }
    this.preloading = false;
    this._syncPreloadButton();
  }

  clearGpuPreload() {
    this.cancelPreload();
    this.gpuMeta.clear();
    if (typeof this.onClearGpuPreload === "function") {
      this.onClearGpuPreload();
    }
    this._syncPreloadButton();
  }

  _syncPreloadButton() {
    const btn = document.getElementById("btnVtkPreloadGpu");
    if (!btn) return;
    if (!this.active || !this.session) {
      btn.textContent = "⚡ Preload GPU";
      btn.classList.remove("active");
      return;
    }
    const total = this.session.frameCount || 0;
    const loaded = this.gpuMeta.size;
    const stats = typeof this.getGpuPreloadStats === "function" ? this.getGpuPreloadStats() : null;
    const bytesStr = stats ? formatBytes(stats.bytes) : "";
    if (this.preloading) {
      btn.textContent = `⏳ ${loaded}/${total}`;
      btn.classList.add("active");
      btn.title = `Preloading to GPU VRAM (${loaded}/${total}, ${bytesStr}) — click to cancel`;
    } else if (loaded > 0) {
      btn.textContent = `⚡ GPU ${loaded}/${total}`;
      btn.classList.add("active");
      btn.title = `${loaded}/${total} frames resident in GPU VRAM (${bytesStr}) — click to free VRAM`;
    } else {
      btn.textContent = "⚡ Preload GPU";
      btn.classList.remove("active");
      btn.title = "Front-load all VTKHDF frames into GPU VRAM for instant zero-copy playback";
    }
  }

  async preloadToGpu() {
    if (!this.active || !this.session || this.preloading) return;
    if (typeof this.onPreloadFrame !== "function") return;
    const sid = this.session.sessionId;
    const total = this.session.frameCount || 0;
    if (total === 0) return;

    this.clearGpuPreload();
    this.preloading = true;
    const ac = new AbortController();
    this._preloadAbort = ac;
    this._syncPreloadButton();

    const maxP = typeof this.getMaxParticles === "function" ? (this.getMaxParticles() || 0) : 0;
    const url = `/api/vtkhdf/stream?id=${encodeURIComponent(sid)}&maxParticles=${maxP}`;

    try {
      const resp = await fetch(url, { cache: "no-store", signal: ac.signal });
      if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);
      const reader = resp.body.getReader();

      let buf = new Uint8Array(4 * 1024 * 1024);
      let readPos = 0;
      let writePos = 0;
      let frameIdx = 0;

      const appendBytes = (chunk) => {
        const avail = writePos - readPos;
        const needed = avail + chunk.byteLength;
        if (needed > buf.byteLength) {
          let newCap = buf.byteLength;
          while (newCap < needed) newCap *= 2;
          const next = new Uint8Array(newCap);
          if (avail > 0) next.set(buf.subarray(readPos, writePos), 0);
          buf = next;
          readPos = 0;
          writePos = avail;
        } else if (writePos + chunk.byteLength > buf.byteLength) {
          if (avail > 0) buf.copyWithin(0, readPos, writePos);
          readPos = 0;
          writePos = avail;
        }
        buf.set(chunk, writePos);
        writePos += chunk.byteLength;
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!this.active || !this.session || this.session.sessionId !== sid || ac.signal.aborted) {
          try { reader.cancel(); } catch {}
          break;
        }
        if (value && value.byteLength > 0) {
          appendBytes(value);
        }

        while (writePos - readPos >= 4) {
          const dv = new DataView(buf.buffer, buf.byteOffset + readPos, 4);
          const frameLen = dv.getUint32(0, true);
          if (writePos - readPos < 4 + frameLen) break;

          const slice = buf.slice(readPos + 4, readPos + 4 + frameLen);
          readPos += 4 + frameLen;
          if (readPos === writePos) {
            readPos = 0;
            writePos = 0;
          }

          const frame = this.parseBinaryFrame(slice.buffer);
          if (frame) {
            const ok = this.onPreloadFrame(frameIdx, frame);
            if (!ok) {
              // Hit GPU VRAM budget; stop preloading and keep frames loaded so far
              try { reader.cancel(); } catch {}
              ac.abort();
              break;
            }
            // Store lightweight metadata only; drop ArrayBuffer so JS RAM stays near zero
            this.gpuMeta.set(frameIdx, {
              gpuResident: true,
              vtkFrameIdx: frameIdx,
              frameIndex: frame.frameIndex,
              simTime: frame.simTime,
              dt: frame.dt,
              particleCount: frame.particleCount,
              gridCellCount: 0,
              dimensions: frame.dimensions,
              bboxMin: frame.bboxMin,
              bboxMax: frame.bboxMax,
              maxSpeed: frame.maxSpeed,
              fieldMask: frame.fieldMask,
              flags: frame.flags,
              buffer: null,
            });
            // Evict CPU LRU copy of this frame since it is now in VRAM
            if (this.cache.has(frameIdx)) {
              this.cacheBytes -= this.cache.get(frameIdx).bytes;
              this.cache.delete(frameIdx);
            }
          }
          frameIdx++;
          if (frameIdx % 4 === 0 || frameIdx === total) {
            this._syncPreloadButton();
          }
        }
      }
    } catch (err) {
      if (err && err.name !== "AbortError") {
        console.warn("VTKHDF GPU preload stopped:", err);
      }
    } finally {
      if (this._preloadAbort === ac) {
        this._preloadAbort = null;
      }
      this.preloading = false;
      this._syncPreloadButton();
    }
  }

  invalidateForMaxParticles() {
    if (!this.active || !this.session) return;
    this._clearCache();
    this.seekFrame(this.currentIdx);
  }

  _activateSession(data) {
    this.pause();
    if (this.session && this.session.sessionId && this.session.sessionId !== data.sessionId) {
      this._deleteServerSession(this.session.sessionId);
    }
    this._clearCache();

    const frameCount = Math.max(0, Number(data.frameCount) || 0);
    const pointCounts = Array.isArray(data.pointCounts) ? data.pointCounts : [];
    this.session = {
      sessionId: data.sessionId,
      filename: data.filename || "result.vtkhdf",
      frameCount,
      times: Array.isArray(data.times) ? data.times : [],
      pointCounts,
      simInit: data.simInit || null,
      measurementHistory: data.measurementHistory || null,
      floatingFrames: Array.isArray(data.floatingFrames) ? data.floatingFrames : null,
    };
    this.active = true;
    this.currentIdx = 0;
    this.currentFrame = null;

    this._syncTimelineUI();
    this._syncPreloadButton();
    if (typeof this.onSessionOpened === "function") {
      this.onSessionOpened(this.session);
    }
    if (frameCount > 0) {
      this.seekFrame(0);
      // Automatically front-load into GPU VRAM when estimated footprint <= 512 MiB
      const maxP = typeof this.getMaxParticles === "function" ? (this.getMaxParticles() || 0) : 0;
      let estParticles = 0;
      for (let i = 0; i < pointCounts.length; i++) {
        const c = Number(pointCounts[i]) || 0;
        estParticles += (maxP > 0 && c > maxP) ? maxP : c;
      }
      const estBytes = estParticles * 32;
      if (!this.retainedId && frameCount > 1 && estBytes > 0 && estBytes <= 512 * 1024 * 1024) {
        this.preloadToGpu();
      }
    }
  }

  exitToLive() {
    if (!this.active) return;
    this.pause();
    const sid = this.session && this.session.sessionId;
    this.active = false;
    this.session = null;
    this.currentFrame = null;
    this._clearCache();
    this._deleteServerSession(sid);
    this._syncTimelineUI();
    if (typeof this.onExitToLive === "function") {
      this.onExitToLive();
    }
  }

  _cacheGet(idx) {
    const entry = this.cache.get(idx);
    if (!entry) return null;
    // Touch LRU order
    this.cache.delete(idx);
    this.cache.set(idx, entry);
    return entry.frame;
  }

  _cachePut(idx, frame) {
    const bytes = frame && frame.buffer ? frame.buffer.byteLength : 0;
    if (this.cache.has(idx)) {
      const old = this.cache.get(idx);
      this.cacheBytes -= old.bytes;
      this.cache.delete(idx);
    }
    this.cache.set(idx, { frame, bytes });
    this.cacheBytes += bytes;

    while (this.cache.size > 1 && (this.cache.size > LRU_MAX_FRAMES || this.cacheBytes > LRU_MAX_BYTES)) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey === this.currentIdx && this.cache.size > 1) {
        // Keep current frame pinned; evict next oldest
        const iter = this.cache.keys();
        iter.next();
        const secondKey = iter.next().value;
        const entry = this.cache.get(secondKey);
        this.cacheBytes -= entry.bytes;
        this.cache.delete(secondKey);
      } else {
        const entry = this.cache.get(oldestKey);
        this.cacheBytes -= entry.bytes;
        this.cache.delete(oldestKey);
      }
    }
  }

  async fetchFrame(idx, { signal = null } = {}) {
    if (!this.active || !this.session) return null;
    const count = this.session.frameCount;
    if (idx < 0 || idx >= count) return null;

    const cached = this._cacheGet(idx);
    if (cached) return cached;

    const sid = this.session.sessionId;
    const maxP = typeof this.getMaxParticles === "function" ? (this.getMaxParticles() || 0) : 0;
    const gen = this._cacheGen;
    const key = `${sid}:${idx}:${maxP}:${gen}`;
    if (this.inFlight.has(key)) return this.inFlight.get(key);

    const url = `/api/vtkhdf/frame?id=${encodeURIComponent(sid)}&frame=${idx}&maxParticles=${maxP}`;

    const promise = fetch(url, signal ? { cache: "no-store", signal } : { cache: "no-store" })
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.arrayBuffer();
      })
      .then((buf) => {
        const frame = this.parseBinaryFrame(buf);
        if (!frame) throw new Error("Invalid SPHV binary frame");
        if (this.session && this.session.sessionId === sid && this._cacheGen === gen) {
          this._cachePut(idx, frame);
        }
        return frame;
      })
      .finally(() => {
        if (this.inFlight.get(key) === promise) {
          this.inFlight.delete(key);
        }
      });

    this.inFlight.set(key, promise);
    return promise;
  }

  _prefetchAround(idx) {
    if (!this.active || !this.session) return;
    const n = this.session.frameCount;
    if (n <= 1) return;
    for (const offset of [1, 2]) {
      let nextIdx = idx + offset;
      if (nextIdx >= n) {
        if (!this.loop) continue;
        nextIdx %= n;
      }
      if (!this.cache.has(nextIdx) && !this.gpuMeta.has(nextIdx)) {
        this.fetchFrame(nextIdx).catch(() => {});
      }
    }
  }

  async seekFrame(idx) {
    if (!this.active || !this.session || this.session.frameCount === 0) return false;
    const clamped = Math.max(0, Math.min(this.session.frameCount - 1, Math.round(idx)));
    const seq = ++this._seekSeq;
    this.currentIdx = clamped;

    // Instant zero-copy fast path when frame is resident in GPU VRAM
    const gpuFrame = this.gpuMeta.get(clamped);
    if (gpuFrame) {
      if (this._seekAbort) {
        try { this._seekAbort.abort(); } catch {}
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      this.currentFrame = gpuFrame;
      this._setLoading(false);
      this._syncTimelineReadout();
      if (typeof this.onFrameReady === "function") {
        this.onFrameReady(gpuFrame, clamped, this.session);
      }
      return true;
    }

    const cached = this._cacheGet(clamped);
    if (cached) {
      if (this._seekAbort) {
        try { this._seekAbort.abort(); } catch {}
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      this.currentFrame = cached;
      this._setLoading(false);
      this._syncTimelineReadout();
      if (typeof this.onFrameReady === "function") {
        this.onFrameReady(cached, clamped, this.session);
      }
      this._prefetchAround(clamped);
      return true;
    }

    const sid = this.session.sessionId;
    const maxP = typeof this.getMaxParticles === "function" ? (this.getMaxParticles() || 0) : 0;
    const seekKey = `${sid}:${clamped}:${maxP}:${this._cacheGen}`;

    this._setLoading(true);
    this._syncTimelineReadout();

    // Reuse an in-flight prefetch or identical active seek without issuing a duplicate fetch
    const existing = this.inFlight.get(seekKey);
    if (existing) {
      if (this._seekAbort && this._seekAbortKey !== seekKey) {
        try { this._seekAbort.abort(); } catch {}
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      try {
        const frame = await existing;
        if (!this.active || !this.session || seq !== this._seekSeq || !frame) return false;
        this.currentFrame = frame;
        this._setLoading(false);
        this._syncTimelineReadout();
        if (typeof this.onFrameReady === "function") {
          this.onFrameReady(frame, clamped, this.session);
        }
        this._prefetchAround(clamped);
        return true;
      } catch (err) {
        if (seq === this._seekSeq) this._setLoading(false);
        if (err && err.name !== "AbortError") {
          console.warn("VTKHDF frame seek failed:", err);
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
      const frame = await this.fetchFrame(clamped, { signal: ac.signal });
      if (this._seekAbort === ac) {
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      if (!this.active || !this.session || seq !== this._seekSeq || !frame) return false;
      this.currentFrame = frame;
      this._setLoading(false);
      this._syncTimelineReadout();
      if (typeof this.onFrameReady === "function") {
        this.onFrameReady(frame, clamped, this.session);
      }
      this._prefetchAround(clamped);
      return true;
    } catch (err) {
      if (this._seekAbort === ac) {
        this._seekAbort = null;
        this._seekAbortKey = null;
      }
      if (seq === this._seekSeq) this._setLoading(false);
      if (err && err.name !== "AbortError") {
        console.warn("VTKHDF frame seek failed:", err);
      }
      return false;
    }
  }

  seekTime(targetTime) {
    if (!this.active || !this.session || this.session.frameCount === 0) return;
    const times = this.session.times;
    if (!times || times.length === 0) return;
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < times.length; i++) {
      const d = Math.abs(times[i] - targetTime);
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = i;
      }
    }
    this.pause();
    this.seekFrame(bestIdx);
  }

  step(delta) {
    if (!this.active || !this.session || this.session.frameCount === 0) return;
    const n = this.session.frameCount;
    let next = this.currentIdx + delta;
    if (next < 0) next = this.loop ? n - 1 : 0;
    if (next >= n) next = this.loop ? 0 : n - 1;
    this.seekFrame(next);
  }

  // ---------------------------------------------------------------------------
  // VCR Playback Loop
  // ---------------------------------------------------------------------------
  togglePlay() {
    if (this.playing) this.pause();
    else this.play();
  }

  play() {
    if (!this.active || !this.session || this.session.frameCount <= 1) return;
    if (this.playing) return;
    if (this.currentIdx >= this.session.frameCount - 1) {
      this.currentIdx = 0;
    }
    this.playing = true;
    this._lastRafTs = 0;
    this._accMs = 0;
    this._syncPlayButton();
    this._scheduleNextPlaybackTick();
  }

  pause() {
    this.playing = false;
    if (this._playTimer) {
      clearTimeout(this._playTimer);
      this._playTimer = null;
    }
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    this._syncPlayButton();
  }

  _computeFrameDelayMs(currIdx, nextIdx) {
    if (this.speed === "max") return 1;
    const spd = Number(this.speed) || 1;
    const times = this.session && this.session.times;
    let baseMs = 50; // 20 fps default fallback
    if (times && nextIdx > currIdx && Number.isFinite(times[nextIdx]) && Number.isFinite(times[currIdx])) {
      const dtSim = times[nextIdx] - times[currIdx];
      if (dtSim > 0) {
        // Real-time when output interval is typical (10ms..250ms), gracefully clamped for micro/macro timescales
        baseMs = Math.max(16, Math.min(250, dtSim * 1000));
      }
    }
    return Math.max(8, baseMs / spd);
  }

  _scheduleNextPlaybackTick() {
    if (!this.playing || !this.active || !this.session) return;
    const n = this.session.frameCount;
    let nextIdx = this.currentIdx + 1;
    if (nextIdx >= n) {
      if (this.loop) nextIdx = 0;
      else {
        this.pause();
        return;
      }
    }
    if (this.gpuMeta.has(nextIdx)) {
      this._rafId = requestAnimationFrame((now) => {
        this._rafId = null;
        if (!this.playing || !this.active || !this.session) return;
        if (this.speed === "max") {
          this.seekFrame(nextIdx);
          this._scheduleNextPlaybackTick();
          return;
        }
        const dt = this._lastRafTs > 0 ? Math.min(now - this._lastRafTs, 100) : 0;
        this._lastRafTs = now;
        this._accMs += dt;
        const targetDelay = this._computeFrameDelayMs(this.currentIdx, nextIdx);
        if (this._accMs >= targetDelay) {
          this._accMs = Math.min(this._accMs - targetDelay, targetDelay);
          this.seekFrame(nextIdx);
        }
        this._scheduleNextPlaybackTick();
      });
      return;
    }

    const delayMs = this._computeFrameDelayMs(this.currentIdx, nextIdx);
    const t0 = performance.now();

    this._playTimer = setTimeout(async () => {
      this._playTimer = null;
      if (!this.playing || !this.active || !this.session) return;
      const ok = await this.seekFrame(nextIdx);
      if (!this.playing || !this.active) return;
      if (!ok) {
        this.pause();
        return;
      }
      if (this.speed === "max") {
        requestAnimationFrame(() => this._scheduleNextPlaybackTick());
      } else {
        // Schedule next tick immediately (subtracting fetch overhead is handled by delay)
        const spent = performance.now() - t0;
        if (spent >= delayMs) {
          requestAnimationFrame(() => this._scheduleNextPlaybackTick());
        } else {
          this._scheduleNextPlaybackTick();
        }
      }
    }, delayMs);
  }

  // ---------------------------------------------------------------------------
  // UI Sync Helpers
  // ---------------------------------------------------------------------------
  _setLoading(flag) {
    const el = document.getElementById("vtkLoadSpinner");
    if (el) el.classList.toggle("hidden", !flag);
  }

  _syncPlayButton() {
    const btn = document.getElementById("btnVtkPlay");
    if (!btn) return;
    btn.textContent = this.playing ? "❚❚" : "▶";
    btn.classList.toggle("active", this.playing);
    btn.title = this.playing ? "Pause playback (Space)" : "Play VTKHDF (Space)";
  }

  _syncTimelineUI() {
    const liveBar = document.getElementById("liveTimelineBar");
    const vtkBar = document.getElementById("vtkTimelineBar");
    if (liveBar) liveBar.classList.toggle("hidden", this.active);
    if (vtkBar) vtkBar.classList.toggle("hidden", !this.active);
    this._syncPlayButton();
    this._syncTimelineReadout();
  }

  _syncTimelineReadout() {
    if (!this.active || !this.session) return;
    const n = this.session.frameCount;
    const sld = document.getElementById("sldVtkTimeline");
    if (sld) {
      sld.max = Math.max(0, n - 1);
      sld.value = this.currentIdx;
    }
    const t = this.currentFrame
      ? this.currentFrame.simTime
      : (this.session.times[this.currentIdx] || 0);
    const lbl = document.getElementById("lblVtkTimeline");
    if (lbl) {
      lbl.textContent = `Frame ${this.currentIdx + 1} / ${n} · t=${Number(t).toFixed(4)}s`;
    }
  }
}
