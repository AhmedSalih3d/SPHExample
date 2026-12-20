import { connectSweepProbes } from "./sweep_probes.js";
import { connectSweepViews } from "./sweep_views.js";
import { deleteSweep } from "./sweep_delete.js";
import { createCapture, saveSnap, exportReplay } from "./simulation_export.js";

const grid = document.querySelector("main");
const play = document.querySelector("#play");
const slider = document.querySelector("#timeline");
const status = document.querySelector("#status");
const seconds = t => Number(t.toPrecision(6)) + " s";

async function loadRun(id) {
  const tile = document.createElement("article");
  tile.innerHTML = '<div><strong>Loading…</strong><time></time><a target="_blank" rel="noopener">Inspect ↗</a></div><iframe></iframe>';
  grid.append(tile);
  const frame = tile.querySelector("iframe");
  const link = tile.querySelector("a");
  link.href = "/?retained&vtkhdf=" + encodeURIComponent(id);
  const loaded = new Promise(resolve => frame.onload = resolve);
  frame.src = link.href + "&tile";
  await loaded;
  const player = await frame.contentWindow.viewerReady;
  if (!player?.session?.times.length) throw Error("Run unavailable. Reopen the saved files in Julia.");
  frame.title = tile.querySelector("strong").textContent = player.session.filename;
  return { player, clock: tile.querySelector("time"), tools: frame.contentWindow.sweepTools };
}

function nearest(times, t) {
  let lo = 0, hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo && t - times[lo - 1] <= times[lo] - t ? lo - 1 : lo;
}

async function start() {
  const query = new URLSearchParams(location.search);
  let ids = (query.get("runs") || "").split(",");
  if (query.has("folder")) {
    const response = await fetch("/api/builder/sweeps", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder: query.get("folder") }),
    });
    if (!response.ok) throw Error("Could not open this saved sweep.");
    ids = await response.json();
  }
  if (!ids.every(id => /^[a-f0-9]{16}$/.test(id))) throw Error("Invalid sweep link");
  let columns;
  function resize() {
    columns = Math.min(ids.length, Math.ceil(Math.sqrt(ids.length * innerWidth / innerHeight)),
                             Math.max(1, Math.floor(innerWidth / 360)));
    grid.style.gridTemplateColumns = `repeat(${columns}, minmax(0, 1fr))`;
  }
  resize();
  window.addEventListener("resize", resize);
  const runs = await Promise.all(ids.map(loadRun));
  const times = [...new Set(runs.flatMap(r => r.player.session.times))].sort((a,b) => a-b);
  slider.max = times.length - 1;
  slider.disabled = play.disabled = times.length < 2;
  let playing = false, generation = 0, playTimer = null;
  function pause() {
    playing = false;
    play.textContent = "Play";
    generation++;
    if (playTimer !== null) {
      clearTimeout(playTimer);
      playTimer = null;
    }
  }
  async function show(index, exporting = false) {
    const request = ++generation;
    slider.value = index;
    const t = times[index];
    status.textContent = seconds(t) + " / " + seconds(times.at(-1));
    await Promise.all(runs.map(async ({player, clock}) => {
      const i = nearest(player.session.times, t);
      const loaded = await player.seekFrame(i);
      if (exporting && !loaded) throw Error(`Could not load ${player.session.filename} at ${seconds(t)}.`);
      if (request === generation) clock.textContent = loaded ? seconds(player.session.times[i]) : "Frame unavailable";
    }));
    if (request !== generation || !playing) return;
    if (index === times.length - 1) return pause();
    playTimer = setTimeout(() => {
      playTimer = null;
      if (generation === request) show(index + 1);
    }, Math.max(16, 1000 * (times[index + 1] - t)));
  }
  slider.oninput = () => { pause(); show(Number(slider.value)); };
  play.onclick = () => {
    if (playing) return pause();
    playing = true;
    play.textContent = "Pause";
    show(Number(slider.value) === times.length - 1 ? 0 : Number(slider.value));
  };
  await show(0);
  const tiles = runs.map(run => run.tools);
  const snap = document.querySelector("#snap");
  const animation = document.querySelector("#animation");
  const remove = document.querySelector("#deleteSweep");
  if (query.has("folder")) {
    remove.hidden = false;
    remove.onclick = async () => {
      pause();
      if (await deleteSweep(query.get("folder"))) {
        location.replace("/builder.html#sweeps");
      }
    };
  }
  const capture = () => createCapture(tiles.map(tile => tile.captureView), columns);
  const lock = active => {
    grid.inert = active;
    remove.disabled = active;
    document.querySelector("#tools").disabled = active;
    slider.disabled = play.disabled = active || times.length < 2;
  };
  snap.disabled = false;
  animation.disabled = times.length < 2;
  snap.onclick = async () => {
    const resume = playing;
    const index = Number(slider.value);
    pause();
    lock(true);
    snap.disabled = animation.disabled = true;
    try {
      await show(index, true);
      await saveSnap(capture(), "sph_sweep_frame_" + index);
    } catch (err) {
      window.alert(err.message);
    } finally {
      snap.disabled = false;
      animation.disabled = times.length < 2;
      lock(false);
      if (resume) play.click();
    }
  };
  animation.onclick = async () => {
    if (animation.dataset.exporting) return;
    const index = Number(slider.value), resume = playing;
    try {
      const output = capture();
      pause();
      await exportReplay({
        button: animation, snap, lock, capture: output, name: "sph_sweep", count: times.length,
        seek: i => show(i, true),
        restore: async () => { playing = resume; play.textContent = resume ? "Pause" : "Play"; await show(index); },
      });
    } catch (err) {
      window.alert(err.message);
    }
  };
  connectSweepViews(tiles, document.querySelector("#linkViews"), document.querySelector("#fitViews"));
  const share = document.querySelector("#share");
  connectSweepProbes(tiles, () => share.checked);
  for (const tile of tiles) {
    tile.lines.setDimensions(tile.init()?.dimensions);
    tile.seek = t => { pause(); show(nearest(times, t)); };
  }
  document.querySelector("#tool").onchange = e => {
    const mode = e.target.value;
    tiles.forEach(tile => tile.setMode(mode));
    document.querySelector("#hint").textContent = {
      camera: "Shift-click to pin · Shift-drag to draw a line",
      point: "Click in a run to pin a point",
      line: "Drag in a run to draw · Drag a handle to edit",
    }[mode];
  };
  document.querySelector("#fluid").onchange = e => tiles.forEach(tile => tile.setFluidOnly(e.target.checked));
  document.querySelector("#history").onchange = e => tiles.forEach(tile => tile.showMeasurements(e.target.checked));
  document.querySelector("#clear").onclick = () => {
    for (const tile of tiles) {
      tile.pins.clearPins();
      tile.lines.clear();
    }
  };
  document.querySelector("#tools").disabled = false;
}

start().catch(error => { status.textContent = error.message; });
