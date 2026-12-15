"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8");
function section(start, end) {
  const i = source.indexOf(start);
  const j = source.indexOf(end, i);
  assert(i >= 0 && j > i);
  return source.slice(i, j);
}

const callbacks = [];
const completions = [];
const draws = [];
const canvas = { classList: { contains: () => false } };
const window = {};
for (const target of [canvas, window]) {
  target.addEventListener = (name, handler) => { target[name] = handler; };
}
const renderer = {
  ready: true, pendingDraws: 0,
  device: { queue: { onSubmittedWorkDone: () => new Promise(resolve => completions.push(resolve)) } },
};
const camera = vm.runInNewContext([
  section("class Camera {", "class WebGPURenderer"),
  "const camera = new Camera();",
  section("const MAX_PENDING_DRAWS", "function renderTick"),
  `function renderTick() {
    appState.rafScheduled = appState.dirty = false;
    draws.push(camera.yaw);
    trackPreviewDraw(renderer);
  }`,
  section("// Mouse camera controls", "// Keyboard shortcuts"),
  "camera",
].join("\n"), {
  draws,
  window, renderer, $: () => canvas, lineProbe: { hasLine: () => false },
  appState: {}, requestAnimationFrame: fn => callbacks.push(fn),
});

async function testOrbit() {
  canvas.mousedown({ button: 0, clientX: 0, clientY: 0 });
  for (let x = 1; x <= 500; x++) {
    window.mousemove({ buttons: 1, clientX: x, clientY: x });
    callbacks.shift()?.();
  }
  assert.equal(draws.length, 2);
  assert.notEqual(draws[1], camera.yaw);
  completions.shift()();
  await Promise.resolve();
  callbacks.shift()();
  assert.equal(draws[2], camera.yaw);
  window.blur();
  window.mousemove({ buttons: 1, clientX: 0, clientY: 0 });
  assert.equal(camera.yaw, draws[2]);
  canvas.mousedown({ button: 0, clientX: 0, clientY: 0 });
  window.mousemove({ buttons: 0, clientX: 10, clientY: 10 });
  assert.equal(camera.yaw, draws[2]);
}
testOrbit();
