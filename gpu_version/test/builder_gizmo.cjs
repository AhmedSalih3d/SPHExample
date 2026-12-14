// Use the real canvas bindings, camera and geometry functions with a stub DOM.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = file => fs.readFileSync(path.join(__dirname, "../web", file), "utf8");
const controls = new Map(), events = {};
const listen = (name, fn) => { events[name] = fn; };
function control(id) {
  if (!controls.has(id)) controls.set(id, {
    getContext() {}, addEventListener: listen, style: {},
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
  });
  return controls.get(id);
}
const context = {
  structuredClone, window: { addEventListener: listen },
  document: { getElementById: control, addEventListener() {} },
  BuilderSTL: { geometry: () => null },
};
vm.runInNewContext(read("builder_gizmo.js"), context);
vm.runInNewContext(read("builder.js").replace('document.addEventListener("DOMContentLoaded", initUI);', `
  renderCanvas = refreshAfterGeometryEdit = syncAllUIFromSpec = scheduleDiscretize = () => {};
  state.spec = makeDefaultSpec();
  state.snapEnabled = false;
  state.cam = { cx: 0, cy: 0, scale: 100 };
  viewWidth = 800; viewHeight = 600;
  initGizmo();
  Object.assign(globalThis, { state, gizmo, worldToScreen, performUndo, performRedo });
`), context);
const { state, gizmo, worldToScreen } = context;
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`);
const event = (x, y) => ({ clientX: x, clientY: y, button: 0, preventDefault() {} });
const water = state.spec.shapes[1];
assert.equal(water.waterLevel, null);
water.waterLevel = 0.3; // Explicit overrides still transform with the region.
state.selection = { kind: "shape", id: water.id };
const p = worldToScreen(0.3, 0.15);
events.mousedown(event(p.x + 60, p.y));
assert.ok(gizmo.active);
events.mousemove(event(p.x + 110, p.y + 40));
close(water.x, 0.5);
close(water.y, 0);
events.keydown({ key: "Escape", preventDefault() {} });
close(water.x, 0);
assert.equal(state.undoStack.length, 0);
events.mousedown(event(p.x - 45, p.y + 45));
events.mousemove(event(p.x - 90, p.y + 90));
events.mouseup(event(0, 0));
close(water.width, 1.2);
close(water.waterLevel, 0.45);
assert.equal(state.undoStack.length, 1);
context.performUndo();
close(state.spec.shapes[1].width, 0.6);
context.performRedo();
close(state.spec.shapes[1].width, 1.2);

state.spec.dimensions = 3;
state.viewMode = "xy";
state.gizmoScope = "all";
state.transformPivot = { x: 0, y: 0 };
state.spec.shapes.push(
  { kind: "circle", cx: 1, cy: 0, radius: 2 },
  { kind: "regular_polygon", cx: 1, cy: 0, radius: 1, sides: 5 },
  { kind: "polygon", vertices: [[0,0],[2,0],[0,2]], holes: [[[0.5,0.5],[1,0.5],[0.5,1]]] },
  { kind: "stl", id: "mesh", tx: 1, ty: 0, scale: 0.001 },
);
const o = worldToScreen(0, 0);
events.mousedown(event(o.x - 47, o.y));
events.mousemove(event(o.x, o.y + 47));
events.mouseup(event(0, 0));
const [wall, rect, circle, regular, polygon, mesh] = state.spec.shapes;
close(wall.points[0][0], -1);
close(Math.sin(rect.angle), 1);
close(circle.cy, 1);
close(Math.sin(regular.angle), 1);
close(polygon.holes[0][0][0], -0.5);
close(mesh.ty, 1);
close(Math.sin(mesh.rz * Math.PI / 180), 1);
close(state.spec.probes[0].y, 1.56);
assert.equal(state.undoStack.length, 2);
const pane = { kind: "xz", x: 0, y: 0, w: 800, h: 600 };
state.camXZ = { cx: 0, cy: 0.2, scale: 100 };
assert.ok(gizmo.start(pane, { x: o.x, y: o.y - 60 }));
gizmo.move({ x: o.x, y: o.y - 110 }, false);
gizmo.finish(true);
close(wall.zMin, 0.5);
close(mesh.tz, 0.5);
close(state.spec.probes[0].z, 0.5);
state.gizmoScope = "selected";
state.selection = { kind: "shape", id: mesh.id };
state.camXZ.cy = 0.5001;
assert.ok(gizmo.start(pane, { x: o.x - 47, y: o.y }));
gizmo.move({ x: o.x, y: o.y + 47 }, true);
gizmo.finish(true);
// After the preceding Z turn, local Y points along -X. The XZ turn maps it to -Z.
close(mesh.rx, -90);
close(mesh.rz, 90);
close(mesh.scale, 0.001);
state.transformPivot = null;
state.selection = { kind: "probe", id: "p1" };
const probe = state.spec.probes[0];
state.orbit.target = [probe.x, probe.y, probe.z];
const orbit = { ...pane, kind: "3d" };
assert.ok(gizmo.start(orbit, { x: 400, y: 240 }));
gizmo.move({ x: 400, y: 210 }, false);
assert.ok(probe.z > 0.5);
gizmo.finish(false);
close(probe.z, 0.5);
state.gizmoScope = "off";
assert.equal(gizmo.start({ kind: "xy" }, o), false);
