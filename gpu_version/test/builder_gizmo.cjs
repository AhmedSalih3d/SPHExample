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
    getContext() {}, addEventListener(name, fn) { this[name] = fn; listen(name, fn); },
    style: {}, classList: { add() {}, remove() {}, toggle() {} }, querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
  });
  return controls.get(id);
}
const context = {
  structuredClone, window: { addEventListener: listen },
  document: { getElementById: control, addEventListener() {}, querySelectorAll: () => [] },
  atob,
};
vm.runInNewContext(read("builder_stl.js") + "\nglobalThis.BuilderSTL = BuilderSTL;", context);
const preview = context.BuilderSTL;
const triangle = Buffer.alloc(36);
triangle.writeFloatLE(1, 12);
triangle.writeFloatLE(1, 28);
const shape = { kind: "stl", path: "triangle.stl", scale: 2, tx: 3 };
preview.store({ path: shape.path, triangleCount: 1, trianglesF32LE: triangle.toString("base64") });
assert.ok(preview.contains(shape, 3.5, 0.5));
assert.ok(!preview.contains(shape, 4.5, 1.5)); // Inside bounds, outside the facet.
shape.rx = 90;
assert.ok(preview.contains(shape, 3.5, 0.5, 0, 2));
assert.ok(!preview.contains(shape, 3.5, 0.5));
assert.equal(preview.geometry(shape).max[2], 2);
vm.runInNewContext(read("builder_gizmo.js"), context);
vm.runInNewContext(read("builder_parameters.js"), context);
vm.runInNewContext(read("builder.js").replace('document.addEventListener("DOMContentLoaded", initUI);', `
  renderCanvas = refreshAfterGeometryEdit = syncAllUIFromSpec = scheduleDiscretize = () => {};
  state.spec = makeDefaultSpec();
  renderRegionsList = renderProbeList = () => {};
  Object.assign(globalThis, { makeDefaultSpec, showSettingsTab, shapePreviewRings, getShapeHandles,
    resizeRectangle, drawingPoint, finishBox, toggleRegion, combineRegions, deleteSelected, transformByGuide,
    displayPoints, editable, hitTestShape, visibleRegion });
  state.snapEnabled = false;
  state.cam = { cx: 0, cy: 0, scale: 100 };
  viewWidth = 800; viewHeight = 600;
  initGizmo();
  Object.assign(globalThis, { state, gizmo, worldToScreen, performUndo, performRedo, measurePoint, renderToolOptions });
`), context);
const { state, gizmo, worldToScreen } = context;
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`);
{
  const transform = context.transformByGuide;
  const line = { x0: 1, y0: 2, x1: 2, y1: 3 };
  const mesh = { ...shape, ry: 23, rz: -31, tz: 4 };
  const original = preview.geometry(mesh).xyz;
  transform(mesh, line, "axis", 90, 3);
  const result = preview.geometry(mesh).xyz;
  for (let i = 0; i < original.length; i += 3) {
    const x = original[i]-1, y = original[i+1]-2, z = original[i+2]-3;
    close(result[i], 1 + (x+y)/2 + z/Math.SQRT2);
    close(result[i+1], 2 + (x+y)/2 - z/Math.SQRT2);
    close(result[i+2], 3 + (y-x)/Math.SQRT2);
  }
  const probe = {x: 2, y: 3, z: 3};
  transform(probe, line, "axis", 45, 3);
  close(probe.z, 3);
  transform(probe, line, "rotate", 90);
  close(probe.x, 0); close(probe.y, 3);
  transform(probe, line, "along", Math.SQRT2);
  transform(probe, line, "normal", -Math.SQRT2);
  close(probe.x, 2); close(probe.y, 3);
  const wall = {kind:"polyline", points:[[2,2],[4,2]], side:"left"};
  transform(wall, line, "mirror", 0);
  assert.equal(wall.side, "right");
  close(wall.points[1][1], 5);
  const polygon = {kind:"polygon", vertices:[[0,0],[6,0],[6,6]], holes:[[[2,1],[3,2],[3,1]]]};
  transform(polygon, line, "mirror", 0);
  close(polygon.holes[0][0][0], 0);
  close(polygon.holes[0][0][1], 4);
  const rect = {kind:"rectangle", x:2, y:3, angle:0.43, width:3, height:2};
  const before = context.shapePreviewRings(rect)[0];
  transform(rect, line, "mirror", 0);
  context.shapePreviewRings(rect)[0].forEach(([x,y], i) => {
    close(x, before[3-i][1]-1); close(y, before[3-i][0]+1);
  });
}
const event = (x, y) => ({ clientX: x, clientY: y, button: 0, preventDefault() {} });
const water = state.spec.shapes[1];
{
  const layer = {id:"water", locked:true};
  state.spec.layers = [layer];
  water.layer = layer.id;
  assert.equal(context.editable(water), false);
  assert.equal(context.visibleRegion(water), true);
  assert.notEqual(context.hitTestShape(0.25, 0.1), water);
  state.selection = {kind:"shape", id:water.id};
  context.deleteSelected();
  assert.ok(state.spec.shapes.includes(water));
  layer.hidden = true;
  assert.equal(context.visibleRegion(water), false);
  delete water.layer;
  delete state.spec.layers;
  const data = {x:[1,2], y:[3,4], z:[0,0], owner:[1,2], group:[1,1]};
  const regions = [{id:"a"},{id:"b"}];
  const tracks = {b:[[1,2,0,1,-1,0]]};
  const shown = context.displayPoints(data,regions,new Set(["b"]),tracks,0);
  assert.deepEqual(Array.from(shown.x),[-3]);
  assert.deepEqual(Array.from(shown.y),[4]);
  assert.deepEqual(Array.from(shown.owner),[2]);
  const all = context.displayPoints(data,regions,new Set(["a","b"]),tracks,0);
  assert.deepEqual(Array.from(all.x),[1,-3]);
  assert.deepEqual(data.x,[1,2]);
  const ghost = {owner:[1], px:[1], py:[2], pz:[3], gx:[4], gy:[5], gz:[6]};
  const moved = context.displayPoints(ghost,[regions[0]],new Set(["a"]),
    {a:[[1,2,3,1,0,0,0,0,1,0,-1,0]]},0,true);
  assert.deepEqual([moved.px[0],moved.py[0],moved.pz[0]],[2,-1,5]);
  assert.deepEqual([moved.gx[0],moved.gy[0],moved.gz[0]],[5,-4,8]);
}
assert.equal(water.waterLevel, null);
water.waterLevel = 0.3; // Explicit overrides still transform with the region.
state.selection = { kind: "shape", id: water.id };
const p = worldToScreen(0.3, 0.15);
for (const [dx, dy] of [[100, 0], [0, -100]]) {
  events.mousedown(event(p.x + dx, p.y + dy));
  events.mousemove(event(p.x + 200, p.y - 200));
  close(water.width, dx ? 1.2 : 0.6);
  close(water.height, dy ? 0.6 : 0.3);
  close(water.waterLevel, dy ? 0.45 : 0.3);
  events.keydown({ key: "Escape", preventDefault() {} });
}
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
state.camXZ = { cx: 0.3, cy: 0.2, scale: 100 };
const extrusion = state.spec.shapes[1];
state.selection = { kind: "shape", id: extrusion.id };
state.camXZ.cy = (extrusion.zMin + extrusion.zMax) / 2;
const depth = extrusion.zMax - extrusion.zMin;
const mid = worldToScreen(0, 0);
assert.ok(gizmo.start({ kind: "xz", x: 0, y: 0, w: 800, h: 600 }, { x: mid.x, y: mid.y - 100 }));
gizmo.move({ x: mid.x + 50, y: mid.y - 200 }, false);
close(extrusion.zMax - extrusion.zMin, 2 * depth);
close(extrusion.width, 1.2);
close(extrusion.height, 0.6);
gizmo.finish(false);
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

// Measure uses the same snap target on hover, press, drag and release.
state.tool = "measure";
state.snapEnabled = true;
state.snapMode = "0.1";
state.spec = { dimensions: 2, shapes: [
  { kind: "rectangle", x: 0.03, y: 0.04, width: 1, height: 0.5, angle: Math.PI / 2 },
  { kind: "circle", cx: 1, cy: 1, radius: 0.5, segments: 12 },
  { kind: "polygon", vertices: [[-2,-2],[-1,-2],[-1,-1],[-2,-1]],
    holes: [[[-1.8,-1.8],[-1.2,-1.8],[-1.5,-1.2]]] },
], probes: [{ x: 1.15, y: -1.02 }] };
context.renderToolOptions();
assert.equal(control("measureSnap").value, "grid");
events.change({ target: { value: "both" } });
const snap = context.measurePoint;
state.spec.constructionLines = [
  { x0: 3, y0: 2, x1: 4, y1: 2 },
  { x0: 5, y0: 4, x1: 5, y1: 5 },
  { x0: 0, y0: 0, x1: 0, y1: 0 },
];
control("showGuides").checked = true;
assert.equal(snap(5.01, 2.01).target, "Intersection");
close(snap(5.01, 2.01).x, 5);
close(snap(5.01, 2.01).y, 2);
assert.equal(snap(3.01, 2.01).target, "Anchor");
assert.equal(snap(6, 2.01).target, "Guide");
assert.equal(snap(6, 2.01, true).target, undefined);
assert.equal(snap(6, 2.01, false, "grid").target, "Grid");
control("showGuides").checked = false;
assert.equal(snap(6, 2.01).target, "Grid");
delete state.spec.constructionLines;
assert.equal(snap(0.04, 0.05).target, "Vertex");
assert.equal(snap(0.04, 0.55).target, "Midpoint");
close(snap(0.04, 0.3).x, 0.03);
assert.equal(snap(-1.5, -1.82).target, "Midpoint");
assert.equal(snap(1, 1).target, "Center");
const onCircle = snap(1.48, 1.12);
close(Math.hypot(onCircle.x - 1, onCircle.y - 1), 0.5);
assert.equal(snap(1.16, -1).target, "Probe");
state.showProbes = false;
assert.equal(snap(1.16, -1).target, "Grid");
const mouse = (x, y) => {
  const pos = worldToScreen(x, y);
  return event(pos.x, pos.y);
};
events.mousedown(mouse(0.04, 0.05));
events.mousemove(mouse(0.05, 0.3));
close(state.draft.x1, 0.03);
events.mouseup(mouse(1.22, -0.26));
close(state.measureLine.x0, 0.03);
close(state.measureLine.y0, 0.04);
close(state.measureLine.x1, 1.2);
close(state.measureLine.y1, -0.3);
close(snap(0.04, 0.05, true).x, 0.04);
state.cam.scale = 1000;
assert.equal(snap(0.04, 0.05).target, "Grid");
state.measureSnap = "geometry";
close(snap(1.22, -0.26).x, 1.22);
state.measureSnap = "free";
close(snap(0.031, 0.041).x, 0.031);

// Inspect the nearest object, edit its type, and keep camera drags separate.
state.spec = context.makeDefaultSpec();
state.spec.dimensions = 3;
state.spec.probes = [];
state.tool = "select";
state.selection = null;
state.viewMode = "3d";
state.showOutlines = true;
state.orbit.target = [0, 0, 0];
state.orbit.pitch = 1.48;
state.orbit.dist = 4;
const block = { kind: "rectangle", name: "Block", id: "top", type: "Fixed", groupMarker: 2,
  x: -1, y: -1, width: 2, height: 2, zMin: 0.3, zMax: 0.5 };
state.spec.shapes = [block, { ...block, id: "bottom", zMin: 0, zMax: 0.1 }];
const tabs = ["general", "physics", "properties"].map(name => ({
  id: "tab-" + name, classList: { toggle(_, active) { this.active = active; } },
}));
context.document.querySelectorAll = selector => selector === ".tab-pane" ? tabs : [];
context.showSettingsTab("physics");
const click = e => { events.mousedown(e); events.mouseup(e); };
click(event(400, 300));
assert.equal(state.selection.id, "top");
assert.ok(tabs[2].classList.active);
const edit = (id, value) => {
  assert.ok(control("inspectorBody").innerHTML.includes('id="' + id + '"'), id);
  control(id).value = value;
  control(id).change();
};
edit("shType", "Moving");
edit("shMVel", "2.5");
assert.equal(block.motion.velocity, 2.5);
edit("shType", "Floating");
assert.equal(block.floating.relativeWeight, 0.7);
edit("shAng", "30");
const corner = context.shapePreviewRings(block)[0][0];
control("shCentered").checked = true;
control("shCentered").change();
context.shapePreviewRings(block)[0][0].forEach((v, i) => close(v, corner[i]));
events.mousedown(event(10, 10));
events.mousemove(event(60, 10));
events.mouseup(event(60, 10));
assert.equal(state.selection.id, "top");
click(event(10, 10));
assert.equal(state.selection, null);
assert.ok(tabs[1].classList.active);
state.showProbes = true;
state.spec.probes = [{ id: "sensor", name: "P", x: 0, y: 0, z: 0, probeType: "pressure" }];
click(event(400, 300));
edit("prZ", "0.25");
assert.equal(state.spec.probes[0].z, 0.25);

// All four grips follow the drawn corners and preserve the opposite corner.
for (const centered of [false, true]) {
  const original = { ...block, centered, angle: Math.PI / 6 };
  const corners = context.shapePreviewRings(original)[0];
  context.getShapeHandles(original).forEach(({ wx, wy }, i) => {
    close(wx, corners[i][0]);
    close(wy, corners[i][1]);
    const j = (i + 2) % 4;
    const updated = { ...original };
    const x = 1.5 * wx - 0.5 * corners[j][0], y = 1.5 * wy - 0.5 * corners[j][1];
    context.resizeRectangle(updated, original, i, { x, y }, 0.01);
    const resized = context.shapePreviewRings(updated)[0];
    close(resized[j][0], corners[j][0]);
    close(resized[j][1], corners[j][1]);
    close(resized[i][0], x);
    close(resized[i][1], y);
  });
}

state.spec = context.makeDefaultSpec();
state.spec.probes = [];
state.cam = { cx: 0, cy: 0, scale: 100 };
state.viewMode = "xy";
state.gizmoScope = "selected";
const makeRect = (id, x, y, width, height) => ({ id, name: id, type: "Fixed", kind: "rectangle", x, y, width, height });
state.spec.shapes = [makeRect("A", -1, -1, 2, 2), makeRect("B", 0.5, 0.4, 1, 1)];
state.selection = { kind: "shape", id: "A" };
const origin = worldToScreen(0, 0);
assert.equal(gizmo.start(pane, { x: origin.x - 39, y: origin.y - 26 }), false);
state.tool = "polygon";
state.draft = { kind: "polygon", points: [[0.35, 0]] };
control("geometrySnap").checked = true;
assert.equal(context.drawingPoint({ x: 0.51, y: 1.01 }, false).target, "Intersection");
assert.equal(context.drawingPoint({ x: 0.36, y: 1.01 }, false).target, "Perpendicular");
close(context.drawingPoint({ x: 0.36, y: 1.01 }, true).x, 0.36);
control("drawLength").valueAsNumber = 0.5;
control("drawAngle").valueAsNumber = 90;
const end = context.drawingPoint({ x: 0, y: 0 }, false);
close(end.x, 0.35);
close(end.y, 0.5);
state.tool = "select";
state.draft = null;
context.polygonClipping = require("../web/vendor/polygon-clipping-0.15.7.min.js");
const boxSelect = () => context.finishBox({ start: worldToScreen(-2, -2) }, worldToScreen(2, 2));
boxSelect();
assert.deepEqual([...state.selection.ids], ["A", "B"]);
context.toggleRegion("A");
assert.equal(state.selection.id, "B");
context.toggleRegion("A");
assert.deepEqual([...state.selection.ids], ["B", "A"]);
for (const [operation, area] of [["union", 4.7], ["intersection", 0.3], ["difference", 3.7]]) {
  boxSelect();
  context.combineRegions(operation);
  assert.equal(state.spec.shapes.length, 1);
  const pts = state.spec.shapes[0].vertices;
  const signed = pts.reduce((sum, [x, y], i) => {
    const [u, v] = pts[(i + 1) % pts.length];
    return sum + x*v - y*u;
  }, 0);
  close(Math.abs(signed) / 2, area);
  context.performUndo();
  assert.equal(state.spec.shapes.length, 2);
}
state.spec.shapes[1] = makeRect("B", 0, 0, 0.25, 0.25);
boxSelect();
context.combineRegions("difference");
assert.equal(state.spec.shapes[0].holes[0].length, 4);
context.performUndo();
state.spec.shapes[1].x = 1.5;
boxSelect();
context.combineRegions("union");
assert.equal(state.spec.shapes.length, 2);
assert.notEqual(state.spec.shapes[0].id, state.spec.shapes[1].id);
context.deleteSelected();
assert.equal(state.spec.shapes.length, 0);
context.performUndo();
assert.equal(state.spec.shapes.length, 2);

{
  const rect = { ...makeRect("local-rectangle", 0, 0, 1, 1), angle: Math.PI / 4 };
  state.spec.shapes = [rect];
  state.spec.probes = [];
  state.selection = { kind:"shape", id:rect.id };
  state.transformPivot = { x:0, y:0 };
  state.gizmoCoordinates = "local";
  const origin = worldToScreen(0,0);
  const component = 50 / Math.SQRT2;
  const start = { x:origin.x+component, y:origin.y-component };
  assert.ok(gizmo.start({kind:"xy"},start));
  gizmo.move({x:start.x+component,y:start.y-component},true);
  gizmo.finish(true);
  close(rect.x, 0.5 / Math.SQRT2);
  close(rect.y, 0.5 / Math.SQRT2);
  context.performUndo();
  close(state.spec.shapes[0].x, 0);
  close(state.spec.shapes[0].y, 0);
}

{
  state.tool = "polyline";
  state.draft = null;
  state.gizmoScope = "off";
  state.spec.shapes = [];
  control("selDrawType").value = "Fixed";
  control("selDrawWallSide").value = "right";
  for (const [x,y] of [[0,0],[1,0],[1,1],[0,0]]) {
    const p = worldToScreen(x,y);
    events.mousedown(event(p.x,p.y));
  }
  const [loop] = state.spec.shapes;
  assert.equal(loop.closed,true);
  assert.equal(loop.points.length,3);
  assert.equal(context.shapePreviewRings(loop).length,2);
}
