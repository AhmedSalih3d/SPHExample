// node --experimental-default-type=module test/sweep_probes.mjs
import { KernelProbeController, SPHV_HEADER_BYTES } from "../web/kernel_probe.js";
import { LineProbeController } from "../web/line_probe.js";
import { connectSweepProbes } from "../web/sweep_probes.js";

function check(ok, message) {
    if (!ok) throw Error(message);
}

function tile(speed) {
    const buffer = new ArrayBuffer(SPHV_HEADER_BYTES + 32);
    new Float32Array(buffer, SPHV_HEADER_BYTES).set([1, 2, 0, 1000, speed, 0, 0]);
    new Uint32Array(buffer, SPHV_HEADER_BYTES)[7] = 1;
    const frame = { buffer, dimensions: 2, particleCount: 1 };
    const pins = new KernelProbeController({ onChange() {} });
    pins.renderReadoutUI = () => {};
    const lines = new LineProbeController({ onChange() {} });
    lines.setDimensions(2);
    return { pins, lines, frame: () => frame, init: () => ({ constants: { dx: 0.1 } }) };
}

const tiles = [tile(1), tile(2), tile(3)];
const [a, b, c] = tiles;
let share = false;
connectSweepProbes(tiles, () => share);
const local = b.pins.pinAt([1, 2, 0], b.frame(), b.init());
check(!a.pins.pinnedProbes.length, "local pin leaked");
share = true;
a.pins.pinAt([1, 2, 0], a.frame(), a.init());
for (const [i, t] of tiles.entries()) {
    const pin = t.pins.pinnedProbes.at(-1);
    check(pin.pos.join() === "1,2,0", "world location changed");
    check(Math.abs(pin.result.speed - (i + 1)) < 1e-6, "sample copied across runs");
}
c.pins.removePin(c.pins.pinnedProbes[0].id);
check(!a.pins.pinnedProbes.length && b.pins.pinnedProbes.length === 1 &&
    b.pins.pinnedProbes[0] === local, "delete removed an unrelated local pin");
const line = a.lines.startDrag([1, 2, 0], a.frame(), a.init());
a.lines.updateDrag([1.05, 2, 0], a.frame(), a.init());
a.lines.endDrag(a.frame(), a.init());
check(tiles.every(t => t.lines.lines.length === 1 && t.lines.lines[0].profile), "missing profile");
check(b.lines.lines[0].points[0] !== line.points[0], "shared mutable points");
b.lines.setProperties(["pressure", "density"]);
c.lines.insertPoint(c.lines.lines[0].id, 1, [1.01, 2, 0], c.frame(), c.init());
check(line.points.length === 3 && line.properties.join() === "pressure,density", "line edits lost");
b.lines.clear();
check(tiles.every(t => !t.lines.hasLine()), "shared line survived clear");
