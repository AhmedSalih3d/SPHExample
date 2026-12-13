"use strict";

// Run with node test/builder_probes.js from gpu_version.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../web/builder_probes.js"), "utf8");
const build = vm.runInNewContext(source + "\nbuildProbePoints");
const spec = { dimensions: 2, probes: [] };
const point = { type: "pressure", prefix: "wall", start: "-1.23456789, 2e-2" };
const line = { type: "velocity", prefix: "profile", start: "-2 0", end: "2, 1", samples: "3" };

// Exercise the same JSON boundary as the Julia case builder.
const probes = (input) => JSON.parse(JSON.stringify(build(spec, input)));
assert.deepEqual(probes(point), [
  { name: "wall", probeType: "pressure", x: -1.23456789, y: 0.02, z: 0, radius: null },
]);
assert.deepEqual(probes(line).map(p => [p.name, p.probeType, p.x, p.y]), [
  ["profile_1", "velocity", -2, 0],
  ["profile_2", "velocity", 0, 0.5],
  ["profile_3", "velocity", 2, 1],
]);
for (const start of ["", "2,", "2,,3", "1 2 3", "0 Infinity", "1e999 0"]) {
  assert.throws(() => probes({ ...point, start }), /coordinates/);
}
for (const samples of ["", "1", "2.5", "513"]) {
  assert.throws(() => probes({ ...line, samples }), /samples/);
}
assert.throws(() => probes({ ...line, end: line.start }), /endpoints/);
spec.probes.push({ name: "profile_2" });
assert.throws(() => probes(line), /already in use/);
assert.equal(spec.probes.length, 1);

spec.dimensions = 3;
assert.throws(() => probes(point), /coordinates/);
const vertical = { ...line, type: "water_column", prefix: "", start: "1 2 3", end: "1, 2, -3" };
assert.deepEqual(probes(vertical).map(p => p.z), [3, 0, -3]);
assert.equal(probes(vertical)[0].name, "HLine2_1");
