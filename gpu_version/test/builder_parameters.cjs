"use strict";

// Run with node test/builder_parameters.cjs. No GPU or browser required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const code = fs.readFileSync(path.join(__dirname, "../web/builder_parameters.js"), "utf8");
const { parameters, resolve, detachChanged, shiftVertices, literal } =
    vm.runInNewContext(code + "\nGeometryParameters");
const source = "Depth = 0.4H # forward reference\nH = 1\nL = 2\nWall = 4Δx\nθ = 30";
const env = parameters(source, 0.02);
assert.equal(env.calculate("0.3L"), 0.6);
assert.equal(env.calculate("4dx"), 0.08);
assert.equal(env.calculate("2(L + H)"), 6);
assert.equal(env.calculate("sin(π/2)"), 1);
assert.equal(env.calculate("-2^2 + 2^3^2"), 508);
assert.equal(env.calculate("sqrt(9) + max(2, 1) - min(-3,4)"), 8);
assert.equal(env.calculate("1e-2 + .5"), 0.51);
assert.ok(literal("-1.5e-2"));
assert.ok(!literal("2L"));
for (const bad of ["L = L", "A = B\nB = A", "A = 1\nA = 2", "dx = 0", "Δx = 0", "L =", "1name = 3"]) {
    assert.throws(() => parameters(bad, 0.02));
}
for (const bad of ["", "unknown", "1/0", "sqrt(-1)", "2^99999", "2.3.4", "Math.PI", "L[0]", "1; 2", "constructor()", "L = 1"]) {
    assert.throws(() => env.calculate(bad));
}

const spec = {
    dx: 0.02,
    shapes: [
        { kind: "rectangle", name: "Water", formulas: { width: "0.3L", height: "Depth", angle: "θ" } },
        { kind: "polyline", name: "Tank", points: [[0, 0], [1, 0]], formulas: { thickness: "Wall", "points.1.0": "L" } },
        { kind: "circle", name: "Post", formulas: { radius: "Wall/2", zMin: "0", zMax: "H" } },
    ],
    probes: [{ name: "P", formulas: { x: "0.75L", y: "Depth/2" } }],
};
resolve(spec, source);
const [water, wall, post] = spec.shapes;
assert.equal(water.width, 0.6);
assert.equal(water.angle, Math.PI / 6);
assert.equal(wall.thickness, 0.08);
assert.equal(wall.points[1][0], 2);
assert.equal(post.radius, 0.04);
assert.equal(spec.probes[0].x, 1.5);
assert.equal(spec.probes[0].y, 0.2);
resolve(spec, source.replace("L = 2", "L = 3"), 0.025);
assert.equal(wall.thickness, 0.1);
assert.equal(wall.points[1][0], 3);
assert.equal(spec.probes[0].x, 2.25);
const before = JSON.stringify(spec);
for (const invalid of ["L = 4", source.replace("4Δx", "-4Δx"), source.replace("L = 2", "L = 0")]) {
    assert.throws(() => resolve(spec, invalid, 0.2));
    assert.equal(JSON.stringify(spec), before);
}
const restored = JSON.parse(before);
restored.shapes[0].width = 999;
resolve(restored);
assert.equal(JSON.stringify(restored), before);
assert.throws(() => resolve({ dx: 1, shapes: [{ kind: "rectangle", formulas: { name: "3" } }] }));
assert.throws(() => resolve({ dx: 1, shapes: [{ kind: "circle", zMin: 1, formulas: { zMax: "0" } }] }));
shiftVertices(wall, 1, 1);
wall.points.splice(1, 0, [0.5, 0.5]);
assert.equal(wall.formulas["points.2.0"], "L");
shiftVertices(wall, 1, -1);
wall.points.splice(1, 1);
assert.equal(wall.formulas["points.1.0"], "L");
water.width = 3;
assert.equal(detachChanged(spec), 1);
assert.equal(water.formulas.width, undefined);
assert.equal(water.formulas.height, "Depth");
resolve(spec, source);
assert.equal(water.width, 3);
assert.equal(detachChanged(spec), 0);
