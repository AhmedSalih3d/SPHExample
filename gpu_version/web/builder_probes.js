"use strict";

// Expand lines once so the canvas, case JSON, Julia export and solver all use
// exactly the same ordered set of point probes.
function buildProbePoints(spec, { type, prefix, start, end, samples }) {
  const dims = Number(spec.dimensions);
  function coordinates(text) {
    const parts = text.trim().split(/\s*,\s*|\s+/);
    if (parts.length !== dims || parts.some(s => !s || !Number.isFinite(Number(s)))) {
      throw new Error("Enter " + dims + " finite coordinates in metres, separated by commas or spaces.");
    }
    return parts.map(Number);
  }

  const a = coordinates(start);
  const b = end === undefined ? null : coordinates(end);
  const count = b ? Number(samples) : 1;
  if (b && (!Number.isInteger(count) || count < 2 || count > 512)) {
    throw new Error("Choose an integer from 2 to 512 samples.");
  }
  if (b && a.every((v, i) => v === b[i])) throw new Error("Line endpoints must differ.");

  const taken = new Set(spec.probes.map(p => p.name));
  const tag = type === "pressure" ? "P" : type === "velocity" ? "V" : "H";
  const suffix = i => b ? "_" + String(i + 1).padStart(String(count).length, "0") : "";
  let name = prefix.trim();
  if (!name) {
    let n = spec.probes.length + 1;
    const base = tag + (b ? "Line" : "");
    while (taken.has(base + n) || taken.has(base + n + suffix(0))) n++;
    name = base + n;
  }
  return Array.from({ length: count }, (_, i) => {
    const label = name + suffix(i);
    if (taken.has(label)) throw new Error("Probe name already in use. Choose a different name or prefix.");
    const t = b ? i / (count - 1) : 0;
    const [x, y, z = 0] = b ? a.map((v, j) => (1 - t) * v + t * b[j]) : a;
    return { name: label, probeType: type, x, y, z, radius: null };
  });
}
