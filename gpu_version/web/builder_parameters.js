"use strict";

// Geometry expressions are arithmetic, never executable JavaScript or Julia.
const GeometryParameters = (() => {
  const numeric = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/;
  const identifier = /^[\p{L}_][\p{L}\p{N}_]*/u;
  const constants = new Map([["π", Math.PI], ["pi", Math.PI]]);
  const functions = new Map(["sqrt", "sin", "cos", "tan", "abs", "min", "max", "floor", "ceil", "round"]
    .map(name => [name, Math[name]]));
  const checked = n => {
    if (!Number.isFinite(n)) throw Error("The result must be finite.");
    return n;
  };

  function evaluate(source, lookup) {
    if (typeof source !== "string" || source.length > 256) throw Error("Use up to 256 characters per expression.");
    let rest = source.trim();
    const take = symbol => {
      if (!rest.startsWith(symbol)) return false;
      rest = rest.slice(symbol.length).trimStart();
      return true;
    };
    function primary() {
      if (take("(")) {
        const value = sum();
        if (!take(")")) throw Error("Expected a closing parenthesis.");
        return value;
      }
      const number = rest.match(numeric)?.[0];
      if (number) {
        take(number);
        return checked(Number(number));
      }
      const name = rest.match(identifier)?.[0];
      if (!name) throw Error("Expected a number or parameter.");
      take(name);
      if (functions.has(name)) {
        if (!take("(")) throw Error("Expected ( after " + name);
        const args = [sum()];
        while (take(",")) args.push(sum());
        if (!take(")")) throw Error("Missing ) after " + name);
        if (args.length !== 1 && !["min", "max"].includes(name)) throw Error(name + " takes one argument.");
        return checked(functions.get(name)(...args));
      }
      return constants.get(name) ?? lookup(name);
    }
    function power() {
      if (take("-")) return -power();
      if (take("+")) return power();
      const base = primary();
      return take("^") ? checked(base ** power()) : base;
    }
    function product() {
      let value = power();
      while (rest) {
        if (take("/")) value = checked(value / power());
        else if (take("*") || rest.startsWith("(") || identifier.test(rest)) value = checked(value * power());
        else break;
      }
      return value;
    }
    function sum() {
      let value = product();
      while (rest) {
        if (take("+")) value = checked(value + product());
        else if (take("-")) value = checked(value - product());
        else break;
      }
      return value;
    }
    const value = sum();
    if (rest) throw Error("Unexpected input “" + rest + "”.");
    return value;
  }

  function parameters(source, dx) {
    if (typeof source !== "string" || source.length > 8192) throw Error("Parameter list is too long.");
    if (!(Number.isFinite(dx) && dx > 0)) throw Error("Particle spacing must be positive.");
    const definitions = new Map(), values = new Map([["Δx", dx], ["dx", dx]]);
    for (const raw of source.split("\n")) {
      const line = raw.split("#")[0].trim();
      if (!line) continue;
      const name = line.match(identifier)?.[0];
      const tail = name && line.slice(name.length).trim();
      if (!tail || !tail.startsWith("=")) throw Error("Use one Name = expression per line.");
      if (functions.has(name) || constants.has(name) || values.has(name)) throw Error(name + " is reserved.");
      if (definitions.has(name)) throw Error("Duplicate parameter “" + name + "”.");
      definitions.set(name, tail.slice(1));
      if (definitions.size > 100) throw Error("Use at most 100 parameters.");
    }
    const visiting = new Set();
    function lookup(name) {
      if (values.has(name)) return values.get(name);
      if (!definitions.has(name)) throw Error("Unknown parameter “" + name + "”.");
      if (visiting.has(name)) throw Error("Circular reference to “" + name + "”.");
      visiting.add(name);
      const value = evaluate(definitions.get(name), lookup);
      visiting.delete(name);
      values.set(name, value);
      return value;
    }
    for (const name of definitions.keys()) lookup(name);
    return { values, calculate: text => evaluate(text, lookup) };
  }

  const fields = {
    rectangle: ["x", "y", "width", "height", "angle"],
    circle: ["cx", "cy", "radius"],
    regular_polygon: ["cx", "cy", "radius", "angle"],
    polyline: ["thickness"], polygon: [],
    stl: ["tx", "ty", "tz", "scale"],
  };
  function slot(item, key) {
    const match = /^(vertices|points)\.(\d+)\.([01])$/.exec(key);
    if (match) {
      const [_, list, index, axis] = match;
      if (item.kind !== (list === "vertices" ? "polygon" : "polyline")) return null;
      const pair = item[list]?.[index];
      return Array.isArray(pair) ? [pair, axis] : null;
    }
    const allowed = item.kind
      ? Object.hasOwn(fields, item.kind) && (fields[item.kind].includes(key) || ["zMin", "zMax", "waterLevel", "offset"].includes(key))
      : ["x", "y", "z", "radius"].includes(key);
    return allowed ? [item, key] : null;
  }

  function result(key, expression, env) {
    const n = env.calculate(expression);
    if (["width", "height", "thickness", "radius", "scale"].includes(key) && n <= 0) {
      throw Error(key + " must be positive.");
    }
    return key === "angle" ? checked(n * Math.PI / 180) : n;
  }

  // Stage all changes before writing any numeric fields. A bad dependent
  // expression must leave both the old dimensions and the old spacing intact.
  function resolve(spec, source = spec.geometryParameters ?? "", dx = spec.dx) {
    const env = parameters(source, dx);
    const updates = [];
    for (const item of [...spec.shapes, ...(spec.probes || [])]) {
      if (!item.formulas) continue;
      let lo = item.zMin, hi = item.zMax;
      for (const [key, expression] of Object.entries(item.formulas)) {
        const target = slot(item, key);
        if (!target) throw Error("Unsupported geometry field “" + key + "”.");
        let value;
        try { value = result(key, expression, env); }
        catch (error) { throw Error(item.name + " · " + key + " — " + error.message); }
        if (key === "zMin") lo = value;
        if (key === "zMax") hi = value;
        updates.push([...target, value]);
      }
      if ((item.formulas.zMin || item.formulas.zMax) && !(hi > lo)) throw Error(item.name + " needs zMax > zMin.");
    }
    for (const [target, key, value] of updates) target[key] = value;
    if (source) spec.geometryParameters = source;
    else delete spec.geometryParameters;
    spec.dx = dx;
    return env;
  }

  // Canvas edits override only fields actually changed by the operation.
  function detachChanged(spec) {
    let env, count = 0;
    for (const item of [...spec.shapes, ...(spec.probes || [])]) {
      if (!item.formulas) continue;
      env ??= parameters(spec.geometryParameters ?? "", spec.dx);
      for (const [key, expr] of Object.entries(item.formulas)) {
        const target = slot(item, key);
        if (target && target[0][target[1]] === result(key, expr, env)) continue;
        delete item.formulas[key];
        count++;
      }
      if (!Object.keys(item.formulas).length) delete item.formulas;
    }
    return count;
  }

  function shiftVertices(item, index, delta) {
    if (!item.formulas) return;
    const updated = {};
    for (const [key, expr] of Object.entries(item.formulas)) {
      const [list, i, axis] = key.split(".");
      if (axis === undefined || +i < index) updated[key] = expr;
      else if (delta > 0 || +i !== index) updated[[list, +i + delta, axis].join(".")] = expr;
    }
    item.formulas = updated;
  }

  function literal(text) {
    const unsigned = text.replace(/^[+-]/, "");
    return unsigned.match(numeric)?.[0] === unsigned;
  }

  return { parameters, resolve, detachChanged, shiftVertices, literal };
})();
