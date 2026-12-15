// Run with node test/builder_solver.cjs. Exercise the sidebar without a GPU or browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = file => fs.readFileSync(path.join(__dirname, "../web", file), "utf8");
const html = read("builder.html");
const controls = new Map();
function control(id) {
    if (!controls.has(id)) {
        controls.set(id, {
            getContext() {}, replaceChildren() {}, append() {},
            closest() { return this; },
            addEventListener(event, callback) { this[event] = callback; },
            querySelectorAll: () => [],
            classList: { toggle(name, active) { this[name] = active; } },
            style: {},
        });
    }
    return controls.get(id);
}
const document = { createElement: () => ({}), getElementById: control, querySelectorAll: () => [], addEventListener() {} };
const context = { document, window: { addEventListener() {} } };
vm.runInNewContext(read("builder_probes.js"), context);
// Replace the page startup with just the real control bindings and UI sync.
vm.runInNewContext(read("builder_parameters.js"), context);
vm.runInNewContext(read("builder.js").replace('document.addEventListener("DOMContentLoaded", initUI);', `
    renderRegionsList = renderProbeList = renderInspector = renderCanvas = scheduleDiscretize = fitToGeometry = () => {};
    state.spec = makeDefaultSpec();
    globalThis.spec = state.spec;
    globalThis.runStatus = updateRunStatusPill;
    globalThis.cancel = cancelSimulation;
    globalThis.builderState = state;
    globalThis.supportColor = supportColor;
    globalThis.updateSupportLegend = updateSupportLegend;
    globalThis.saveViewerDraft = saveViewerDraft;
    globalThis.readViewerSetup = readViewerSetup;
    globalThis.loadTemplates = loadTemplates;
    showToast = () => {};
    globalThis.sweepFields = sweepFields;
    globalThis.sweepLabel = sweepLabel;
    globalThis.sweepValues = sweepValues;
    globalThis.sweepParameters = sweepParameters;
    initPortFields();
    bindRightSidebarEvents();
    syncAllUIFromSpec();
`), context);
assert.equal(context.supportColor(0), context.supportColor(0.4));
assert.equal(context.supportColor(2), context.supportColor(1.2));
assert.notEqual(context.supportColor(1), context.supportColor(1.2));
context.builderState.colorMode = "completeness";
control("supportRamp").style = {};
context.updateSupportLegend({ totalParticles: 3, particles: {
    x: [0, 1, 2], type: [1, 1, 2], completeness: [0.5, 1, 1.4],
} });
assert.equal(control("supportStats").textContent, "Fluid · Min 0.500 · Mean 0.750 · Max 1.000");
assert.equal(control("supportLegend").classList.hidden, false);
context.builderState.colorMode = "type";
context.updateSupportLegend(null);
assert.equal(control("supportLegend").classList.hidden, true);
function change(id, value) {
    assert.ok(html.includes('id="' + id + '"'));
    control(id).value = value;
    control(id).change();
}
const paths = Array.from(context.sweepFields(context.spec).values()).flatMap(g => g.fields.map(f => f.path));
for (const path of ["shapes.0.points.1.0", "shapes.1.width", "probes.0.radius", "gpu.useGraph", "kernel.type"]) {
    assert.ok(paths.includes(path));
}
assert.ok(!paths.includes("saveLocation"));
assert.ok(paths.includes("constants.rho0"));
assert.equal(context.sweepLabel("rho0"), "Density ρ₀");
assert.equal(context.sweepLabel("dx"), "Spacing Δx");
assert.equal(context.sweepLabel("boundaryMode"), "Boundary Mode");
assert.equal(context.sweepLabel("CFL"), "CFL");
assert.deepEqual([...context.sweepValues("-1, 2e-2", 0)], [-1, 0.02]);
assert.deepEqual([...context.sweepValues("true,false", true)], [true, false]);
assert.deepEqual([...context.sweepValues("WendlandC2, CubicSpline", "")], ["WendlandC2", "CubicSpline"]);
assert.throws(() => context.sweepValues("1,2", true));
assert.throws(() => context.sweepValues("1,,2", null));
const sweepRow = (path, value, raw) => ({
    selection: { path, value }, querySelector: () => ({ value: raw }),
});
const alpha = sweepRow("viscosity.alpha", 0.02, "0.01,0.02,0.03");
const graph = sweepRow("gpu.useGraph", true, "true,false");
assert.deepEqual(JSON.parse(JSON.stringify(context.sweepParameters([alpha, graph]))), [
    { parameter: "viscosity.alpha", values: [0.01, 0.02, 0.03] },
    { parameter: "gpu.useGraph", values: [true, false] },
]);
assert.throws(() => context.sweepParameters([alpha, alpha]), /only once/);
assert.equal(control("selSolver").value, "WCSPH");
assert.equal(control("densityReference").value, "highest");
assert.equal(control("maxInitialDensity").value, "");
change("maxInitialDensity", "1001.25");
assert.equal(context.spec.maxInitialDensity, 1001.25);
change("maxInitialDensity", "");
assert.equal(context.spec.maxInitialDensity, null);
change("densityReference", "region");
assert.equal(context.spec.densityReference, "region");
assert.equal(control("selInlet").value, "off");
change("selInlet", "channel");
change("inlet_velocity", "0.75");
change("inlet_firstHeight", "-0.2");
assert.equal(context.spec.inlet.velocity, 0.75);
assert.equal(context.spec.inlet.firstHeight, -0.2);
change("selInlet", "ports");
assert.equal(context.spec.inlet.inY, 0);
assert.equal(context.spec.inlet.outSpeed, 0.75);
change("inlet_inAngle", "-90");
change("inlet_outX", "0.35");
assert.equal(context.spec.inlet.inAngle, -90);
assert.equal(context.spec.inlet.outX, 0.35);
assert.equal(control("portFields").classList.hidden, false);
assert.match(control("portSummary").textContent, /\(0, -0.75\) m\/s/);
change("inlet_outSpeed", "1.25");
assert.match(control("portSummary").textContent, /Unequal nominal flow/);
control("reversePorts").onclick();
assert.equal(context.spec.inlet.inX, 0.35);
assert.equal(context.spec.inlet.inAngle, 180);
assert.equal(context.spec.inlet.outAngle, 90);
assert.equal(context.spec.inlet.velocity, 1.25);
control("reversePorts").onclick();
assert.equal(context.spec.inlet.inAngle, -90);
change("selInlet", "channel");
assert.equal(control("inletPressureRow").classList.hidden, true);
assert.equal(control("inletWidth").classList.hidden, true);
change("selDimensions", "3");
assert.equal(control("inletWidth").classList.hidden, false);
assert.equal(control("inletJetOption").disabled, true);
change("inlet_yMin", "-0.5");
assert.equal(context.spec.inlet.yMin, -0.5);
change("selInlet", "spinning");
change("inlet_rpm", "-45");
change("inlet_nozzles", "3");
assert.equal(context.spec.inlet.rpm, -45);
assert.equal(context.spec.inlet.nozzles, 3);
assert.match(control("inletHelp").textContent, /points per nozzle/);
change("inlet_armRadius", "0");
assert.match(control("inletHelp").textContent, /overlap/);
change("inlet_armRadius", "0.12");
assert.equal(control("inletSpin").classList.hidden, false);
assert.equal(control("inletChannel").classList.hidden, true);
change("selDimensions", "2");
assert.equal(context.spec.inlet.mode, "off");
assert.equal(control("inletSpinOption").disabled, true);
change("selInlet", "jet");
assert.equal(control("inletChannel").classList.hidden, true);
assert.equal(control("inletJet").classList.hidden, false);
change("selSolver", "ISPHTimeStepping");
assert.equal(control("inletPressureRow").classList.hidden, false);
change("inlet_outletPressure", "125");
assert.equal(context.spec.inlet.outletPressure, 125);
change("selSolver", "WCSPH");
change("selDimensions", "3");
assert.equal(context.spec.inlet.mode, "off");
change("selDimensions", "2");
assert.equal(control("selPeriodic").value, "off");
assert.equal(control("periodicZOption").disabled, true);
change("selPeriodic", "x");
change("periodicMinx", "-0.011");
change("periodicMaxx", "0.801");
change("periodicShifty", "0.3");
assert.equal(context.spec.periodicity.x.min, -0.011);
assert.equal(context.spec.periodicity.x.max, 0.801);
assert.equal(context.spec.periodicity.y.shift, 0.3);
assert.equal(control("periodicOffsetx").classList.hidden, true);
assert.equal(control("periodicOffsety").classList.hidden, false);
assert.equal(control("periodicOffsetz").classList.hidden, true);
change("selDimensions", "3");
assert.equal(control("periodicOffsetz").classList.hidden, false);
change("selPeriodic", "box");
assert.equal(control("periodicBoundsz").classList.hidden, false);
assert.equal(control("periodicOffsety").classList.hidden, true);
change("selPeriodic", "z");
change("selDimensions", "2");
assert.equal(context.spec.periodicity.mode, "off");
change("selPeriodic", "x");
assert.equal(control("periodicShifty").value, 0.3);
change("selPeriodic", "off");
change("selTimeStepping", "RK4TimeStepping");
change("selSolver", "ISPHTimeStepping");
assert.equal(context.spec.timeStepping, "ISPHTimeStepping");
assert.equal(control("isphFields").classList.hidden, false);
assert.equal(control("rowTimeStepping").classList.hidden, true);
change("inpIsphMaxiter", "212");
change("selSolver", "WCSPH");
assert.equal(context.spec.timeStepping, "RK4TimeStepping");
assert.equal(control("isphFields").classList.hidden, true);
assert.equal(control("rowTimeStepping").classList.hidden, false);
change("selSolver", "ISPHTimeStepping");
assert.equal(context.spec.isph.maxiter, 212);
assert.equal(control("inpIsphMaxiter").value, 212);

for (const [button, surface, detector, wall, strength] of [
    ["btnIsphFreeSurface", true, "geometric", "adami", 0.2],
    ["btnIsphInternal", false, "kernel_sum", "neumann", 0.5],
]) {
    assert.ok(html.includes('id="' + button + '"'));
    control(button).click();
    const isph = context.spec.isph;
    assert.equal(isph.free_surface, surface);
    assert.equal(isph.free_surface_detection, detector);
    assert.equal(isph.boundary_pressure_bc, wall);
    assert.equal(isph.shifting_strength, strength);
    assert.equal(isph.density_invariant, surface);
    assert.equal(control("chkIsphDensityInvariant").checked, surface);
    assert.equal(isph.maxiter, 212);
    assert.equal(control("chkIsphFreeSurface").checked, surface);
    assert.equal(control("selIsphFsDetection").value, detector);
    assert.equal(control("selIsphBoundaryBC").value, wall);
    assert.equal(control("inpIsphShiftStrength").value, strength);
    change("inpIsphShiftStrength", "0.3");
    assert.equal(isph.shifting_strength, 0.3);
}

control("chkDualGPU").checked = true;
control("chkDualGPU").change();
assert.equal(context.spec.gpu.dualGPU, true);

// Reynolds number viscosity mode controls
change("selViscosity", "Laminar");
assert.equal(control("viscLaminarFields").classList.hidden, false);
assert.equal(control("viscNu0DirectFields").classList.hidden, false);
assert.equal(control("viscReynoldsFields").classList.hidden, true);
change("selViscNu0Mode", "reynolds");
assert.equal(context.spec.viscosity.nu0Mode, "reynolds");
assert.equal(control("viscNu0DirectFields").classList.hidden, true);
assert.equal(control("viscReynoldsFields").classList.hidden, false);
change("inpViscRe", "200");
change("inpViscCharVel", "2");
change("inpViscCharLen", "0.5");
assert.equal(context.spec.viscosity.reynolds, 200);
assert.equal(context.spec.viscosity.characteristicVelocity, 2);
assert.equal(context.spec.viscosity.characteristicLength, 0.5);
assert.ok(control("viscReNu0Hint").textContent.includes("0.005000"));
change("selViscNu0Mode", "nu0");
assert.equal(control("viscNu0DirectFields").classList.hidden, false);
assert.equal(control("viscReynoldsFields").classList.hidden, true);
control("selProbeDefaultType").value = "velocity";
control("probePrefix").value = "Line";
control("probeStart").value = "0.2 0.1";
control("probeEnd").value = "0.2 0.3";
control("probeCount").value = "3";
control("btnAddProbeLine").click();
assert.equal(context.spec.probes.at(-2).name, "Line_2");
assert.equal(context.spec.probes.at(-2).y, 0.2);

async function checkCancel() {
    context.builderState.liveRunning = true;
    context.runStatus({ running: true, runId: 7 });
    assert.equal(control("btnRunLive").disabled, true);
    assert.equal(control("btnCancelSimulation").style.display, "");
    context.fetch = async (url, opts) => {
        assert.equal(url, "/api/builder/cancel");
        assert.equal(opts.method, "POST");
        assert.deepEqual(JSON.parse(opts.body), { runId: 7 });
        return { ok: true, json: async () => ({ running: true, runId: 7, cancelling: true }) };
    };
    await context.cancel();
    assert.equal(control("btnCancelSimulation").disabled, true);
    assert.match(control("runStatePill").textContent, /Cancelling/);
    context.runStatus({ running: false, runId: 7, cancelled: true });
    assert.equal(control("btnRunLive").disabled, false);
    assert.equal(control("runStatePill").textContent, "Cancelled");
}
async function checkRestore() {
    const state = context.builderState;
    state.spec.simulationName = "Edited case";
    state.spec.dimensions = 3;
    state.viewMode = "xz";
    state.camXZ.scale = 721;
    state.selection = { kind: "shape", id: state.spec.shapes[0].id };
    const expected = JSON.stringify(state.spec);
    const storage = new Map();
    context.sessionStorage = { getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v) };
    context.saveViewerDraft({ target: { closest: () => true } });
    const undoCount = state.undoStack.length;
    state.undoStack = [];
    state.spec.simulationName = "Changed";
    state.camXZ.scale = 42;
    context.URLSearchParams = URLSearchParams;
    context.location = { search: "?restore=draft" };
    document.createElement = () => ({});
    control("selTemplate").appendChild = () => {};
    context.fetch = async (url, opts) => {
        if (url === "/api/builder/templates") {
            return { ok: true, json: async () => ({ templates: [{ id: "dam_break_2d", spec: {} }] }) };
        }
        assert.equal(url, "/api/builder/setup");
        assert.equal(opts.headers["X-Builder-Restore"], "1");
        return { ok: true, json: async () => JSON.parse(expected) };
    };
    await context.loadTemplates();
    assert.equal(JSON.stringify(state.spec), expected);
    assert.equal(state.camXZ.scale, 721);
    assert.ok(undoCount > 0);
    assert.equal(state.undoStack.length, undoCount);
    assert.equal(state.viewMode, "xz");
    assert.equal(control("chkDualGPU").checked, true);
    context.location.search = "?restore=viewer";
    state.spec.probes.length = 0;
    await context.loadTemplates();
    assert.equal(JSON.stringify(state.spec), expected);
    const sweep = { parameters: [{ parameter: "dx", values: [0.01, 0.02] }], allGPUs: true };
    context.fetch = async () => ({ ok: true, json: async () => ({ ...JSON.parse(expected), sweep }) });
    const saved = await context.readViewerSetup("viewer");
    assert.equal(saved.spec.sweep, undefined);
    assert.deepEqual(saved.rows, sweep.parameters);
    assert.equal(saved.allGPUs, true);
    assert.equal(await context.readViewerSetup(null), null);
}
checkCancel().then(checkRestore).catch(error => { console.error(error); process.exitCode = 1; });
