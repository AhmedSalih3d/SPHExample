const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8");
const controls = {};
function $(id) {
    return controls[id] ??= { classList: {
        add(key) { this[key] = true; },
        remove(key) { this[key] = false; },
        toggle(key, value) { this[key] = value; },
    } };
}
const ctx = { $, appState: {}, vtkhdfPlayer: { active: false } };
vm.runInNewContext(source.slice(source.indexOf("async function cancelLiveSimulation"),
    source.indexOf("function sendSimControl")), ctx);

async function checkCancel(status) {
    const calls = [];
    ctx.fetch = async (url, opts) => {
        calls.push([url, opts.method]);
        return { ok: true };
    };
    ctx.appState = { status, liveRunId: "123" };
    ctx.updateSimToggleButton(status);
    const button = $("btnSimCancel");
    assert.equal(button.classList.hidden, false);
    await ctx.cancelLiveSimulation();
    await ctx.cancelLiveSimulation();
    assert.deepEqual(calls, [["/api/sim/cancel?runId=123", "POST"]]);
    assert.equal(button.disabled, true);
    assert.equal($("btnSimToggle").classList.hidden, true);
    ctx.updateSimToggleButton("cancelled");
    assert.equal(button.classList.hidden, true);
    ctx.appState.liveRunId = "456";
    ctx.updateSimToggleButton(status);
    assert.equal(button.disabled, false);
    ctx.vtkhdfPlayer.active = true;
    ctx.updateSimToggleButton(status);
    assert.equal(button.classList.hidden, true);
    await ctx.cancelLiveSimulation();
    assert.equal(calls.length, 1);
    ctx.vtkhdfPlayer.active = false;
}
checkCancel("running").then(() => checkCancel("paused")).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
