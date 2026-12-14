// node --experimental-default-type=module test/simulation_export.mjs
import { createCapture, saveSnap, exportReplay } from "../web/simulation_export.js";

function check(ok, message) {
    if (!ok) throw Error(message);
}

const draws = [], labels = [], downloads = [], timestamps = [];
const ctx = {
    fillRect() {},
    fillText(label) { labels.push(label); },
    drawImage(image) { draws.push(image.name); },
};
globalThis.document = {
    createElement(tag) {
        return tag === "canvas" ? {
            getContext: () => ctx,
            toBlob: fn => fn(new Blob(["png"])),
        } : { click() { downloads.push(this.download); } };
    },
};
globalThis.URL = { createObjectURL: () => "blob:test", revokeObjectURL() {} };
globalThis.setTimeout = fn => fn();
globalThis.VideoFrame = class {
    constructor(canvas, opts) { this.timestamp = opts.timestamp; }
    close() {}
};
globalThis.VideoEncoder = class {
    static async isConfigSupported() { return { supported: true }; }
    constructor({ output }) { this.output = output; }
    configure() {}
    encode(frame, options) {
        timestamps.push(frame.timestamp);
        this.output({ timestamp: frame.timestamp, type: options.keyFrame ? "key" : "delta",
            byteLength: 1, copyTo(bytes) { bytes[0] = 1; } });
    }
    async flush() {}
    close() {}
};

const capture = createCapture(["A", "B", "C"].map(name => ({
    canvas: { name, width: 640, height: 360 }, overlay: { name: name + " probe" },
    renderNow() {}, label: () => name,
})), 2);
await saveSnap(capture, "grid");
check(downloads[0] === "grid.png", "snapshot missing");
check(draws.join() === "A,A probe,B,B probe,C,C probe" && labels.join() === "A,B,C", "tile or overlay missing");
let locked = false, position = 8;
const button = {
    dataset: {}, textContent: "Save Animation",
    addEventListener(type, fn) { this.cancel = fn; },
    removeEventListener() { this.cancel = null; },
};
const options = {
    capture, name: "grid", count: 3, button, snap: {},
    lock(value) { locked = value; }, seek(i) { position = i; }, restore() { position = 8; },
};
await exportReplay(options);
check(downloads[1] === "grid.webm" && timestamps.join() === "0,33333,66667", "incorrect timing");
await exportReplay({ ...options, seek(i) { position = i; button.cancel(); } });
check(downloads.length === 2 && !locked && position === 8 && !options.snap.disabled, "cancel did not restore");
let failed = false;
try {
    await exportReplay({ ...options, seek() { throw Error("missing frame"); } });
} catch (err) {
    failed = err.message === "missing frame";
}
check(failed && !locked && position === 8 && !button.dataset.exporting, "error did not restore");
