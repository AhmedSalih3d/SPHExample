// node --experimental-default-type=module test/sweep_views.mjs
import { connectSweepViews } from "../web/sweep_views.js";

function check(ok, message) {
    if (!ok) throw Error(message);
}

function tile(is3D, size) {
    function fittedView(min, max, aspect, dx) {
        return {
            is3D, domainMin: min, domainMax: max, dx,
            target: min.map((v, i) => (v + max[i]) / 2),
            orthoHalfHeight: max[0] / aspect, fov: Math.PI / 2,
            yaw: 0, pitch: 0, distance: max[0],
        };
    }
    return {
        camera: fittedView([0, 0, 0], [size, size, is3D ? size : 0], 1, size / 100),
        fittedView, aspect: () => 1, renders: 0, render() { this.renders++; },
    };
}

const a = tile(false, 2), b = tile(false, 4), c = tile(true, 3), d = tile(true, 5);
const link = { checked: false }, fit = {};
connectSweepViews([a, b, c, d], link, fit);
b.camera.target[0] = 9;
b.viewChanged();
check(a.camera.target[0] === 1 && !a.renders, "unlinked drag leaked");
link.checked = true;
link.onchange();
check(a.camera.target[0] === 9 && a.camera.orthoHalfHeight === 4, "wrong source when linking");
check(a.camera.target !== b.camera.target && a.camera.dx === 0.02, "shared camera state");
check(c.camera.target[2] === 1.5 && c.camera.is3D, "2D source changed 3D depth");
c.camera.yaw = 1.2;
c.camera.pitch = -0.5;
c.camera.distance = 6;
c.viewChanged();
check(d.camera.yaw === 1.2 && d.camera.pitch === -0.5, "orbit did not propagate");
check(Math.abs(a.camera.orthoHalfHeight - 6) < 1e-8 && !a.camera.is3D, "mixed zoom failed");
fit.onclick();
check(a.camera.target[0] === 2.5 && c.camera.target[2] === 2.5, "combined fit failed");
link.checked = false;
link.onchange();
fit.onclick();
check(a.camera.target[0] === 1 && c.camera.target[2] === 1.5, "local bounds were lost");
