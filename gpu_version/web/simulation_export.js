// Render each WebGPU canvas and copy it before the browser presents its texture.
export function createCapture(views, columns) {
  const rows = Math.ceil(views.length / columns);
  const width = Math.max(...views.map(v => v.canvas.width));
  const height = Math.max(...views.map(v => v.canvas.height));
  if (!width || !height) throw Error("No simulation image is available.");
  const header = Math.max(34, Math.round(width / 36));
  const scale = Math.min(1, 4096 / (width * columns), 4096 / ((height + header) * rows));
  const w = Math.floor(width * scale), h = Math.floor((height + header) * scale);
  const canvas = document.createElement("canvas");
  canvas.width = 2 * Math.ceil(w * columns / 2);
  canvas.height = 2 * Math.ceil(h * rows / 2);
  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) throw Error("Cannot create the capture canvas.");
  function draw(render = true) {
    ctx.fillStyle = "#080f1c";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    views.forEach((view, i) => {
      if (render) view.renderNow();
      const x = (i % columns) * w, y = Math.floor(i / columns) * h;
      const bar = Math.round(header * scale);
      const ratio = Math.min(w / view.canvas.width, (h - bar) / view.canvas.height);
      const cw = Math.round(view.canvas.width * ratio), ch = Math.round(view.canvas.height * ratio);
      const left = x + (w - cw) / 2, top = y + bar + (h - bar - ch) / 2;
      ctx.drawImage(view.canvas, left, top, cw, ch);
      ctx.drawImage(view.overlay, left, top, cw, ch);
      ctx.fillStyle = "#142138";
      ctx.fillRect(x, y, w, bar);
      ctx.font = `500 ${Math.max(1, Math.round(bar * 0.46))}px system-ui`;
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#e4edf9";
      ctx.fillText(view.label(), x + bar / 3, y + bar / 2, w - bar * 2 / 3);
    });
  }
  return { canvas, draw };
}

function download(blob, filename) {
  if (!blob?.size) throw Error("The browser produced an empty export.");
  const link = document.createElement("a");
  link.download = filename;
  link.href = URL.createObjectURL(blob);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

export async function saveSnap(capture, name) {
  capture.draw();
  const png = await new Promise(resolve => capture.canvas.toBlob(resolve, "image/png"));
  download(png, name + ".png");
}

// Keep the cancel button accessible while protecting the timeline and camera.
export async function exportReplay({ button, snap, lock, capture, name, count, seek, restore }) {
  const controller = new AbortController();
  const title = button.textContent;
  const cancel = () => controller.abort();
  button.addEventListener("click", cancel);
  button.dataset.exporting = "true";
  snap.disabled = true;
  lock(true);
  try {
    await saveAnimation(capture, name, count, seek, controller.signal, (i, n) => {
      button.textContent = `Cancel · ${i}/${n}`;
    });
  } catch (error) {
    if (!controller.signal.aborted) throw error;
  } finally {
    try {
      await restore();
    } finally {
      lock(false);
      snap.disabled = false;
      button.textContent = title;
      button.removeEventListener("click", cancel);
      delete button.dataset.exporting;
    }
  }
}

// Minimal WebM container for one VP8 track. Millisecond timecodes are derived
// from frame indices, so disk, network and GPU delays do not affect playback.
function uint(n, bytes = 4) {
  return Uint8Array.from({ length: bytes }, (_, i) => (n >>> (8 * (bytes - i - 1))) & 255);
}

function element(id, ...parts) {
  const body = new Blob(parts);
  if (body.size >= 0x0fffffff) throw Error("WebM element too large.");
  return new Blob([uint(id, Math.ceil(Math.log2(id + 1) / 8)), uint(0x10000000 + body.size), body]);
}

export function webmHeader(width, height, fps, count) {
  const ebml = element(0x1a45dfa3, element(0x4282, "webm"), element(0x4287, uint(2, 1)),
    element(0x4285, uint(2, 1)));
  const duration = new DataView(new ArrayBuffer(8));
  duration.setFloat64(0, count * 1000 / fps);
  const info = element(0x1549a966, element(0x2ad7b1, uint(1000000)), element(0x4489, duration),
    element(0x4d80, "SPHExampleGPU"), element(0x5741, "SPHExampleGPU"));
  const track = element(0xae, element(0xd7, uint(1, 1)), element(0x73c5, uint(1, 1)),
    element(0x83, uint(1, 1)), element(0x86, "V_VP8"), element(0x23e383, uint(Math.round(1e9 / fps))),
    element(0xe0, element(0xb0, uint(width)), element(0xba, uint(height))));
  // Unknown segment length lets us append clusters without buffering a second copy.
  return new Blob([ebml, uint(0x18538067), new Uint8Array([0xff]), info, element(0x1654ae6b, track)]);
}

export function webmFrame(data, timestamp, key) {
  const flags = new Uint8Array([0x81, 0, 0, key ? 0x80 : 0]);
  return element(0x1f43b675, element(0xe7, uint(Math.round(timestamp / 1000))), element(0xa3, flags, data));
}

export async function saveAnimation(capture, name, count, seek, signal, progress) {
  if (count < 2) throw Error("This simulation needs at least two saved frames.");
  if (!globalThis.VideoEncoder || !globalThis.VideoFrame) throw Error("Animation export needs WebCodecs. Open the viewer on localhost in Chrome or Edge.");
  const fps = 30;
  const { width, height } = capture.canvas;
  const config = { codec: "vp8", width, height, framerate: fps, bitrate: 12000000 };
  if (!(await VideoEncoder.isConfigSupported(config)).supported) throw Error("VP8 encoding is unavailable at this size. Try a smaller viewer window.");
  const parts = [webmHeader(width, height, fps, count)];
  let failure;
  const encoder = new VideoEncoder({
    error: err => { failure = err; },
    output(chunk) {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      parts.push(webmFrame(data, chunk.timestamp, chunk.type === "key"));
    },
  });
  try {
    encoder.configure(config);
    for (let i = 0; i < count; i++) {
      signal.throwIfAborted();
      if (failure) throw failure;
      progress(i + 1, count);
      await seek(i);
      signal.throwIfAborted();
      capture.draw();
      const frame = new VideoFrame(capture.canvas, { timestamp: Math.round(i * 1e6 / fps) });
      try {
        encoder.encode(frame, { keyFrame: i % 60 === 0 });
      } finally {
        frame.close();
      }
      if (encoder.encodeQueueSize > 6) await encoder.flush();
      if (i % 5 === 0) await new Promise(resolve => setTimeout(resolve, 0));
    }
    await encoder.flush();
    signal.throwIfAborted();
    if (failure) throw failure;
    if (parts.length !== count + 1) throw Error("The encoder skipped frames. No file was saved.");
    download(new Blob(parts, { type: "video/webm" }), name + ".webm");
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
}
