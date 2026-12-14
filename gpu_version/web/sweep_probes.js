// Same-origin tiles have independent probe IDs, cameras and sampling grids.
// Match copies by identity so local probes at identical positions stay independent.
export function connectSweepProbes(tiles, applyToAll) {
  const links = new WeakMap();
  let copying = false;

  function propagate(source, kind, item, present) {
    if (copying || !applyToAll()) return;
    const key = links.get(item) || Symbol();
    links.set(item, key);
    copying = true;
    try {
      for (const tile of tiles) {
        if (tile === source) continue;
        const points = kind === "point";
        const items = points ? tile.pins.pinnedProbes : tile.lines.lines;
        const existing = items.find(other => links.get(other) === key);
        if (!present) {
          if (existing && points) tile.pins.removePin(existing.id);
          if (existing && !points) tile.lines.deleteLine(existing.id);
          continue;
        }
        const copy = points
          ? tile.pins.pinAt(item.pos, tile.frame(), tile.init())
          : tile.lines.applySharedLine(existing, item, tile.frame(), tile.init());
        links.set(copy, key);
      }
    } finally {
      copying = false;
    }
  }

  for (const tile of tiles) {
    tile.pins.onPinChange = (pin, present) => propagate(tile, "point", pin, present);
    tile.lines.onLineChange = (line, present) => propagate(tile, "line", line, present);
  }
}
