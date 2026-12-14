// Copy the view in world coordinates, leaving particle spacing, domain bounds
// and projection type local to each simulation.
function copyView(source, target) {
  target.target[0] = source.target[0];
  target.target[1] = source.target[1];
  const halfHeight = viewHeight(source);
  if (!target.is3D) {
    target.orthoHalfHeight = halfHeight;
    return;
  }
  target.distance = halfHeight / Math.tan(target.fov / 2);
  if (source.is3D) {
    target.target[2] = source.target[2];
    target.yaw = source.yaw;
    target.pitch = source.pitch;
  }
}

function viewHeight(camera) {
  return camera.is3D ? camera.distance * Math.tan(camera.fov / 2) : camera.orthoHalfHeight;
}

export function connectSweepViews(tiles, link, fit) {
  let active = tiles[0];
  function synchronize(source) {
    active = source;
    if (!link.checked) return;
    for (const tile of tiles) {
      if (tile === source) continue;
      copyView(source.camera, tile.camera);
      tile.render();
    }
  }
  for (const tile of tiles) tile.viewChanged = () => synchronize(tile);
  link.onchange = () => synchronize(active);
  fit.onclick = () => {
    const min = [0, 1, 2].map(i => Math.min(...tiles.map(t => t.camera.domainMin[i])));
    const max = [0, 1, 2].map(i => Math.max(...tiles.map(t => t.camera.domainMax[i])));
    const aspect = Math.min(...tiles.map(t => t.aspect()));
    const dx = Math.max(...tiles.map(t => t.camera.dx));
    const views = tiles.map(t => link.checked
      ? t.fittedView(min, max, aspect, dx)
      : t.fittedView(t.camera.domainMin, t.camera.domainMax, t.aspect(), t.camera.dx));
    // Fit the most demanding projection when comparing 2D and 3D together.
    const widest = views.reduce((a, b) => viewHeight(a) >= viewHeight(b) ? a : b);
    tiles.forEach((tile, i) => {
      copyView(views[i], tile.camera);
      if (link.checked) copyView(widest, tile.camera);
      tile.render();
    });
  };
  if (link.checked) synchronize(active);
}
