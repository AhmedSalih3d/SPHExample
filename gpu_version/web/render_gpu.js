const key = "sph.renderPowerPreference";

export function renderPreference() {
  try {
    if (localStorage.getItem(key) === "high-performance") return "high-performance";
  } catch {}
  return "low-power";
}

export function saveRenderPreference(value) {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

const builderSelect = document.getElementById("builderRenderGPU");
if (builderSelect) {
  const sync = () => { builderSelect.value = renderPreference(); };
  sync();
  window.addEventListener("storage", sync);
  builderSelect.addEventListener("change", () => {
    if (!saveRenderPreference(builderSelect.value)) {
      sync();
      alert("Browser storage is disabled. Choose the rendering GPU directly in LiveViewer.");
    }
  });
}
