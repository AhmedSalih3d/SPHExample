export async function deleteSweep(folder, button) {
  if (!confirm(`Permanently delete this comparison and all run data in output/sweeps/${folder}?\n\nOpen views of these runs will stop working. This cannot be undone.`)) return false;
  button.disabled = true;
  try {
    const response = await fetch("/api/builder/sweeps", {
      method: "DELETE",
      headers: { "Content-Type": "application/json", "X-Builder-Delete": "1" },
      body: JSON.stringify({ folder }),
    });
    const result = await response.json();
    if (!response.ok || !result.deleted) throw Error(result.error || "Deletion was not confirmed.");
    return true;
  } catch (error) {
    alert("Could not delete comparison. " + error.message);
    button.disabled = false;
    return false;
  }
}
