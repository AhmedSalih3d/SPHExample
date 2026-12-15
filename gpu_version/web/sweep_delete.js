export async function deleteSweep(folder) {
  const dialog = document.createElement("dialog");
  dialog.className = "sweep-delete";
  dialog.setAttribute("aria-labelledby", "sweep-delete-title");
  dialog.setAttribute("aria-describedby", "sweep-delete-path sweep-delete-warning");
  dialog.innerHTML = `
    <h2 id="sweep-delete-title">Delete comparison?</h2>
    <div>
      <code id="sweep-delete-path"></code>
      <p id="sweep-delete-warning">This permanently deletes all run data in this folder. Open views of these runs will stop working. You can’t undo this action.</p>
      <p role="alert"></p>
    </div>
    <footer>
      <button type="button" autofocus>Cancel</button>
      <button type="button" class="delete">Delete comparison</button>
    </footer>`;
  dialog.querySelector("code").textContent = "output/sweeps/" + folder;
  const [cancel, remove] = dialog.querySelectorAll("button");
  const message = dialog.querySelector('[role="alert"]');
  // Keep the builder's editing shortcuts out of the modal.
  dialog.onkeydown = event => event.stopPropagation();
  dialog.oncancel = event => { if (remove.disabled) event.preventDefault(); };
  cancel.onclick = () => dialog.close();
  remove.onclick = async () => {
    cancel.disabled = remove.disabled = true;
    remove.textContent = "Deleting…";
    message.textContent = "";
    try {
      const response = await fetch("/api/builder/sweeps", {
        method: "DELETE",
        headers: { "Content-Type": "application/json", "X-Builder-Delete": "1" },
        body: JSON.stringify({ folder }),
      });
      const result = await response.json();
      if (!response.ok || !result.deleted) throw Error(result.error || "Deletion was not confirmed.");
      dialog.close("deleted");
    } catch (error) {
      message.textContent = "Could not delete comparison. " + error.message;
      cancel.disabled = remove.disabled = false;
      remove.textContent = "Try again";
      cancel.focus();
    }
  };
  document.body.append(dialog);
  const closed = new Promise(resolve => dialog.onclose = resolve);
  dialog.showModal();
  await closed;
  dialog.remove();
  return dialog.returnValue === "deleted";
}
