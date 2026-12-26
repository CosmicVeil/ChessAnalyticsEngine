import { mountSourceTabs } from "./analyze.js";

const POLL_MS = 1500;

export function progressText(check) {
  if (check.status === "queued") return "Waiting for a free worker";
  const { done, total } = check.progress;
  if (!total) return "Reading the games";
  if (done >= total) return "Weighing the games together";
  return `Analyzed ${done} of ${total} games`;
}

export function mountPlayerForm(form) {
  const tabs = mountSourceTabs(form);
  const status = form.querySelector("[data-form-status]");
  const name = form.querySelector("[data-player-name]");
  const button = form.querySelector("button[type=submit]");
  const showName = () => { name.hidden = tabs.mode === "profile"; };
  // The tabs switch in their own listeners, which were added first.
  for (const type of ["click", "keydown"]) {
    form.querySelector("[role=tablist]").addEventListener(type, showName);
  }
  showName();

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    status.textContent = "";
    const data = new FormData();
    data.append("csrf_token", form.elements.csrf_token.value);
    if (tabs.mode === "profile") data.append("lichess_player", form.elements.lichess_player.value);
    else data.append("player_name", form.elements.player_name.value);
    if (tabs.mode === "paste") data.append("pgn_text", form.elements.pgn_text.value);
    const file = form.elements.pgn_file.files[0];
    if (tabs.mode === "file" && file) {
      if (file.size > Number(form.dataset.maxUploadBytes)) {
        status.textContent = `PGN files can be at most ${form.dataset.maxUploadLabel}.`;
        return;
      }
      data.append("pgn_file", file);
    }
    button.disabled = true;
    try {
      const response = await fetch("/api/player-checks", { method: "POST", body: data });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.error?.message || "The games were not accepted.");
      window.location.assign(body.links.page);
    } catch (error) {
      status.textContent = error.message;
      button.disabled = false;
    }
  });
}

export function mountProgress(root, reload = () => window.location.reload()) {
  const text = root.querySelector("[data-progress-text]");
  const bar = root.querySelector("[data-progress-bar]");
  async function poll() {
    try {
      const response = await fetch(`/api/player-checks/${root.dataset.checkId}`);
      if (response.status === 401 || response.status === 404) return reload();
      if (!response.ok) throw new Error();
      const { check } = await response.json();
      // The finished page is rendered by the server.
      if (check.finished) return reload();
      text.textContent = progressText(check);
      const { done, total } = check.progress;
      bar.style.transform = `scaleX(${total ? done / total : 0})`;
    } catch {
      text.textContent = "Connection lost. Trying again";
    }
    return window.setTimeout(poll, POLL_MS);
  }
  return poll();
}

const form = document.querySelector("[data-player-form]");
if (form) mountPlayerForm(form);
const pending = document.querySelector("[data-check-id]");
if (pending) mountProgress(pending);
