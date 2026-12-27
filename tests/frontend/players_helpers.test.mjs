import assert from "node:assert/strict";
import test from "node:test";

globalThis.document = { querySelector: () => null };
globalThis.window = { addEventListener() {}, setTimeout() {} };

const { mountProgress, progressText } = await import("../../webapp/static/js/players.js?node-test=1");
const check = (status, done = 0, total = 0, finished = false) => ({ status, finished, progress: { done, total } });

test("progress is described in plain words", () => {
  assert.equal(progressText(check("queued")), "Waiting for a free worker");
  assert.equal(progressText(check("running")), "Reading the games");
  assert.equal(progressText(check("running", 3, 9)), "Analyzed 3 of 9 games");
  assert.equal(progressText(check("running", 9, 9)), "Weighing the games together");
});

function page() {
  const text = { textContent: "" };
  const bar = { style: {} };
  return { text, bar, root: { dataset: { checkId: "1" }, querySelector: (name) => (name.includes("text") ? text : bar) } };
}

test("polling updates the page, survives an error and reloads at the end", async () => {
  const { root, text, bar } = page();
  let reloads = 0;
  const poll = async (response) => {
    globalThis.fetch = async () => { if (response instanceof Error) throw response; return response; };
    await mountProgress(root, () => { reloads += 1; });
  };
  const ok = (value) => ({ ok: true, status: 200, json: async () => ({ check: value }) });

  await poll(ok(check("running", 1, 4)));
  assert.equal(text.textContent, "Analyzed 1 of 4 games");
  assert.equal(bar.style.transform, "scaleX(0.25)");
  await poll(new Error("offline"));
  assert.equal(text.textContent, "Connection lost. Trying again");
  assert.equal(reloads, 0);
  await poll(ok(check("completed", 4, 4, true)));
  await poll({ ok: false, status: 404 });
  assert.equal(reloads, 2);
});
