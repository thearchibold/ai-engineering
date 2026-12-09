// Main process: owns the window, the settings file, and every HTTP call to the harness server.
// The page never sees the API key and never talks to the network itself (no CORS, smaller attack surface).
const { app, BrowserWindow, dialog, ipcMain } = require("electron");
const fs = require("node:fs/promises");
const path = require("node:path");

const DEFAULTS = { serverUrl: "http://127.0.0.1:8000", apiKey: "" };
const settingsFile = () => path.join(app.getPath("userData"), "settings.json");
let pickedPath = null; // the only file the page may upload: one the user chose in the dialog

async function getSettings() {
  try {
    return { ...DEFAULTS, ...JSON.parse(await fs.readFile(settingsFile(), "utf8")) };
  } catch {
    return { ...DEFAULTS };
  }
}

async function saveSettings(s) {
  const serverUrl = String(s?.serverUrl ?? "").trim();
  if (!/^https?:\/\/\S+$/.test(serverUrl)) throw new Error("Server URL must start with http:// or https://");
  await fs.writeFile(settingsFile(), JSON.stringify({ serverUrl, apiKey: String(s?.apiKey ?? "") }, null, 2));
}

async function api(pathname, { timeoutMs = 10_000, ...init } = {}) {
  const s = await getSettings();
  const base = s.serverUrl.replace(/\/$/, "");
  let res;
  try {
    res = await fetch(base + pathname, {
      ...init,
      headers: s.apiKey ? { "X-API-Key": s.apiKey } : {},
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (e) {
    if (e.name === "TimeoutError") return { ok: false, error: `Server did not answer within ${timeoutMs / 1000} s` };
    return { ok: false, error: `Cannot reach server at ${s.serverUrl}` };
  }
  let body = null;
  try {
    body = await res.json();
  } catch {}
  if (!res.ok) return { ok: false, error: `${res.status}: ${body?.detail ?? res.statusText}` };
  return { ok: true, body };
}

ipcMain.handle("settings:get", () => getSettings());
ipcMain.handle("settings:save", (_e, s) => saveSettings(s));
ipcMain.handle("health", () => api("/health"));
ipcMain.handle("profiles", async () => {
  const r = await api("/profiles");
  return r.ok ? r.body : [];
});
ipcMain.handle("pick-file", async (e) => {
  const r = await dialog.showOpenDialog(BrowserWindow.fromWebContents(e.sender), {
    properties: ["openFile"],
    filters: [{ name: "Invoices", extensions: ["png", "jpg", "jpeg", "pdf"] }],
  });
  pickedPath = r.canceled ? null : r.filePaths[0];
  return pickedPath;
});
ipcMain.handle("extract", async (_e, filePath, profile, ocrModel) => {
  if (!filePath || filePath !== pickedPath) return { ok: false, error: "Choose the file with the Choose file button first" };
  const form = new FormData();
  form.append("file", new Blob([await fs.readFile(filePath)]), path.basename(filePath));
  form.append("profile", String(profile));
  form.append("ocr_model", String(ocrModel));
  return api("/extract", { method: "POST", body: form, timeoutMs: 10 * 60_000 });
});

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: 1400,
    height: 950,
    title: "Invoice Harness",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      plugins: true, // Chromium's PDF viewer for the preview
    },
  });
  // Stay on our page: dropping a file on the window would otherwise navigate to it
  // (and an HTML file would then run with window.api available).
  win.webContents.on("will-navigate", (e) => e.preventDefault());
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.loadFile("index.html");
});

app.on("window-all-closed", () => app.quit());
