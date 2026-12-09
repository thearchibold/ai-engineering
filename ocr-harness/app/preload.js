// The only bridge between the page and the main process. Keep it tiny.
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("api", {
  getSettings: () => ipcRenderer.invoke("settings:get"),
  saveSettings: (s) => ipcRenderer.invoke("settings:save", s),
  pickFile: () => ipcRenderer.invoke("pick-file"),
  health: () => ipcRenderer.invoke("health"),
  profiles: () => ipcRenderer.invoke("profiles"),
  extract: (filePath, profile, ocrModel) => ipcRenderer.invoke("extract", filePath, profile, ocrModel),
});
