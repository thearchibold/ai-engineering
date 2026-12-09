// Page logic. Model output is untrusted: everything is rendered with textContent, never innerHTML.
const $ = (id) => document.getElementById(id);
const CHECKS = ["schema", "line_total", "subtotal", "vat_base", "vat_amount", "total", "due_date", "vat_id", "grounding"];
let filePath = null;

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = String(text);
  if (cls) e.className = cls;
  return e;
}

function showMessage(text) {
  $("message").textContent = text || "";
  $("message").hidden = !text;
}

function table(headers, rows) {
  const t = el("table");
  const tr = el("tr");
  headers.forEach((h) => tr.append(el("th", h)));
  t.append(tr);
  rows.forEach((r) => {
    const row = el("tr");
    r.forEach((c) => row.append(el("td", c ?? "–")));
    t.append(row);
  });
  return t;
}

function details(summary, body) {
  const d = el("details");
  d.append(el("summary", summary), el("pre", body));
  return d;
}

// --- server status + settings ---------------------------------------------

async function refreshHealth() {
  const r = await window.api.health();
  const light = $("server-status");
  if (!r.ok) {
    light.textContent = r.error.startsWith("Cannot reach") ? "● server unreachable" : `● ${r.error}`;
    light.className = "status-light bad";
    light.title = r.error;
    return;
  }
  const select = $("ocr-model");
  const ocrModels = r.body.ocr_models;
  if ([...select.options].map((o) => o.value).join() !== ocrModels.join()) {   // rebuild only on change
    const current = select.value;
    select.replaceChildren(...ocrModels.map((m) => el("option", m)));
    if (ocrModels.includes(current)) select.value = current;
  }
  // only the selected OCR model has to be installed, not every selectable one
  const missing = Object.entries(r.body.models)
    .filter(([m, ok]) => !ok && (!ocrModels.includes(m) || m === select.value)).map(([m]) => m);
  const good = r.body.ollama && missing.length === 0;
  light.textContent = good ? "● connected" : r.body.ollama ? `● missing model: ${missing.join(", ")}` : "● Ollama down";
  light.className = `status-light ${good ? "good" : "bad"}`;
  light.title = "";
}

async function loadProfiles() {
  const select = $("profile");
  const current = select.value;
  select.replaceChildren(...(await window.api.profiles()).map((p) => el("option", p)));
  if (current) select.value = current;
}

$("settings-btn").addEventListener("click", async () => {
  const s = await window.api.getSettings();
  $("server-url").value = s.serverUrl;
  $("api-key").value = s.apiKey;
  $("settings").hidden = !$("settings").hidden;
});

$("settings").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await window.api.saveSettings({ serverUrl: $("server-url").value, apiKey: $("api-key").value });
    $("settings").hidden = true;
    showMessage("");
    await Promise.all([refreshHealth(), loadProfiles()]);
  } catch (err) {
    showMessage(String(err.message || err).replace(/^Error invoking remote method '[^']+': (Error: )?/, ""));
  }
});

// --- file + preview -------------------------------------------------------

$("choose").addEventListener("click", async () => {
  const p = await window.api.pickFile();
  if (!p) return;
  filePath = p;
  $("file-name").textContent = p.split(/[\\/]/).pop();
  $("run").disabled = false;
  $("badge").hidden = true;
  const url = "file://" + encodeURI(p.replace(/\\/g, "/"));
  const preview = /\.pdf$/i.test(p) ? Object.assign(el("iframe"), { src: url }) : Object.assign(el("img"), { src: url, alt: "invoice" });
  $("preview").replaceChildren(preview);
  $("result").replaceChildren(el("p", "Press Run to extract.", "muted"));
});

// --- run + results ---------------------------------------------------------

$("run").addEventListener("click", async () => {
  $("run").disabled = true;
  $("spinner").hidden = false;
  $("badge").hidden = true;
  showMessage("");
  try {
    const r = await window.api.extract(filePath, $("profile").value, $("ocr-model").value);
    if (!r.ok) return showMessage(r.error);
    renderResult(r.body);
  } finally {
    $("run").disabled = false;
    $("spinner").hidden = true;
  }
});

function renderResult(res) {
  const badge = $("badge");
  badge.hidden = false;
  badge.textContent = res.status === "ok" ? "✅ ok" : "⚠ needs review";
  badge.className = `badge ${res.status === "ok" ? "good" : "warn"}`;

  const out = [];
  const d = res.data;
  if (d) {
    const scalars = Object.entries(d).filter(([, v]) => !Array.isArray(v));
    out.push(el("h2", "Extracted fields"), table(["Field", "Value"], scalars));
    if (d.line_items) {
      out.push(el("h2", "Line items"),
        table(["Description", "Qty", "Unit price", "VAT %", "Line total"],
          d.line_items.map((li) => [li.description, li.quantity, li.unit_price, li.vat_rate, li.line_total])));
    }
    if (d.vat) out.push(el("h2", "VAT"), table(["Rate %", "Base", "Amount"], d.vat.map((v) => [v.rate, v.base, v.amount])));
  } else {
    out.push(el("p", "No valid data could be extracted.", "muted"));
  }

  out.push(el("h2", "Checks"));
  const chips = el("div", null, "chips");
  CHECKS.forEach((id) => {
    const failed = res.failed_checks.some((f) => f.startsWith(id));
    chips.append(el("span", `${failed ? "✗" : "✓"} ${id}`, `chip ${failed ? "bad" : "good"}`));
  });
  out.push(chips);
  if (res.failed_checks.length) {
    const ul = el("ul", null, "failures");
    res.failed_checks.forEach((f) => ul.append(el("li", f)));
    out.push(ul);
  }

  const t = res.trace;
  out.push(el("h2", "Trace"));
  out.push(el("p", `OCR model: ${t.ocr_model} · attempts: ${t.attempts} · pages: ${t.pages} · cached pages: ${t.ocr_cache_hits} · timings (s): ` +
    Object.entries(t.timings).map(([k, v]) => `${k} ${v}`).join(", "), "muted"));
  out.push(details("OCR text", t.ocr_text));
  t.calls.forEach((c, i) => {
    out.push(details(`#${i + 1} ${c.stage} · ${c.model} · ${c.seconds}s`, `PROMPT\n${c.prompt}\n\nRESPONSE\n${c.response}`));
  });
  $("result").replaceChildren(...out);
}

// --- start -------------------------------------------------------------------

$("ocr-model").addEventListener("change", refreshHealth);

refreshHealth();
loadProfiles();
setInterval(refreshHealth, 10_000);
