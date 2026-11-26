# OCR Harness — Design

Date: 2026-11-26

## Intent

A study project for learning how to design and build a custom harness around a
local model. The long-term goal is to build harnesses for local businesses that
replace paid cloud document APIs with a model running on their own hardware.

The first use case is **supplier invoices → validated structured data**.

Shape: a **desktop app** (Electron) where a user uploads invoices, talking to a
**Python API server** that runs the harness and the models (Ollama). In this
project everything runs on one Apple M4 with 16 GB RAM. In production the
Python server moves to an **EC2 GPU instance**; the desktop app just points at
a different URL.

What makes this sellable later is a number, not a claim: "on your invoices,
X% of fields are right, Y% get flagged for review, and Z% are wrong but not
flagged, at €0 per page." The harness has to produce that number.

## Goals

1. A pipeline that takes an invoice (PNG/JPG/PDF) and returns either validated
   JSON or `needs_review` with the reasons.
2. An evaluation that scores the pipeline against invoices whose correct answers
   are known, and compares it with a one-step baseline.
3. A generator for synthetic supplier invoices with ground-truth JSON, so
   evaluation works before any real samples exist.
4. A clear split between the **reusable harness** and a **profile** (the
   per-client part: schema, prompts, business checks). Onboarding a new client
   or document type = a new profile + test samples, not a rewrite.
5. Code small and plain enough to read end to end. Each harness principle is
   visible where it's applied (see "Principles" below).
6. A Python HTTP API wrapping the pipeline, built so it can later be deployed
   to EC2 unchanged.
7. An Electron desktop app: upload an invoice with a button, see the status,
   extracted fields, check results, OCR text and full trace.

## Non-goals (for this design)

- Deploying to EC2 (instance choice, Docker, HTTPS/TLS, domain, monitoring).
  Separate later step. The server is built to be deployable, not deployed.
- Packaging the desktop app as an installer (`.dmg`/`.exe`). Runs with
  `npm start` for now. (Easy later: the app contains no Python.)
- Multi-tenant server (many client businesses sharing one server, per-client
  logins, data separation, job queue across clients). See "Open decision".
- Fine-tuning any model.
- Integration with accounting software (DATEV, Lexoffice, etc.).
- Handwriting, receipts, or document types other than supplier invoices.
- Cloud fallback.

## Anti-goals (failure even if it "works")

- **Silent wrong answers.** An invoice that is wrong but marked OK is worse
  than one that is flagged. The design optimizes for catching errors, and the
  evaluation reports silent errors as the headline metric.
- **Framework-shaped code.** No LangChain/LlamaIndex or homegrown plugin
  systems. A learner must be able to see every prompt and every raw model
  response.
- **Hidden state.** Every run must be reproducible and inspectable from its
  trace.

## Constraints

- **Locale: mostly German invoices, some English; handle both.**
  - Generator: ~80% German (labels like "Rechnung", "Rechnungsnummer",
    "USt-IdNr.", "Nettobetrag", "MwSt."; `1.234,56`; `26.11.2026`; `de_DE`
    faker data, DE VAT IDs `DE` + 9 digits, rates 19% / 7%), ~20% English
    (`1,234.56`; English labels; mixed EU supplier countries).
  - Extraction prompt tells the model the invoice may be German or English and
    asks for numbers as plain decimals (`1234.56`) and dates as ISO.
  - Normalization (for grounding checks against OCR text, and for scoring)
    understands both `1.234,56` and `1,234.56`, and both `DD.MM.YYYY` and ISO /
    English date forms.
  - VAT ID check accepts the general EU pattern (country code + 2–12
    alphanumerics), with a stricter rule for `DE` + 9 digits.
- Hardware: Apple M4, 16 GB unified memory. Models run in Ollama (installed,
  v0.40.18), reached through its local HTTP API at `localhost:11434`.
- OCR model: `deepseek-ocr:latest` (3.3B, F16, already pulled). Its Ollama
  template is a raw passthrough (`{{ .Prompt }}`), so the harness sends
  DeepSeek-OCR's native prompts itself, e.g. `"<image>\n<|grounding|>Convert
  the document to markdown."` with the image attached.
- Extraction model: `qwen3:4b` (to be pulled, ~2.5 GB). Run with thinking off
  and Ollama's `format` set to the invoice JSON schema (structured output).
- Both models don't need to be resident at once; Ollama swaps them.
- Python via `uv`. Dependencies kept to: `pillow` (generator, image prep),
  `pypdfium2` (PDF → images, no system deps), `pydantic` (schema + JSON schema
  for Ollama), `faker` (realistic fake supplier data), `fastapi` + `uvicorn` +
  `python-multipart` (API server, file uploads), `pytest`.
- Talk to Ollama with stdlib `urllib`, not the `ollama` package, so the raw
  request/response is visible. (Learning goal over convenience.) Ollama URL is
  configurable (`OLLAMA_URL`, default `http://localhost:11434`).
- Desktop app: Electron on Node v24 (installed). Plain HTML/CSS/JS, no
  React, no bundler, no TypeScript build step. Only npm dependency: `electron`.
- Cost risk for production, recorded so it isn't forgotten: an always-on EC2
  GPU instance costs on the order of $400+/month, while cloud invoice APIs are
  ~$0.01/page. Self-hosting only wins on cost when one server is shared by many
  clients, volumes are high, or the server runs on demand. Otherwise the
  selling point is privacy/control rather than cost.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | One step: DeepSeek-OCR prompted to emit JSON directly | Simplest; but an OCR model is poor at instruction-following, so JSON will be unreliable. Teaches little beyond prompting. |
| **B** | **Two steps + checks: OCR → markdown, small text LLM → schema-constrained JSON, code validates, retry once with errors, else flag** | **Chosen.** The real-world pattern; teaches stages, contracts, validation, retries, escalation. Fits in 16 GB. |
| C | OCR + per-supplier regex/templates | Fast and predictable, but breaks on every new layout; works against reusability across clients. |

B was chosen. A is kept as a **baseline** inside the evaluation so the value of
the extra stages is measured, not assumed.

Test data: synthetic invoices with known answers were chosen over waiting for
real samples. Known downside: synthetic invoices are cleaner than real ones, so
scores will be optimistic until real invoices go through the same evaluation.

Desktop app:

| | Approach | Trade-off |
|---|---|---|
| | pywebview (native window around an HTML page) | One Python dep, small; less like how modern harness apps ship. |
| | Tkinter | No deps; dated look, skills don't transfer. |
| **C** | **Electron** | **Chosen.** How LM Studio-style apps are built; uses the installed Node; JS only. Large packaged size (~150 MB). |
| | Tauri | Small app (~10 MB) but needs the Rust toolchain (not installed) and a third language. |

Because production runs Python on EC2, the app is a pure client of the HTTP
API, so packaging later doesn't involve bundling Python.

## Design

### Pipeline (approach B)

```
invoice file
  └─ 1. load      PDF/PNG/JPG → page images (pypdfium2 for PDF, ~200 DPI)
  └─ 2. ocr       each page → markdown via deepseek-ocr; pages joined
  └─ 3. extract   markdown → JSON via qwen3:4b, constrained to profile schema
  └─ 4. validate  schema parse (pydantic) + profile business checks
  └─ 5. retry     on failure: one more extract call, with the check errors
                  appended to the prompt; validate again
  └─ 6. result    status = ok | needs_review, data, list of failed checks
```

Each stage is a plain function with explicit input/output types. The
orchestrating function is short and reads top to bottom.

### Profile (the per-client part)

One Python module per profile, e.g. `profiles/supplier_invoice.py`, defining:

- `Invoice` pydantic model (the output contract). Fields:
  supplier name, supplier address, supplier VAT ID, invoice number, invoice
  date, due date (optional), currency, line items (description, quantity,
  unit price, line total, VAT rate), subtotal, VAT breakdown (list of
  `{rate, base, amount}`, so mixed-rate invoices work), total.
  Money as `Decimal`, dates as `date`. *(Builder's call: VAT as a list from
  the start; single-rate is just a list of one.)*
- `EXTRACT_PROMPT`: the extraction instructions.
- `checks(invoice) -> list[str]`: business rules returning failure messages:
  - each line: quantity × unit price ≈ line total (tolerance ±0.01)
  - sum(line totals) ≈ subtotal
  - per VAT rate: base = sum of line totals at that rate; amount ≈ base × rate
  - sum(VAT bases) ≈ subtotal; subtotal + sum(VAT amounts) ≈ total
  - dates parse; due date ≥ invoice date
  - VAT ID matches a basic EU format pattern
  - **Grounding checks** (harness-level, apply to every profile): each
    identifier-like field the profile marks as grounded (invoice number, VAT
    ID, invoice date, total) must appear in the OCR text after normalization.
    Arithmetic checks can't catch a misread invoice number or a hallucinated
    VAT ID; this can. *(Builder's call, added to serve the "no silent wrong
    answers" anti-goal.)*

A plain module was chosen over YAML config: schema and checks are code anyway,
and one file per client is easy to read.

### Observability

Every run writes a trace JSON to `runs/<timestamp>-<file>.json`: input path,
model names, every prompt sent, every raw response, parsed output, check
results, retry count, per-stage timings. This is the main tool for
understanding and debugging the harness.

### OCR cache

OCR output is cached on disk keyed by `sha256(image bytes) + model + prompt`.
Iterating on extraction prompts or checks then doesn't re-run OCR. This
matters for the learning loop (OCR is the slow stage).

### Synthetic invoice generator

`generate.py` writes N invoices to `data/synthetic/`: for each, an image
(PNG, and some as PDF) plus the ground-truth JSON matching the `Invoice`
schema.

- Fake suppliers, addresses, VAT IDs, line items via `faker`; totals computed
  correctly so ground truth is consistent.
- 3–4 layout templates drawn with Pillow (header positions, table styles, totals
  block placement), chosen at random.
- Degradations, applied at random: slight rotation, blur, noise, JPEG
  compression, lowered contrast, to imitate scans and phone photos.
- Seeded, so a dataset can be regenerated identically.

### Evaluation

`evaluate.py` runs a pipeline over a dataset folder (any folder of
`<name>.{png,jpg,pdf}` + `<name>.json`, so real invoices plug in later) and
reports:

- **Per-field accuracy**, after normalization (numbers → Decimal, dates → ISO,
  strings → trimmed/casefolded/whitespace-collapsed). *(Builder's calls:)*
  - Numbers, dates, IDs, invoice number: exact after normalization.
  - Free text (supplier name, address, line descriptions): correct if
    `difflib` similarity ≥ 0.9, so line breaks vs commas don't count as errors.
  - Line items: if the count differs, all line-item fields for that invoice
    count as wrong; if it matches, items are compared in order, field by field.
  - VAT breakdown: matched by rate.
- **Document accuracy**: share of invoices with every field correct.
- **Flag rate**: share marked `needs_review`.
- **Silent error rate**: share marked `ok` but with at least one wrong field.
  Headline metric.
- **Catch rate**: of the invoices with errors, the share that were flagged.
- **Seconds per page**, split by stage, with model load time reported
  separately (from Ollama's `load_duration`), so both "warm" and "including
  model swaps" numbers are visible. *(Builder's call.)*

It runs both **B (pipeline)** and **A (baseline: deepseek-ocr asked for JSON
directly)** and prints a side-by-side table, plus writes a markdown report to
`reports/`.

*(Builder's call:)* A goes through the same validation as B (schema + business
checks + grounding), but with no retry. Output that doesn't parse as JSON is
`needs_review`. This way the comparison isolates what the two-step extraction
and retry add, and A's silent error rate means something.

### API server

FastAPI app, started with `uv run python -m harness serve`. Binds `127.0.0.1`
by default (`--host 0.0.0.0` on EC2). Same pipeline function the CLI uses; the
server adds no harness logic.

- `GET /health` → Ollama reachable, required models present, profiles
  available. The app shows this as a status light.
- `GET /profiles` → list of profile names (for a dropdown).
- `POST /extract` (multipart: `file`, `profile`) → `{status, data,
  failed_checks, trace}`. The full trace is returned inline so the app can show
  it without a second call; it's also written to `runs/`.
- Synchronous request: one invoice takes tens of seconds; the app shows a
  spinner. *(Builder's call; async jobs + polling come with the multi-tenant
  decision.)*
- One pipeline run at a time, guarded by a lock, because there's one GPU.
  Marked `ponytail:` in code with the upgrade path (a job queue).
- **Auth:** if `HARNESS_API_KEY` is set, every request must send it in an
  `X-API-Key` header, else 401. Unset = no auth, for local development only.
  *(Builder's call: one key per server matches one-server-per-client.)*
- Upload limits: max file size (e.g. 20 MB) and allowed types (PNG, JPG, PDF)
  checked before anything else runs — this is a trust boundary.

### Desktop app (Electron)

```
app/
  main.js      creates the window; stores settings (server URL, API key)
  preload.js   exposes a tiny, safe bridge to the page (contextIsolation on)
  index.html   the page
  renderer.js  upload, call API, render result
  style.css
```

The app does **not** start the Python server; in development you run
`harness serve` in a terminal, exactly as on EC2. *(Builder's call: keeps one
way of running the server.)*

Page:

```
┌ Invoice Harness ─────────────── server: ● connected  [⚙ settings] ┐
│ Profile [supplier_invoice ▾]   [ Choose file… ]  [ Run ]          │
│                                         status: ✅ ok / ⚠ review   │
├───────────────────────┬──────────────────────────────────────────┤
│  invoice preview      │  Extracted fields (table)                 │
│  (image, or PDF via   │  Line items (table)  ·  VAT breakdown     │
│   Chromium's viewer)  │  Checks: ✓ sums ✓ VAT ✗ grounding: …      │
│                       │  ▸ OCR markdown                           │
│                       │  ▸ Trace: prompts, raw responses, timings │
└───────────────────────┴──────────────────────────────────────────┘
```

- Settings: server URL (default `http://127.0.0.1:8000`) and API key, saved in
  Electron's user-data folder.
- One invoice at a time. History is the `runs/` folder on the server; no
  history view in the app for now.
- Errors (server down, 401, invalid file, timeout) shown as a readable message
  in the page, never a blank screen.

### CLI

```
uv run python -m harness run <file> [--profile supplier_invoice]
uv run python -m harness eval <dataset_dir> [--baseline]
uv run python -m harness serve [--host 127.0.0.1] [--port 8000]
uv run python generate.py --n 50 --seed 1
cd app && npm start
```

### Tests

Pure-logic tests only, no Ollama needed: profile checks, normalization, and
scoring (`tests/test_logic.py`). Plus API tests with FastAPI's `TestClient`
and the pipeline stubbed: auth (401 without key), upload rejection (wrong type,
too large), response shape (`tests/test_api.py`). Model calls are covered by
running the eval. The Electron app is checked by hand.

### Principles made visible

A short `README.md` maps each principle to where it lives in the code:
staged pipeline with explicit contracts; constrained decoding (schema-forced
output); deterministic validation of model output; retry with error feedback;
escalation to a human instead of guessing; tracing every call; caching the
expensive stage; measuring against ground truth and a baseline; separating
reusable harness from client profile; one pipeline behind several front ends
(CLI, API, desktop app); validating input at the trust boundary.

## Open decision (before EC2)

One server per client, or one shared server for many client businesses? The
current design assumes **one per client** (single API key, no data
separation, one-at-a-time processing). A shared server would add per-client
keys, separated `runs/` and profiles per client, and a job queue. Decide this
together with the cost question in Constraints before the EC2 step.

## Left to the builder

- Exact file/module layout within the shape above.
- Layout templates and degradation parameters in the generator.
- Exact prompt wording (starting from DeepSeek-OCR's documented prompts).
- Report formatting.
- Default dataset size for a first eval run (suggest ~30 invoices, since OCR on
  CPU/GPU-shared memory is the slow part).
