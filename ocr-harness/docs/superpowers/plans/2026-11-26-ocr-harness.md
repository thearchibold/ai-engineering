# OCR Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A harness that turns supplier invoices (PNG/JPG/PDF, German or English) into validated JSON via local models in Ollama, with an evaluation against synthetic ground truth, a FastAPI server, and an Electron desktop app.

**Architecture:** One Python package `harness/` holds the pipeline (load → OCR with deepseek-ocr → extract with qwen3:4b under a JSON schema → validate → retry once → ok/needs_review) plus a per-client *profile* module. The CLI, the evaluation, and the FastAPI server all call the same `run_pipeline`. The Electron app is a pure HTTP client of the server; its main process does all HTTP so the renderer never sees the API key and CORS never applies.

**Tech Stack:** Python ≥3.12 via `uv`, pydantic, pillow, pypdfium2, faker, fastapi, uvicorn, python-multipart, pytest; Ollama HTTP API via stdlib `urllib`; Electron on Node 24, plain HTML/CSS/JS.

**Spec:** `docs/superpowers/specs/2026-11-26-ocr-harness-design.md`

## Global Constraints

- Ollama URL from env `OLLAMA_URL`, default `http://localhost:11434`. Talk to it with stdlib `urllib` only — never the `ollama` package.
- OCR model `deepseek-ocr:latest`; extraction model `qwen3:4b`, called with `think: false` and `format` = profile JSON schema. Temperature 0 for all calls.
- Python deps limited to: pillow, pypdfium2, pydantic, faker, fastapi, uvicorn, python-multipart; dev: pytest. No LangChain/LlamaIndex or plugin systems.
- Electron app: plain HTML/CSS/JS, no React, no bundler, no TypeScript; only npm dependency `electron`. `contextIsolation: true`, `nodeIntegration: false`.
- Server binds `127.0.0.1:8000` by default. If `HARNESS_API_KEY` is set, every endpoint requires header `X-API-Key` equal to it (401 otherwise).
- Uploads: max 20 MB; only PNG, JPG, PDF (checked by magic bytes).
- One pipeline run at a time in the server (lock), marked with a `ponytail:` comment naming the upgrade path (job queue).
- Money is `Decimal`, rounded `ROUND_HALF_UP` to 0.01; check tolerance is ±0.01. VAT rates are percents (`19`, `7`).
- Locale: ~80% German invoices (`1.234,56`, `26.11.2026`, `USt-IdNr.`, 19%/7%), ~20% English (`1,234.56`); parsing handles both.
- Every run writes a trace to `runs/<YYYYmmdd-HHMMSS>-<stem>.json`. OCR cache lives in `cache/ocr/`. Reports in `reports/`. Synthetic data in `data/synthetic/`. All four are gitignored (already in `.gitignore`).

## Review Focus

1. **Phone photos**: a 4000×3000 JPEG with EXIF rotation should be uprighted and downscaled (longest side ≤ 2048 px) before OCR, not sent sideways or at full size. → test in Task 4.
2. **Multi-page PDF**: every page is OCR'd and the markdown joined, so a total on page 2 still grounds. → test in Task 4.
3. **Model returns junk** (non-JSON, `null`s for required fields, prose around JSON): the result is `needs_review` with a `schema:` failure, never a crash. → test in Task 4.
4. **Ollama down or model not pulled**: CLI prints a readable error; server returns 502 with the message; `/health` reports it; the app shows it. → test in Task 6.
5. **Disguised or corrupt upload** (an `.exe` renamed `.pdf`; a truncated PDF with a valid header): 415 for the first, 422 with a message for the second — never a 500. → test in Task 6.

---

## File Structure

```
pyproject.toml
README.md                         principles → where they live (Task 7)
generate.py                       synthetic invoice generator (Task 3)
harness/
  __init__.py                     empty
  __main__.py                     CLI: run | eval | serve (Tasks 4, 5, 6)
  normalize.py                    number/date/text parsing, both locales (Task 1)
  ollama.py                       generate(), list_models(), OllamaError (Task 4)
  pipeline.py                     stages, Result, run_pipeline, run_baseline (Tasks 4, 5)
  evaluate.py                     scoring, summarize, report (Task 5)
  server.py                       create_app() (Task 6)
  profiles/
    __init__.py                   load_profile(), list_profiles() (Task 2)
    supplier_invoice.py           Invoice schema, prompt, checks (Task 2)
tests/
  test_logic.py                   normalize, profile, generator, pipeline, scoring
  test_api.py                     server
app/
  package.json  main.js  preload.js  index.html  renderer.js  style.css   (Task 7)
```

---

### Task 1: Project setup + normalization

**Files:**
- Create: `pyproject.toml`, `harness/__init__.py`, `harness/normalize.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Produces:
  - `parse_number(s: str) -> Decimal | None`
  - `find_numbers(text: str) -> set[Decimal]`
  - `find_dates(text: str) -> set[date]`
  - `norm_text(s: str) -> str` — casefold, commas/newlines → space, collapse whitespace, strip
  - `squash(s: str) -> str` — casefold, remove all whitespace

- [ ] **Step 1: Create the project**

```bash
uv init --bare --python ">=3.12" --name ocr-harness
uv add pillow pypdfium2 pydantic faker fastapi uvicorn python-multipart
uv add --dev pytest
mkdir -p harness tests && touch harness/__init__.py
```

Add to `pyproject.toml` so tests import `harness` and the root-level `generate.py`:

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
```

All tests in `tests/test_logic.py` share one import block at the top (`json`, `io`, `random`, `pytest`, `Path`, `date`, `Decimal as D`, `PIL.Image`, and the harness modules as they appear).

- [ ] **Step 2: Write the failing tests**

```python
from datetime import date
from decimal import Decimal as D
from harness.normalize import parse_number, find_numbers, find_dates, norm_text, squash

def test_parse_number_both_locales():
    assert parse_number("1.234,56") == D("1234.56")
    assert parse_number("1,234.56") == D("1234.56")
    assert parse_number("1234,56") == D("1234.56")
    assert parse_number("1234.56") == D("1234.56")
    assert parse_number("1.234") == D("1234")       # one sep, 3 digits after → thousands
    assert parse_number("12,5") == D("12.5")        # one sep, 1–2 digits after → decimal
    assert parse_number("€ 1.234,56") == D("1234.56")
    assert parse_number("-12,00") == D("-12.00")
    assert parse_number("abc") is None

def test_find_numbers_in_text():
    assert {D("1234.56"), D("19")} <= find_numbers("Gesamt: 1.234,56 EUR (MwSt. 19 %)")

def test_find_dates_all_forms():
    t = "26.11.2026 1.2.2026 2026-03-04 05/06/2026 7 November 2026 8 Nov 2026 November 9, 2026 10. März 2026"
    assert find_dates(t) == {date(2026,11,26), date(2026,2,1), date(2026,3,4), date(2026,6,5),
                             date(2026,11,7), date(2026,11,8), date(2026,11,9), date(2026,3,10)}

def test_text_normalizers():
    assert norm_text("Musterstr. 1,\nBerlin") == "musterstr. 1 berlin"
    assert squash(" DE 123 456 789 ") == "de123456789"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_logic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.normalize'`

- [ ] **Step 4: Implement `harness/normalize.py`**

`parse_number` rule: strip everything except digits, `.`, `,`, leading `-`. If both `.` and `,` appear, the rightmost one is the decimal separator and the other is removed. If only one kind appears: it's the decimal separator when it occurs exactly once and is followed by 1–2 digits; otherwise it's a thousands separator and is removed. `find_numbers` applies `parse_number` to each regex match of `-?\d[\d.,]*\d|\d`. `find_dates` uses regexes for each form in the test; `DD/MM/YYYY` is day-first; month names cover English full and 3-letter, and German full names (`Januar`…`Dezember`, `März` and `Maerz`); invalid dates are skipped.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_logic.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock harness tests
git commit -m "feat: project setup and locale-aware normalization"
```

---

### Task 2: Supplier invoice profile

**Files:**
- Create: `harness/profiles/__init__.py`, `harness/profiles/supplier_invoice.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: nothing beyond pydantic.
- Produces — every profile module exposes:
  - `SCHEMA: type[BaseModel]` (here `Invoice`)
  - `EXTRACT_PROMPT: str` containing the placeholder `{document}`
  - `GROUNDED_FIELDS: list[str]` = `["invoice_number", "supplier_vat_id", "invoice_date", "total"]`
  - `FUZZY_FIELDS: set[str]` = `{"supplier_name", "supplier_address", "description"}`
  - `LIST_SORT_KEYS: dict[str, str]` = `{"vat": "rate"}`
  - `checks(doc: BaseModel) -> list[str]` — each failure string starts with its check id: `line_total`, `subtotal`, `vat_base`, `vat_amount`, `total`, `due_date`, `vat_id`
- `load_profile(name: str) -> ModuleType` — raises `ValueError` unless `name` matches `^[a-z_]+$` and the module exists
- `list_profiles() -> list[str]`

Schema (field names are binding for everything downstream):

```python
class LineItem(BaseModel):
    description: str; quantity: Decimal; unit_price: Decimal; line_total: Decimal; vat_rate: Decimal
class VatEntry(BaseModel):
    rate: Decimal; base: Decimal; amount: Decimal
class Invoice(BaseModel):
    supplier_name: str; supplier_address: str; supplier_vat_id: str
    invoice_number: str; invoice_date: date; due_date: date | None = None
    currency: str                    # ISO 4217, e.g. "EUR"
    line_items: list[LineItem]; subtotal: Decimal; vat: list[VatEntry]; total: Decimal
```

- [ ] **Step 1: Write the failing tests**

```python
from harness.profiles import load_profile, list_profiles
import pytest

def invoice_dict():
    return {
        "supplier_name": "Muster GmbH", "supplier_address": "Hauptstr. 1, 10115 Berlin",
        "supplier_vat_id": "DE123456789", "invoice_number": "RE-2026-0042",
        "invoice_date": "2026-11-26", "due_date": "2026-12-10", "currency": "EUR",
        "line_items": [
            {"description": "Schrauben", "quantity": "10", "unit_price": "1.50", "line_total": "15.00", "vat_rate": "19"},
            {"description": "Buch", "quantity": "1", "unit_price": "20.00", "line_total": "20.00", "vat_rate": "7"}],
        "subtotal": "35.00",
        "vat": [{"rate": "19", "base": "15.00", "amount": "2.85"}, {"rate": "7", "base": "20.00", "amount": "1.40"}],
        "total": "39.25"}

def valid_invoice():   # shared helper, reused by Tasks 4 and 5 tests
    return load_profile("supplier_invoice").SCHEMA.model_validate(invoice_dict())

def test_valid_invoice_passes_checks():
    assert load_profile("supplier_invoice").checks(valid_invoice()) == []

@pytest.mark.parametrize("field,value,check_id", [
    ("subtotal", "36.00", "subtotal"),
    ("total", "40.00", "total"),
    ("supplier_vat_id", "DE12345", "vat_id"),
    ("due_date", "2026-11-01", "due_date"),
])
def test_broken_invoice_fails_named_check(field, value, check_id):
    P = load_profile("supplier_invoice")
    d = invoice_dict(); d[field] = value
    assert any(f.startswith(check_id) for f in P.checks(P.SCHEMA.model_validate(d)))

def test_line_and_vat_checks():
    P = load_profile("supplier_invoice")
    inv = valid_invoice()
    inv.line_items[0].line_total = D("16.00")
    inv.vat[1].amount = D("1.50")
    fails = P.checks(inv)
    assert any(f.startswith("line_total") for f in fails)
    assert any(f.startswith("vat_amount") for f in fails)

def test_profile_loader_rejects_bad_names():
    assert "supplier_invoice" in list_profiles()
    for bad in ["../etc", "Supplier", "nope"]:
        with pytest.raises(ValueError):
            load_profile(bad)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_logic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.profiles'`

- [ ] **Step 3: Implement the profile and loader**

Checks: `line_total`: qty × unit_price (quantized) vs line_total; `subtotal`: sum(line_totals) vs subtotal; `vat_base`: per rate, sum of line totals at that rate vs that entry's base, plus sum(bases) vs subtotal; `vat_amount`: base × rate / 100 (quantized) vs amount; `total`: subtotal + sum(amounts) vs total; `due_date`: due < invoice date; `vat_id`: after removing spaces, must match `^[A-Z]{2}[A-Z0-9]{2,12}$`, and if it starts with `DE`, `^DE\d{9}$`. Failure text after the id is human-readable with both numbers, e.g. `subtotal: sum of lines 35.00 ≠ subtotal 36.00`. `EXTRACT_PROMPT` tells the model: invoice is German or English; return only fields from the document text; numbers as plain decimals with `.` (`1234.56`); dates as `YYYY-MM-DD`; VAT rates as percent numbers (`19`); `currency` as ISO code; then `{document}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_logic.py -v`
Expected: all passed

- [ ] **Step 5: Commit**

```bash
git add harness/profiles tests/test_logic.py
git commit -m "feat: supplier invoice profile with business checks"
```

---

### Task 3: Synthetic invoice generator

**Files:**
- Create: `generate.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: `load_profile("supplier_invoice").SCHEMA`, `.checks`
- Produces:
  - `make_invoice(rng: random.Random, lang: str) -> dict` — ground truth, `Invoice.model_dump(mode="json")` shape
  - `render(invoice: dict, lang: str, layout: int, rng: random.Random) -> PIL.Image.Image`
  - `degrade(img: Image.Image, rng: random.Random) -> Image.Image`
  - CLI: `uv run python generate.py --n 50 --seed 1 [--out data/synthetic]` writes `inv_0001.{png|pdf}` + `inv_0001.json`

Data rules: `lang="de"` with probability 0.8. German: `Faker("de_DE")`, VAT ID `DE` + 9 digits, rates 19/7 (30% of invoices mix both), labels `Rechnung`, `Rechnungsnummer`, `Rechnungsdatum`, `Fällig am`, `USt-IdNr.`, `Nettobetrag`, `MwSt.`, `Gesamtbetrag`; amounts `1.234,56`; dates `26.11.2026`. English: `Faker("en_GB")` names, EU-pattern VAT ID from a random EU country, single rate, English labels, amounts `1,234.56`, dates `26 Nov 2026`. 1–8 line items; quantities mostly integers 1–20, some with one decimal; unit prices 0.50–500.00; all totals computed with `ROUND_HALF_UP` exactly as the checks do. 3 layouts (layout 0: classic header-left/table/totals-right; 1: header-right with boxed table; 2: compact, no table borders). Font: `ImageFont.load_default(size=…)`; confirm umlauts render. Degradations (each with probability ~0.4): rotation ±2°, Gaussian blur r≤1.2, noise, JPEG quality 40–70 re-encode, contrast 0.7–0.9. 20% of files saved as PDF via `img.save(path, "PDF")`. Same seed → identical output.

- [ ] **Step 1: Write the failing test**

```python
import random
from generate import make_invoice

def test_generated_truth_is_valid_and_consistent():
    P = load_profile("supplier_invoice")
    rng = random.Random(1)
    for lang in ["de", "en"] * 20:
        inv = P.SCHEMA.model_validate(make_invoice(rng, lang))
        assert P.checks(inv) == []

def test_generator_is_seeded():
    assert make_invoice(random.Random(7), "de") == make_invoice(random.Random(7), "de")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_logic.py -k generat -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'generate'`

- [ ] **Step 3: Implement `generate.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_logic.py -v`
Expected: all passed

- [ ] **Step 5: Generate and look**

Run: `uv run python generate.py --n 30 --seed 1`
Expected: 30 image/PDF files + 30 JSON files in `data/synthetic/`. Open 3 (one per layout, at least one German, one English, one PDF) and confirm they're legible, umlauts render, and the totals shown match the JSON.

- [ ] **Step 6: Commit**

```bash
git add generate.py tests/test_logic.py
git commit -m "feat: seeded synthetic invoice generator with ground truth"
```

---

### Task 4: Ollama client, pipeline, `run` CLI

**Files:**
- Create: `harness/ollama.py`, `harness/pipeline.py`, `harness/__main__.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: `normalize.find_numbers/find_dates/squash`, `profiles.load_profile`
- Produces:
  - `ollama.OllamaError(Exception)` — readable message (connection refused, HTTP status + body, model not found)
  - `ollama.generate(model: str, prompt: str, images: list[bytes] | None = None, format: dict | None = None, think: bool | None = None, options: dict | None = None, timeout: float = 600) -> dict` — POST `/api/generate`, `stream: false`, `options` merged over `{"temperature": 0}`, images base64; `think` sent only when not None; returns the full response JSON (`response`, `total_duration`, `load_duration` in ns)
  - `ollama.list_models() -> list[str]` — GET `/api/tags`
  - `pipeline.OCR_MODEL = "deepseek-ocr:latest"`, `pipeline.EXTRACT_MODEL = "qwen3:4b"`, `pipeline.OCR_PROMPT = "<image>\n<|grounding|>Convert the document to markdown."`
  - `@dataclass Result: status: Literal["ok","needs_review"]; data: dict | None; failed_checks: list[str]; trace: dict`
  - `load_pages(path: Path) -> list[bytes]` — PNG bytes per page; PDF rendered via pypdfium2 at 200 DPI; images: `ImageOps.exif_transpose`, convert RGB, downscale so longest side ≤ 2048
  - `strip_grounding(text: str) -> str` — removes `<|ref|>…<|/ref|><|det|>…<|/det|>` spans
  - `ocr_page(image: bytes, trace: dict, use_cache: bool = True) -> str` — cache file `cache/ocr/<sha256(image + model + prompt)>.md`
  - `validate(raw: str, ocr_text: str, profile) -> tuple[dict | None, list[str]]` — `SCHEMA.model_validate_json`; on error `(None, ["schema: <first error>"])`; else `checks()` + grounding failures `grounding:<field>: '<value>' not found in OCR text`; returns `model_dump(mode="json")`
  - `run_pipeline(path: Path, profile: str = "supplier_invoice", use_cache: bool = True) -> Result`
- Trace shape (binding for Tasks 5–7): `{"file", "profile", "mode": "pipeline"|"baseline", "started_at", "pages", "ocr_cache_hits", "calls": [{"stage", "model", "prompt", "response", "seconds", "load_seconds"}], "ocr_text", "attempts", "status", "failed_checks", "timings": {"load", "ocr", "extract", "validate", "model_load"}}`, written to `runs/<YYYYmmdd-HHMMSS>-<stem>.json` with `"trace_path"` added.

Pipeline flow: load_pages → ocr_page each, join pages with `\n\n---\n\n` → extract via `generate(EXTRACT_MODEL, EXTRACT_PROMPT.format(document=ocr_text), format=SCHEMA.model_json_schema(), think=False, options={"num_ctx": 8192})` → validate → if failures: one retry whose prompt appends `"\n\nYour previous answer:\n<raw>\n\nIt failed these checks:\n- <f1>\n- <f2>\nFix them using only the document text."` → validate → `ok` if no failures, else `needs_review`.

- [ ] **Step 1: Write the failing tests**

```python
import json, io
from pathlib import Path
from PIL import Image
from harness import pipeline

def test_strip_grounding():
    t = "<|ref|>title<|/ref|><|det|>[[1,2,3,4]]<|/det|>\n# Rechnung\n<|ref|>text<|/ref|><|det|>[[5,6,7,8]]<|/det|>\nRE-1"
    assert pipeline.strip_grounding(t).split() == ["#", "Rechnung", "RE-1"]

def test_load_pages_upright_and_downscaled(tmp_path):
    img = Image.new("RGB", (4000, 3000), "white")
    exif = img.getexif(); exif[0x0112] = 6          # rotate 90° on display
    img.save(tmp_path / "photo.jpg", exif=exif)
    [png] = pipeline.load_pages(tmp_path / "photo.jpg")
    out = Image.open(io.BytesIO(png))
    assert out.size == (1536, 2048)                 # portrait, longest side 2048

def test_load_pages_multipage_pdf(tmp_path):
    pages = [Image.new("RGB", (800, 1000), "white") for _ in range(2)]
    pages[0].save(tmp_path / "two.pdf", "PDF", save_all=True, append_images=pages[1:])
    assert len(pipeline.load_pages(tmp_path / "two.pdf")) == 2

OCR = "Rechnung RE-2026-0042 USt-IdNr. DE123456789 Datum 26.11.2026 Gesamt 39,25"

def test_validate_rejects_junk():
    P = load_profile("supplier_invoice")
    for raw in ["not json", '{"supplier_name": null}', "Here is the JSON: {}"]:
        data, fails = pipeline.validate(raw, OCR, P)
        assert data is None and fails[0].startswith("schema:")

def test_validate_grounding():
    P = load_profile("supplier_invoice")
    good = valid_invoice().model_dump_json()
    assert pipeline.validate(good, OCR, P)[1] == []
    bad = valid_invoice().model_copy(update={"invoice_number": "RE-2026-0043"}).model_dump_json()
    assert any(f.startswith("grounding:invoice_number") for f in pipeline.validate(bad, OCR, P)[1])

def fake_generate(responses):
    calls = []
    def gen(model, prompt, **kw):
        calls.append(prompt)
        r = responses.pop(0) if model == pipeline.EXTRACT_MODEL else OCR
        return {"response": r, "total_duration": 1e9, "load_duration": 0}
    return gen, calls

def test_retry_then_ok(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "a.png")
    gen, calls = fake_generate(["not json", valid_invoice().model_dump_json()])
    monkeypatch.setattr(pipeline.ollama, "generate", gen)
    monkeypatch.chdir(tmp_path)
    r = pipeline.run_pipeline(tmp_path / "a.png", use_cache=False)
    assert r.status == "ok" and r.trace["attempts"] == 2
    assert "It failed these checks" in calls[-1]
    assert Path(r.trace["trace_path"]).exists()

def test_two_failures_need_review(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "a.png")
    gen, _ = fake_generate(["not json", "still not json"])
    monkeypatch.setattr(pipeline.ollama, "generate", gen)
    monkeypatch.chdir(tmp_path)
    r = pipeline.run_pipeline(tmp_path / "a.png", use_cache=False)
    assert r.status == "needs_review" and r.failed_checks[0].startswith("schema:")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_logic.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError` for `harness.pipeline`

- [ ] **Step 3: Implement `harness/ollama.py` and `harness/pipeline.py`**

`pipeline.py` does `from harness import ollama` and calls `ollama.generate(...)` (the tests monkeypatch `pipeline.ollama.generate`). `runs/` and `cache/` paths are relative to the current working directory (the tests rely on `chdir`). Grounding by value type: `date` → in `find_dates(ocr_text)`; `Decimal` → in `find_numbers(ocr_text)`; `str` → `squash(value) in squash(ocr_text)`; `None` skipped. Each stage function is short and its docstring names the principle it shows (e.g. "constrained decoding", "validate model output with code").

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_logic.py -v`
Expected: all passed

- [ ] **Step 5: Add `run` to `harness/__main__.py`**

argparse subcommand `run <file> [--profile supplier_invoice] [--no-cache]`: prints `{"status", "data", "failed_checks", "trace_path"}` as indented JSON. On `OllamaError`, prints `error: <message>` to stderr and exits 1.

- [ ] **Step 6: Real run against Ollama**

```bash
ollama pull qwen3:4b
uv run python -m harness run data/synthetic/inv_0001.png
```

Expected: JSON with `status` `ok` or `needs_review`, a trace file in `runs/`. Open the trace and read the OCR text and both prompts. If Ollama rejects the schema in `format` (pydantic's `Decimal` emits `anyOf` number/string), post-process the schema so Decimal fields are `{"type": "number"}` — and add a test for that function. If the grounding prompt yields poor text, try `"<image>\nFree OCR."` and keep whichever reads tables better; note the choice in a comment. Then stop Ollama (`brew services stop ollama` or quit the app) and confirm `run` prints a readable `error:` line.

- [ ] **Step 7: Commit**

```bash
git add harness tests
git commit -m "feat: two-stage pipeline with validation, retry, tracing and OCR cache"
```

---

### Task 5: Baseline + evaluation + `eval` CLI

**Files:**
- Modify: `harness/pipeline.py` (add `run_baseline`), `harness/__main__.py` (add `eval`)
- Create: `harness/evaluate.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: `run_pipeline`, `validate`, `ocr_page`, `load_pages`, `Result`, trace shape from Task 4; profile `FUZZY_FIELDS`, `LIST_SORT_KEYS`
- Produces:
  - `run_baseline(path: Path, profile: str = "supplier_invoice") -> Result` — one `generate(OCR_MODEL, "<image>\nExtract this invoice as JSON matching this schema:\n<schema json>", images=[page 1])`; OCR text for grounding comes from `ocr_page` (cached); same `validate`, no retry; trace `mode: "baseline"`
  - `score(pred: dict | None, truth: dict, profile) -> dict[str, bool]` — keys are paths like `line_items[0].quantity`
  - `@dataclass DocResult: name: str; status: str; correct: dict[str, bool]; trace: dict` with property `all_correct`
  - `evaluate(dataset: Path, runner: Callable[[Path, str], Result], profile: str, limit: int | None = None) -> list[DocResult]` — dataset = files `<name>.{png,jpg,jpeg,pdf}` with sibling `<name>.json`
  - `summarize(docs: list[DocResult]) -> dict` with keys `n, doc_accuracy, flag_rate, silent_error_rate, catch_rate (None if no wrong docs), field_accuracy (path with [i]→[] : rate), sec_per_page {ocr, extract, total}, model_load_seconds`
  - `render_report(summaries: dict[str, dict]) -> str` — markdown, one column per mode (`pipeline`, `baseline`), silent error rate as the first row

Scoring rules: flatten both dicts to paths; sort lists named in `LIST_SORT_KEYS` by `Decimal(item[key])` first; if a list's length differs between pred and truth, every truth path under it is `False`; leaf in `FUZZY_FIELDS` → `difflib.SequenceMatcher(None, norm_text(a), norm_text(b)).ratio() >= 0.9`; otherwise equal if both parse with `Decimal()` and are equal, else `norm_text(a) == norm_text(b)`; `pred is None` → all `False`. `sec_per_page.ocr` divides OCR time by uncached pages only (`pages - ocr_cache_hits`; skip if 0); `total` excludes `model_load`.

- [ ] **Step 1: Write the failing tests**

```python
from harness.evaluate import score, summarize, DocResult

def test_score_rules():
    P = load_profile("supplier_invoice")
    truth = valid_invoice().model_dump(mode="json")
    pred = json.loads(json.dumps(truth))
    pred["supplier_address"] = "Hauptstr. 1\n10115 Berlin"     # fuzzy ok
    pred["vat"].reverse()                                       # matched by rate
    pred["total"] = "39.26"
    s = score(pred, truth, P)
    assert s["supplier_address"] and s["vat[0].amount"] and not s["total"]
    pred["line_items"].pop()
    s = score(pred, truth, P)
    assert not any(v for k, v in s.items() if k.startswith("line_items"))
    assert not any(score(None, truth, P).values())

def test_summarize_rates():
    t = {"pages": 1, "ocr_cache_hits": 0, "timings": {"load": 0, "ocr": 2, "extract": 1, "validate": 0, "model_load": 0}}
    docs = [DocResult("a", "ok", {"x": True}, t), DocResult("b", "ok", {"x": False}, t),
            DocResult("c", "needs_review", {"x": False}, t), DocResult("d", "needs_review", {"x": True}, t)]
    s = summarize(docs)
    assert (s["doc_accuracy"], s["flag_rate"], s["silent_error_rate"], s["catch_rate"]) == (0.5, 0.5, 0.25, 0.5)
    assert s["sec_per_page"]["ocr"] == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_logic.py -k "score or summarize" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.evaluate'`

- [ ] **Step 3: Implement `harness/evaluate.py` and `run_baseline`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest -v`
Expected: all passed

- [ ] **Step 5: Add `eval` to `harness/__main__.py`**

`eval <dataset_dir> [--profile supplier_invoice] [--baseline] [--limit N]`: runs all pipeline docs, then (with `--baseline`) all baseline docs; prints the markdown report and writes it to `reports/<YYYYmmdd-HHMMSS>.md`. Prints progress `[3/30] inv_0003.png ok` per document.

- [ ] **Step 6: Real eval**

Run: `uv run python -m harness eval data/synthetic --baseline --limit 10`
Expected: a report with both columns and the silent error rate as first row. Sanity-check one silent error by opening its trace.

- [ ] **Step 7: Commit**

```bash
git add harness tests
git commit -m "feat: evaluation with baseline comparison and markdown report"
```

---

### Task 6: API server + `serve` CLI

**Files:**
- Create: `harness/server.py`
- Modify: `harness/__main__.py` (add `serve`)
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `run_pipeline`, `Result`, `OllamaError`, `list_models`, `load_profile`, `list_profiles`, `OCR_MODEL`, `EXTRACT_MODEL`
- Produces: `create_app(run: Callable[[Path, str], Result] = run_pipeline) -> FastAPI`
  - `GET /health` → `{"ollama": bool, "models": {"deepseek-ocr:latest": bool, "qwen3:4b": bool}, "profiles": [...]}` (never raises; Ollama down → `ollama: false`)
  - `GET /profiles` → `["supplier_invoice"]`
  - `POST /extract` multipart `file`, form `profile` (default `supplier_invoice`) → `{"status", "data", "failed_checks", "trace"}`
  - Errors: 401 bad/missing key (when `HARNESS_API_KEY` set); 400 unknown profile; 413 > 20 MB; 415 not PNG (`\x89PNG`) / JPG (`\xff\xd8\xff`) / PDF (`%PDF-`); 422 file can't be read (PIL/pypdfium2 error) with message; 502 `OllamaError` with message
  - Upload saved to a temp file with the suffix matching the detected type, deleted afterwards. Runs under a module-level `threading.Lock`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from fastapi.testclient import TestClient
from harness.server import create_app
from harness.pipeline import Result
from harness.ollama import OllamaError

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100

def ok_runner(path, profile):
    return Result("ok", {"total": "1.00"}, [], {"file": path.name})

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("HARNESS_API_KEY", "k")
    return TestClient(create_app(ok_runner), headers={"X-API-Key": "k"})

def test_auth_required(client):
    assert client.get("/profiles", headers={"X-API-Key": "wrong"}).status_code == 401

def test_extract_ok(client):
    r = client.post("/extract", files={"file": ("a.png", PNG)})
    assert r.status_code == 200 and r.json()["status"] == "ok" and "trace" in r.json()

@pytest.mark.parametrize("name,body,code", [
    ("a.pdf", b"MZ\x90\x00 fake exe", 415),
    ("a.png", PNG + b"0" * (20 * 1024 * 1024), 413),
])
def test_upload_rejected(client, name, body, code):
    assert client.post("/extract", files={"file": (name, body)}).status_code == code

def test_unknown_profile(client):
    assert client.post("/extract", files={"file": ("a.png", PNG)}, data={"profile": "nope"}).status_code == 400

def test_corrupt_pdf_is_422(monkeypatch):
    monkeypatch.delenv("HARNESS_API_KEY", raising=False)
    from harness.pipeline import run_pipeline
    c = TestClient(create_app(run_pipeline))
    r = c.post("/extract", files={"file": ("a.pdf", b"%PDF-1.4 truncated")})
    assert r.status_code == 422 and r.json()["detail"]

def test_ollama_down_is_502(monkeypatch):
    monkeypatch.delenv("HARNESS_API_KEY", raising=False)
    def down(path, profile): raise OllamaError("cannot reach Ollama at http://localhost:11434")
    r = TestClient(create_app(down)).post("/extract", files={"file": ("a.png", PNG)})
    assert r.status_code == 502 and "Ollama" in r.json()["detail"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.server'`

- [ ] **Step 3: Implement `harness/server.py`**

Read the key from the environment inside `create_app` (tests set it per test). Read the upload in chunks and stop at 20 MB + 1 byte.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest -v`
Expected: all passed

- [ ] **Step 5: Add `serve` and try it with curl**

`serve [--host 127.0.0.1] [--port 8000]` → `uvicorn.run(create_app(), host=..., port=...)`.

```bash
uv run python -m harness serve &
curl -s localhost:8000/health
curl -s -F file=@data/synthetic/inv_0002.png localhost:8000/extract | head -c 400
```

Expected: health JSON with both models `true`; extract JSON with `status`.

- [ ] **Step 6: Commit**

```bash
git add harness tests/test_api.py
git commit -m "feat: FastAPI server with auth, upload checks and health"
```

---

### Task 7: Electron desktop app + README

**Files:**
- Create: `app/package.json`, `app/main.js`, `app/preload.js`, `app/index.html`, `app/renderer.js`, `app/style.css`, `README.md`

**Interfaces:**
- Consumes: HTTP API from Task 6; trace shape from Task 4
- Produces (preload → `window.api`):
  - `getSettings(): Promise<{serverUrl: string, apiKey: string}>` — default `{"serverUrl": "http://127.0.0.1:8000", "apiKey": ""}`, stored in `<userData>/settings.json`
  - `saveSettings(s): Promise<void>`
  - `pickFile(): Promise<string | null>` — native open dialog, filters png/jpg/jpeg/pdf
  - `health(): Promise<{ok: boolean, body?: object, error?: string}>`
  - `profiles(): Promise<string[]>`
  - `extract(filePath: string, profile: string): Promise<{ok: boolean, body?: object, error?: string}>` — main process reads the file and POSTs `FormData` with Node's `fetch`, adding `X-API-Key`; non-2xx → `{ok: false, error: "<status>: <detail>"}`; network error → `{ok: false, error: "Cannot reach server at <url>"}`

Window: `webPreferences: {preload, contextIsolation: true, nodeIntegration: false, plugins: true}` (plugins for the PDF preview). Page layout as in the spec: top bar (server status light from `/health`, polled every 10 s; settings button opens an inline form), profile dropdown, Choose file, Run, status badge; left pane preview (`<img>` for images, `<embed type="application/pdf">` for PDFs, via `file://` path); right pane: fields table, line items table, VAT table, checks list (✓/✗ with messages), collapsible `<details>` for OCR text and for each trace call (stage, model, seconds, prompt, raw response). Run button disabled + spinner while a request is in flight. Every error shows in a visible message area.

- [ ] **Step 1: Scaffold**

```bash
cd app && npm init -y && npm install --save-dev electron
```

Set `"main": "main.js"` and `"scripts": {"start": "electron ."}` in `package.json`.

- [ ] **Step 2: Implement `main.js`, `preload.js`, `index.html`, `renderer.js`, `style.css`**

- [ ] **Step 3: Check by hand**

With `uv run python -m harness serve` running: `cd app && npm start`. Verify:
1. Status light green; profile dropdown shows `supplier_invoice`.
2. Choose a German PNG → preview shows → Run → spinner → fields, checks, OCR text, trace appear.
3. Choose a PDF → preview renders → Run works.
4. Stop the server → status turns red; Run shows "Cannot reach server at http://127.0.0.1:8000".
5. Restart server with `HARNESS_API_KEY=k` → Run shows a 401 message → enter `k` in settings → Run works; settings persist after restarting the app.

- [ ] **Step 4: Write `README.md`**

Setup and run commands (from the spec's CLI section, plus `ollama pull qwen3:4b`), then a table mapping each principle from the spec's "Principles made visible" list to the file/function where it lives. Link the spec.

- [ ] **Step 5: Full test run**

Run: `uv run pytest -v`
Expected: all passed

- [ ] **Step 6: Commit**

```bash
git add app/package.json app/package-lock.json app/*.js app/*.html app/*.css README.md
git commit -m "feat: Electron desktop app and README"
```
