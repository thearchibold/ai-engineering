# OCR Harness

A study project: a custom harness around local models that turns supplier invoices
(PNG/JPG/PDF, German or English) into validated JSON, or flags them for review.

- **Pipeline:** DeepSeek-OCR or GLM-OCR (selectable) → `qwen3:4b` (schema-constrained) → code checks → one retry → `ok` / `needs_review`
- **Evaluation** against synthetic invoices with known answers, compared to a one-step baseline
- **API server** (FastAPI) and an **Electron desktop app** on top of the same pipeline

Design: [docs/superpowers/specs/2026-11-26-ocr-harness-design.md](docs/superpowers/specs/2026-11-26-ocr-harness-design.md)

## Setup

Requires [Ollama](https://ollama.com), [uv](https://docs.astral.sh/uv/) and Node.

```bash
ollama pull deepseek-ocr
ollama pull glm-ocr          # optional second OCR model
ollama pull qwen3:4b
uv sync
cd app && npm install
```

## Use

```bash
uv run python generate.py --n 30 --seed 1                 # synthetic invoices + answers → data/synthetic/
uv run python -m harness run data/synthetic/inv_0001.png  # one invoice; trace → runs/
uv run python -m harness eval data/synthetic --baseline --limit 10   # report → reports/
uv run python -m harness eval data/synthetic --ocr-model glm-ocr:latest  # same, with GLM-OCR
uv run python -m harness serve                            # API on http://127.0.0.1:8000
cd app && npm start                                       # desktop app (server must be running)
uv run pytest                                             # tests (no Ollama needed)
```

Set `HARNESS_API_KEY` before `serve` to require an `X-API-Key` header (enter the same key
in the app's settings). Set `OLLAMA_URL` if Ollama isn't on `localhost:11434`.

## Harness principles, and where they live

| Principle | Where |
|---|---|
| Staged pipeline with explicit contracts between stages | [harness/pipeline.py](harness/pipeline.py) `run_pipeline`; the `Invoice` model in [harness/profiles/supplier_invoice.py](harness/profiles/supplier_invoice.py) is the output contract |
| Normalize input before the model sees it (EXIF rotation, size, PDF → pages) | `load_pages` in [harness/pipeline.py](harness/pipeline.py) |
| Compensate for model quirks with measurement, not hope (two OCR passes) | `OCR_MODELS`, `ocr_page` in [harness/pipeline.py](harness/pipeline.py) |
| Constrained decoding (schema-forced output) | `extract` in [harness/pipeline.py](harness/pipeline.py), Ollama `format` |
| Deterministic validation of model output | `validate` in [harness/pipeline.py](harness/pipeline.py); `checks` in the profile |
| Grounding: key values must appear in the source text | `grounding` in [harness/pipeline.py](harness/pipeline.py) |
| Retry with error feedback | the loop in `run_pipeline`, retry prompt in `extract` |
| Escalate to a human instead of guessing | `_finish` → `needs_review` |
| Trace every call | `_call` and `_finish` in [harness/pipeline.py](harness/pipeline.py) → `runs/*.json` |
| Cache the expensive stage | `_ocr_pass` in [harness/pipeline.py](harness/pipeline.py) → `cache/ocr/` |
| Measure against ground truth and a baseline; silent errors are the headline | [harness/evaluate.py](harness/evaluate.py), `run_baseline` |
| Reusable harness vs per-client profile | [harness/profiles/](harness/profiles/) — new client = new module |
| One pipeline behind several front ends | CLI [harness/\_\_main\_\_.py](harness/__main__.py), API [harness/server.py](harness/server.py), app [app/](app/) |
| Validate input at the trust boundary | upload size/type checks in [harness/server.py](harness/server.py); profile-name check in [harness/profiles/\_\_init\_\_.py](harness/profiles/__init__.py); file picked via dialog only in [app/main.js](app/main.js) |
| Treat model output as untrusted in the UI | `textContent` only in [app/renderer.js](app/renderer.js) |

## Known limits

- Synthetic invoices are cleaner than real ones: scores are optimistic until real invoices
  (with hand-written `.json` answers) go through `eval`.
- One invoice at a time on the server (global lock). A shared multi-client server needs a job queue.
- Not deployed or packaged yet: EC2 deployment and an app installer are later steps.
