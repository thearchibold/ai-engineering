"""HTTP API around the pipeline. Adds no harness logic: auth, upload checks, error mapping.

    uv run python -m harness serve [--host 127.0.0.1] [--port 8000]

Set HARNESS_API_KEY to require an X-API-Key header (always set it outside local development).
"""
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, Form, Header, HTTPException, UploadFile

from harness import ollama
from harness.ollama import OllamaError
from harness.pipeline import DEFAULT_OCR_MODEL, EXTRACT_MODEL, OCR_MODELS, Result, run_pipeline
from harness.profiles import list_profiles

MAX_BYTES = 20 * 1024 * 1024
MAGIC = {b"\x89PNG": ".png", b"\xff\xd8\xff": ".jpg", b"%PDF-": ".pdf"}   # trust content, not the filename

# ponytail: one global lock = one invoice at a time (one GPU). Upgrade path: a job queue
# with async jobs + polling, needed once several clients share a server.
_lock = threading.Lock()


def create_app(run: Callable[..., Result] = run_pipeline) -> FastAPI:
    api_key = os.environ.get("HARNESS_API_KEY")

    def check_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and x_api_key != api_key:
            raise HTTPException(401, "invalid or missing API key")

    app = FastAPI(title="OCR Harness", dependencies=[Depends(check_key)])

    @app.get("/health")
    def health() -> dict:
        try:
            models, up = ollama.list_models(), True
        except OllamaError:
            models, up = [], False
        return {"ollama": up, "models": {m: m in models for m in (*OCR_MODELS, EXTRACT_MODEL)},
                "ocr_models": list(OCR_MODELS), "profiles": list_profiles()}

    @app.get("/profiles")
    def profiles() -> list[str]:
        return list_profiles()

    @app.post("/extract")
    def extract(file: UploadFile, profile: str = Form("supplier_invoice"),
                ocr_model: str = Form(DEFAULT_OCR_MODEL)) -> dict:
        if profile not in list_profiles():
            raise HTTPException(400, f"unknown profile: {profile}")
        if ocr_model not in OCR_MODELS:
            raise HTTPException(400, f"unknown OCR model: {ocr_model}")
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file larger than 20 MB")
        suffix = next((s for magic, s in MAGIC.items() if data.startswith(magic)), None)
        if suffix is None:
            raise HTTPException(415, "only PNG, JPG or PDF files are accepted")

        stem = re.sub(r"[^\w.-]", "_", Path(file.filename or "upload").stem)[:60] or "upload"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{stem}{suffix}"
            path.write_bytes(data)
            try:
                with _lock:
                    r = run(path, profile, ocr_model=ocr_model)
            except ValueError as e:      # unreadable file (see pipeline.load_pages)
                raise HTTPException(422, str(e)) from e
            except OllamaError as e:
                raise HTTPException(502, str(e)) from e
        return {"status": r.status, "data": r.data, "failed_checks": r.failed_checks, "trace": r.trace}

    return app
