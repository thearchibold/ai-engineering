import pytest
from fastapi.testclient import TestClient

from harness.ollama import OllamaError
from harness.pipeline import Result, run_pipeline
from harness.server import create_app

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


def ok_runner(path, profile, ocr_model):
    return Result("ok", {"total": "1.00"}, [], {"file": path.name, "ocr_model": ocr_model})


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


def test_ocr_model_selection(client):
    r = client.post("/extract", files={"file": ("a.png", PNG)}, data={"ocr_model": "glm-ocr:latest"})
    assert r.json()["trace"]["ocr_model"] == "glm-ocr:latest"
    assert client.post("/extract", files={"file": ("a.png", PNG)}, data={"ocr_model": "nope"}).status_code == 400


def test_corrupt_pdf_is_422(monkeypatch):
    monkeypatch.delenv("HARNESS_API_KEY", raising=False)
    c = TestClient(create_app(run_pipeline))
    r = c.post("/extract", files={"file": ("a.pdf", b"%PDF-1.4 truncated")})
    assert r.status_code == 422 and r.json()["detail"]


def test_ollama_down_is_502(monkeypatch):
    monkeypatch.delenv("HARNESS_API_KEY", raising=False)

    def down(path, profile, ocr_model):
        raise OllamaError("cannot reach Ollama at http://localhost:11434")
    r = TestClient(create_app(down)).post("/extract", files={"file": ("a.png", PNG)})
    assert r.status_code == 502 and "Ollama" in r.json()["detail"]


def test_health_reports_ollama_down(monkeypatch):
    monkeypatch.delenv("HARNESS_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:9")
    body = TestClient(create_app(ok_runner)).get("/health").json()
    assert body["ollama"] is False and "supplier_invoice" in body["profiles"]
    assert "glm-ocr:latest" in body["ocr_models"]
