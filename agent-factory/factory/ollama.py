"""Minimal Ollama HTTP client (stdlib only, so every request and response is visible).

Copied from ../ocr-harness/harness/ollama.py, with generate() replaced by chat() for multi-turn agent histories.

API reference: https://github.com/ollama/ollama/blob/main/docs/api.md
"""
import json
import os
import urllib.error
import urllib.request


class OllamaError(Exception):
    """Ollama unreachable, model missing, or request rejected. Message is human-readable."""


def base_url() -> str:
    return os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def _request(path: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base_url() + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        raise OllamaError(f"Ollama returned {e.code} for {path}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise OllamaError(f"cannot reach Ollama at {base_url()}: {getattr(e, 'reason', e)}") from e


def list_models() -> list[str]:
    return [m["name"] for m in _request("/api/tags", timeout=5)["models"]]


def chat(model: str, messages: list[dict], format: dict | None = None, think: bool | None = None,
         options: dict | None = None, timeout: float = 600) -> dict:
    """POST /api/chat (non-streaming). Returns the full response: message.content, prompt_eval_count, eval_count."""
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": 0, **(options or {})}}
    if format is not None:
        body["format"] = format      # JSON schema → constrained decoding
    if think is not None:
        body["think"] = think
    return _request("/api/chat", body, timeout)
