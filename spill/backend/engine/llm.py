"""The only place that talks to Ollama."""

import json

import httpx

from engine import constants as C


def _body(messages, model, stream, options):
    return {
        "model": model or C.MODEL,
        "messages": messages,
        "stream": stream,
        "think": False,
        "keep_alive": "30m",
        "options": {"num_ctx": 8192, "temperature": C.TEMPERATURE, **(options or {})},
    }


def chat(messages: list[dict], *, model: str | None = None, format: dict | None = None,
         options: dict | None = None) -> str:
    body = _body(messages, model, False, options)
    if format:
        body["format"] = format
    r = httpx.post(f"{C.OLLAMA_URL}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"]


async def stream(messages: list[dict], *, model: str | None = None):
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", f"{C.OLLAMA_URL}/api/chat", json=_body(messages, model, True, {"num_predict": C.MAX_REPLY_TOKENS})) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Ollama returned {r.status_code}: {(await r.aread()).decode()[:200]}")
            async for line in r.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(data["error"])
                if piece := data.get("message", {}).get("content"):
                    yield piece


def embed(texts: list[str]) -> list[list[float]]:
    r = httpx.post(f"{C.OLLAMA_URL}/api/embed", json={"model": C.EMBED_MODEL, "input": texts}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]
