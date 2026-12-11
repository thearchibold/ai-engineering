"""The agent over HTTP, for every tenant at once.

    uv run python server.py              # http://localhost:8000/<tenant>

    GET  /<tenant>         a chat page for that tenant's customers (chat.html)
    POST /<tenant>/chat    {"message": "..."}, header X-Customer: <customer id>
                           -> {"reply": "...", "customer": "<id>"}
    GET  /widget.js        a chat bubble for any website (see widget.js for the one-line embed)
    GET  /health           "ok"

The customer id is random and made by the client (chat.html keeps it in localStorage), so
a customer can't guess their way into another customer's memory. Without one, the server
makes one up and returns it. It travels in a header so the load balancer can see it:
with several agents running (docker-compose.yml), Caddy sends every request of one
customer to the same agent, the one holding their conversation.
"""

import asyncio
import json
import os
import secrets
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import ID, Chat, is_tenant, warm_up

PORT = int(os.environ.get("PORT", "8000"))
# Each open conversation is one Claude Code CLI process (~100-200 MB). Past this many, the
# least recently used one is closed; its customer's memory stays in Redis.
# ponytail: closing a conversation mid-answer fails that answer; size the cap so the oldest
# conversation is idle, or add an idle timeout instead.
MAX_CONVERSATIONS = int(os.environ.get("MAX_CONVERSATIONS", "20"))
MAX_MESSAGE = 2000  # characters
PAGE = (Path(__file__).parent / "chat.html").read_bytes()
WIDGET = (Path(__file__).parent / "widget.js").read_bytes()
# Websites allowed to embed the widget, e.g. "https://example.com,https://www.example.com".
# "*" lets any site call it: fine locally, but then any site can use your model.
# ponytail: one list for every tenant; per-tenant origins when tenants bring their own sites.
ORIGINS = {o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()}

loop = asyncio.new_event_loop()  # every Chat lives on this one loop, in its own thread
conversations: OrderedDict[tuple[str, str], Chat] = OrderedDict()
opening = asyncio.Lock()


async def reply(tenant: str, customer: str, message: str) -> str:
    key = (tenant, customer)
    async with opening:  # two first messages at once must not open two conversations
        if key not in conversations:
            conversations[key] = await Chat(tenant, customer).__aenter__()
            while len(conversations) > MAX_CONVERSATIONS:
                _, oldest = conversations.popitem(last=False)
                loop.create_task(oldest.__aexit__(None, None, None))
        conversations.move_to_end(key)
        chat = conversations[key]
    return await chat.ask(message)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        origin = self.headers.get("Origin")
        if origin and ("*" in ORIGINS or origin in ORIGINS):  # the widget runs on another site
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Customer")
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict):
        self._send(status, json.dumps(data).encode())

    def do_OPTIONS(self):  # the browser asks before the widget's cross-site POST
        self._send(204, b"", "text/plain")

    def do_GET(self):
        tenant = self.path.strip("/").split("?")[0]
        if tenant == "health":
            self._send(200, b"ok", "text/plain")
        elif tenant == "widget.js":
            self._send(200, WIDGET, "text/javascript; charset=utf-8")
        elif is_tenant(tenant):
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._json(404, {"error": "unknown tenant"})

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        if len(parts) != 2 or parts[1] != "chat" or not is_tenant(parts[0]):
            return self._json(404, {"error": "unknown tenant"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= 16_384:
            return self._json(413, {"error": "request too large or empty"})
        try:
            body = json.loads(self.rfile.read(length))
            message = body["message"].strip()
            customer = self.headers.get("X-Customer") or body.get("customer") or secrets.token_urlsafe(16)
            assert isinstance(customer, str) and ID.fullmatch(customer) and 0 < len(message) <= MAX_MESSAGE
        except (ValueError, KeyError, AttributeError, TypeError, AssertionError):
            return self._json(400, {"error": f"send {{\"message\": \"...\"}} (up to {MAX_MESSAGE} characters) and"
                                             " optionally an X-Customer header (letters, digits, - and _)"})
        try:
            answer = asyncio.run_coroutine_threadsafe(reply(parts[0], customer, message), loop).result(timeout=600)
        except Exception as e:  # the model or a service failed: the customer gets a clean error
            print(f"error {parts[0]}/{customer}: {e!r}", file=sys.stderr)
            return self._json(502, {"error": "the assistant is unavailable, please try again", "customer": customer})
        self._json(200, {"reply": answer, "customer": customer})


if __name__ == "__main__":
    threading.Thread(target=loop.run_forever, daemon=True).start()
    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Serving on http://0.0.0.0:{PORT}/<tenant>", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
