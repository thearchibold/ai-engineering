"""The factory's only window to the outside world: web search and page reading.

Fetching is a trust boundary: the model chooses the URLs, so a URL must not reach this
machine, the home network or a cloud metadata address — checked on every redirect hop.
Searches and pages are cached so evals can replay the same web.
"""
import hashlib
import ipaddress
import json
import socket
import urllib.request
import warnings
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

# urllib3 (pulled in by trafilatura) warns on import about optional SOCKS support.
warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
import trafilatura  # noqa: E402
from ddgs import DDGS  # noqa: E402

TIMEOUT = 15
MAX_BYTES = 2_000_000
TEXT_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
USER_AGENT = "Mozilla/5.0 (compatible; agent-factory study project)"


class WebError(Exception):
    """Search or fetch failed. Shown to the agent as a tool error, never a crash."""


def is_public_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return False
        addrs = {info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or None)}
        return bool(addrs) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs)
    except (OSError, ValueError):
        return False


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_public_url(newurl):
            raise WebError(f"refused redirect to non-public address: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_text(url: str) -> str:
    """Fetch a public page and return its main text."""
    # ponytail: the host is resolved for the check and again by urllib (DNS rebinding
    # window). Upgrade: connect to the checked IP directly.
    if not is_public_url(url):
        raise WebError(f"refused: {url} is not a public http(s) address")
    opener = urllib.request.build_opener(_SafeRedirect)
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=TIMEOUT) as resp:
            ctype = resp.headers.get_content_type()
            if ctype not in TEXT_TYPES:
                raise WebError(f"{url}: unsupported content type {ctype}")
            body = resp.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise WebError(f"{url}: page larger than {MAX_BYTES} bytes")
            html = body.decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
        text = html if ctype == "text/plain" else trafilatura.extract(html)
    except WebError:
        raise
    except Exception as e:      # the real web breaks in many ways (bad charsets, cut-off bodies…)
        raise WebError(f"cannot fetch {url}: {getattr(e, 'reason', e)}") from e
    if not text or not text.strip():
        raise WebError(f"{url}: no readable text on the page")
    return text


def search(query: str, n: int = 5) -> list[dict]:
    try:
        hits = DDGS().text(query, max_results=n)
    except Exception as e:      # ddgs raises its own types for rate limits and timeouts
        raise WebError(f"search failed: {e}") from e
    return [{"title": h.get("title", ""), "url": h.get("href", ""), "snippet": h.get("body", "")} for h in hits]


class Web:
    """search/read with a cache. live: always fetch, then cache. replay: cache first."""

    def __init__(self, cache_dir: Path = Path("cache/web"), mode: Literal["live", "replay"] = "live"):
        self.cache_dir, self.mode = cache_dir, mode

    def _cached(self, kind: str, key: str, fetch):
        path = self.cache_dir / f"{hashlib.sha256(f'{kind}:{key}'.encode()).hexdigest()}.json"
        if self.mode == "replay" and path.exists():
            return json.loads(path.read_text())
        value = fetch()                 # WebError propagates; errors are never cached
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False))
        return value

    def search(self, query: str) -> list[dict]:
        return self._cached("search", query, lambda: search(query))

    def read(self, url: str) -> str:
        return self._cached("read", url, lambda: fetch_text(url))
