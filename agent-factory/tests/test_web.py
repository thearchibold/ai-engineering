import http.client

import pytest

from factory import web
from factory.web import Web, WebError, is_public_url


@pytest.mark.parametrize("url", [
    "http://localhost:11434/api/tags", "http://127.0.0.1/", "http://192.168.1.1/",
    "http://10.0.0.5/", "http://169.254.169.254/latest/meta-data/", "http://[::1]/",
    "file:///etc/passwd", "ftp://93.184.215.14/", "http:///nohost",
])
def test_non_public_urls_rejected(url):
    assert not is_public_url(url)


def test_public_ip_literal_accepted():
    assert is_public_url("https://93.184.215.14/")      # IP literal: no DNS needed


def test_fetch_refuses_private_without_network():
    with pytest.raises(WebError):
        web.fetch_text("http://127.0.0.1:11434/")


def test_redirect_to_private_refused():
    handler = web._SafeRedirect()
    with pytest.raises(WebError):
        handler.redirect_request(None, None, 302, "Found", {}, "http://169.254.169.254/")


def test_replay_uses_cache_and_live_refreshes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(web, "fetch_text", lambda url: calls.append(url) or f"text {len(calls)}")
    assert Web(tmp_path, "live").read("https://example.org") == "text 1"
    assert Web(tmp_path, "replay").read("https://example.org") == "text 1"   # from cache
    assert Web(tmp_path, "live").read("https://example.org") == "text 2"     # live re-fetches
    assert len(calls) == 2


def test_errors_not_cached(tmp_path, monkeypatch):
    def boom(q, n=5):
        raise WebError("rate limited")
    monkeypatch.setattr(web, "search", boom)
    with pytest.raises(WebError):
        Web(tmp_path, "replay").search("q")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("exc", [LookupError("unknown encoding: x-nope"),
                                 http.client.IncompleteRead(b"partial"),
                                 http.client.BadStatusLine("garbage")])
def test_any_fetch_failure_is_web_error(monkeypatch, exc):
    # Real pages break in many ways; every one must become a tool error, never a crash.
    class Opener:
        def open(self, req, timeout):
            raise exc
    monkeypatch.setattr(web, "is_public_url", lambda url: True)
    monkeypatch.setattr(web.urllib.request, "build_opener", lambda *a: Opener())
    with pytest.raises(WebError):
        web.fetch_text("https://example.org/")
