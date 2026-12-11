import fakeredis
import pytest
from fastapi.testclient import TestClient

import app as appmod
from engine import books, gossip
from engine import constants as C

BOOK = {"id": "bk", "title": "T", "author": "A", "openers": [], "introduced": {},
        "chapters": [{"n": i, "title": str(i), "beats": [], "openers": []} for i in (1, 2, 3)]}


class FakeGo:
    sentences = ["A."]
    fail = False

    def stream(self):
        async def gen():
            for s in self.sentences:
                yield s
            if self.fail:
                raise RuntimeError("model down")
        return gen()


@pytest.fixture
def app_store(monkeypatch):
    r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(appmod, "store", r)
    return r


@pytest.fixture
def client(app_store, monkeypatch):
    monkeypatch.setattr(C, "INVITE_CODE", "tea")
    monkeypatch.setattr(C, "ADMINS", ["Owner"])
    monkeypatch.setattr(books, "list_books", lambda: [{"id": "bk", "title": "T", "author": "A", "chapters": 3}])
    monkeypatch.setattr(books, "load_book", lambda book_id: BOOK)
    return TestClient(appmod.app)


@pytest.fixture
def fake_go(monkeypatch):
    f = FakeGo()
    monkeypatch.setattr(gossip, "go", lambda *a, **k: f.stream())
    monkeypatch.setattr(gossip, "message", lambda *a, **k: f.stream())
    return f


def joined(client, name):
    assert client.post("/api/join", json={"code": "tea", "name": name}).status_code == 200


def test_join_and_identity(client):
    assert client.post("/api/join", json={"code": "nope", "name": "Ana"}).status_code == 403
    assert client.get("/api/books").status_code == 401
    assert client.post("/api/join", json={"code": "tea", "name": "  ANA "}).status_code == 200
    assert client.get("/api/me").json() == {"name": "ANA", "admin": False}


@pytest.mark.parametrize("name,ok", [("Zoë", True), ("李", True), ("a" * 31, False), ("a:b", False), ("   ", False), ("a\nb", False)])
def test_name_rules(client, name, ok):
    assert (client.post("/api/join", json={"code": "tea", "name": name}).status_code == 200) == ok


def test_same_person_any_spelling(client, app_store):
    joined(client, "Ana")
    app_store.hset("progress:ana:bk", mapping={"chapter": 2, "beat": 0, "recap": 0})
    joined(client, "  ANA ")
    assert client.get("/api/books").json()[0]["chapter"] == 2


def test_go_streams_sse(client, fake_go):
    joined(client, "Ana")
    fake_go.sentences = ["A.", "B."]
    body = client.post("/api/books/bk/go", json={}).text
    assert 'data: {"text": "A."}' in body and "event: done" in body


def test_go_locked_is_409(client, app_store):
    joined(client, "Ana")
    app_store.set("lock:ana:bk", 1)
    assert client.post("/api/books/bk/go", json={}).status_code == 409


def test_end_of_chapter_is_409_and_unlocks(client, app_store, monkeypatch):
    joined(client, "Ana")
    def eoc(*a, **k):
        raise gossip.EndOfChapter
    monkeypatch.setattr(gossip, "go", eoc)
    assert client.post("/api/books/bk/go", json={}).status_code == 409
    assert not app_store.exists("lock:ana:bk")


def test_stream_error_event_and_unlock(client, fake_go, app_store):
    joined(client, "Ana")
    fake_go.fail = True
    assert "event: error" in client.post("/api/books/bk/go", json={}).text
    assert not app_store.exists("lock:ana:bk")


def test_message_streams(client, fake_go):
    joined(client, "Ana")
    assert "event: done" in client.post("/api/books/bk/message", json={"text": "hi"}).text


def test_chat_and_chapter_jump(client):
    joined(client, "Ana")
    assert client.get("/api/books/bk").json()["chapter"] == 1
    assert client.post("/api/books/bk/chapter", json={"n": 9}).status_code == 422
    assert client.post("/api/books/bk/chapter", json={"n": 2}).json()["chapter"] == 2


def test_unknown_book_and_long_message(client):
    joined(client, "Ana")
    assert client.get("/api/books/nope").status_code == 404
    assert client.post("/api/books/bk/message", json={"text": "x" * 1001}).status_code == 422


def test_requests_admin_only(client):
    joined(client, "Ana")
    assert client.post("/api/requests", json={"title": "Emma", "note": ""}).status_code == 200
    assert client.get("/api/requests").status_code == 403
    joined(client, "owner")
    assert client.get("/api/requests").json()[0]["title"] == "Emma"


def test_stream_unexpected_error_is_generic_and_unlocks(client, fake_go, app_store):
    import httpx
    joined(client, "Ana")

    async def boom():
        yield "A."
        raise httpx.ConnectError("secret ollama detail")
    fake_go.stream = boom
    body = client.post("/api/books/bk/go", json={}).text
    assert "event: error" in body and "secret" not in body
    assert not app_store.exists("lock:ana:bk")


def test_note_cap(client):
    joined(client, "Ana")
    assert client.post("/api/requests", json={"title": "E", "note": "x" * 501}).status_code == 422


def test_unicode_normalized(client, app_store):
    joined(client, "Zoë")
    app_store.hset("progress:zoë:bk", mapping={"chapter": 3, "beat": 0, "recap": 0})
    joined(client, "Zoë")
    assert client.get("/api/books").json()[0]["chapter"] == 3
