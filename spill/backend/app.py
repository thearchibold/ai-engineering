"""The HTTP layer: invite-code + name sessions, the library, chat streamed as Server-Sent Events."""

import contextlib
import json
import logging
import secrets
import time
import unicodedata

import redis
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from engine import books, gossip
from engine import constants as C

log = logging.getLogger("spill")
if not C.SESSION_SECRET:
    log.warning("!!! SESSION_SECRET is not set: using a random secret, sessions die on restart. Not for production !!!")
if C.SESSION_SECRET == "change-me":
    log.warning("!!! SESSION_SECRET is the placeholder 'change-me'. Not for production !!!")
if C.INVITE_CODE == "change-me":
    log.warning("!!! INVITE_CODE is the placeholder 'change-me'. Not for production !!!")
if not C.INVITE_CODE:
    log.warning("!!! INVITE_CODE is not set: the code is 'dev'. Not for production !!!")
    C.INVITE_CODE = "dev"
SECRET = C.SESSION_SECRET or secrets.token_hex(32)

store = redis.Redis.from_url(C.REDIS_URL, decode_responses=True)  # tests replace it

app = FastAPI()
app.add_middleware(SessionMiddleware, secret_key=SECRET, same_site="lax", https_only=C.HTTPS)


def user_id(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).split()).casefold()


class Join(BaseModel):
    code: str
    name: str


class Go(BaseModel):
    friend: str | None = Field(None, max_length=1000)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class Chapter(BaseModel):
    n: int


class BookRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    note: str = Field("", max_length=500)


def session(request: Request) -> dict:
    if "user" not in request.session:
        raise HTTPException(401)
    return request.session


def book_id(book: str) -> str:
    if book not in {b["id"] for b in books.list_books()}:
        raise HTTPException(404)
    return book


@app.post("/api/join")
def join(body: Join, request: Request):
    if not secrets.compare_digest(body.code.encode(), C.INVITE_CODE.encode()):
        raise HTTPException(403, "wrong code")
    name = body.name.strip()
    if not 1 <= len(name) <= 30 or ":" in name or any(unicodedata.category(c)[0] == "C" for c in name):
        raise HTTPException(422, "name: 1-30 characters, no colons or control characters")
    request.session.update(name=name, user=user_id(name))
    return {"name": name}


def is_admin(s: dict) -> bool:
    return s["user"] in {user_id(a) for a in C.ADMINS}


@app.get("/api/me")
def me(s: dict = Depends(session)):
    return {"name": s["name"], "admin": is_admin(s)}


@app.get("/api/books")
def library(s: dict = Depends(session)):
    return [b | {"chapter": gossip.state(store, s["user"], b["id"])["chapter"]} for b in books.list_books()]


@app.get("/api/books/{book}")
def open_chat(book: str, s: dict = Depends(session)):
    return gossip.open_chat(store, s["user"], book_id(book))


@app.post("/api/books/{book}/chapter")
def jump(book: str, body: Chapter, s: dict = Depends(session)):
    bid = book_id(book)
    if not gossip.try_lock(store, s["user"], bid):
        raise HTTPException(409, "busy")
    try:
        return gossip.jump(store, s["user"], bid, body.n)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        gossip.unlock(store, s["user"], bid)


def sse(event: str | None, data: dict) -> str:
    return (f"event: {event}\n" if event else "") + f"data: {json.dumps(data)}\n\n"


def stream(user: str, bid: str, sentences):
    """SSE body around an engine generator; holds the lock taken by the caller until it ends."""
    async def body():
        try:
            async with contextlib.aclosing(sentences) as sents:
                async for s in sents:
                    yield sse(None, {"text": s})
            yield sse("done", gossip.state(store, user, bid))
        except Exception:  # model/embed/Qdrant failure or the guard dropped everything: nothing was saved
            log.exception("stream failed")
            yield sse("error", {"error": "Something went wrong, try again."})
        finally:
            gossip.unlock(store, user, bid)
    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def locked(s: dict, bid: str, start):
    """Take the lock, call start() (which returns the engine generator), 409 if busy or at the chapter's end."""
    user = s["user"]
    if not gossip.try_lock(store, user, bid):
        raise HTTPException(409, "busy")
    try:
        return stream(user, bid, start())
    except gossip.EndOfChapter:
        gossip.unlock(store, user, bid)
        raise HTTPException(409, "end of chapter")
    except BaseException:
        gossip.unlock(store, user, bid)
        raise


@app.post("/api/books/{book}/go")
def go(book: str, body: Go, s: dict = Depends(session)):
    bid = book_id(book)
    return locked(s, bid, lambda: gossip.go(store, s["user"], bid, body.friend))


@app.post("/api/books/{book}/message")
def message(book: str, body: Message, s: dict = Depends(session)):
    bid = book_id(book)
    return locked(s, bid, lambda: gossip.message(store, s["user"], bid, body.text))


@app.post("/api/requests")
def add_request(body: BookRequest, s: dict = Depends(session)):
    store.lpush("requests", json.dumps({"name": s["name"], "title": body.title, "note": body.note, "t": time.time()}))
    return {"ok": True}


@app.get("/api/requests")
def list_requests(s: dict = Depends(session)):
    if not is_admin(s):
        raise HTTPException(403)
    return [json.loads(x) for x in store.lrange("requests", 0, -1)]  # lpush: newest first
