"""Gossip: prompt assembly (pure; the turn formats are pinned, the fine-tuning data reuses them exactly)
and the conversation itself (per-friend progress and history in Redis)."""

import asyncio
import contextlib
import json
import random
import sys
import threading
import time
import traceback

from engine import books, guard, llm, memory
from engine import constants as C


def next_burst(beats: list[dict], start: int) -> int:
    """Exclusive end: up to and including the first juicy beat, at most 3 beats."""
    end = min(start + 3, len(beats))
    for i in range(start, end):
        if beats[i]["juicy"]:
            return i + 1
    return end


def story_so_far(book: dict, chapter: int) -> str:
    prior = [c for c in book["chapters"] if c["n"] < chapter][-C.STORY_CHAPTERS:]
    return "\n".join(f"Chapter {c['n']}: {c['summary']}" for c in prior) or "(this is the first chapter)"


def system_prompt(book: dict, chapter: int) -> str:
    return (f"{C.SYSTEM}\n\nThe book: {book['title']} by {book['author']}.\n"
            f"The story so far:\n{story_so_far(book, chapter)}")


def spill_turn(chapter: int, beats: list[dict], start: int, end: int,
               friend: str | None = None, recap: str | None = None) -> str:
    out = f"[spill] Chapter {chapter}, beats {start + 1}–{end} of {len(beats)}:\n{json.dumps(beats[start:end])}"
    if recap:
        out += f"\nFirst, recap in one line where we left off: {recap}"
    if friend:
        out += f'\n[friend] "{friend}"'
    out += ("\nThat's the end of the chapter: wrap it up." if end == len(beats)
            else "\nStop on a hook: there's more to come.")
    return out


def friend_turn(text: str, passages: list[dict], memories: list[str]) -> str:
    out = ""
    if memories:
        out += f"You remember about your friend: {'; '.join(memories)}\n"
    if passages:
        out += "Passages from earlier chapters:\n"
        out += "\n".join(f"[Chapter {p['chapter']}] {p['text']}" for p in passages) + "\n"
    return out + f'[friend] "{text}"'


def trim(history: list[dict], budget: int | None = None) -> list[dict]:
    budget = C.HISTORY_CHARS if budget is None else budget
    kept = list(history)
    while sum(len(m["content"]) for m in kept) > budget:
        i = next((i for i, m in enumerate(kept) if m["kind"] in ("friend", "reply")), None)
        if i is None:
            break
        # a friend goes with the reply after it; an orphan reply goes alone
        n = 2 if kept[i]["kind"] == "friend" and i + 1 < len(kept) and kept[i + 1]["kind"] == "reply" else 1
        del kept[i:i + n]
    return kept


def build_messages(book: dict, chapter: int, history: list[dict], extra: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(book, chapter)}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in trim(history)]
    if extra:
        msgs.append({"role": "user", "content": extra})
    return msgs


def allowed_names(book: dict, chapter: int, told_until: int) -> set[str]:
    names = {n for n, c in book["introduced"].items() if c < chapter}
    cur = next((c for c in book["chapters"] if c["n"] == chapter), None)
    for b in (cur["beats"][:told_until] if cur else []):
        names.update(b["who"])
    return names


# --- The conversation. Redis keys per friend and book: progress: (hash), history: (list of JSON), sent:, lock:

RESUME = {"content": "Okay, where were we... 👀", "actions": ["Remind me!", "Go on ▸"]}


class EndOfChapter(Exception):
    pass


def _k(kind: str, user: str, book_id: str) -> str:
    return f"{kind}:{user}:{book_id}"


def _background(fn, *args, **kwargs) -> None:
    """Fire and forget in a thread (open_chat is sync, run by FastAPI with no event loop); errors go to stderr."""
    def run():
        try:
            fn(*args, **kwargs)
        except Exception:
            traceback.print_exc(file=sys.stderr)
    threading.Thread(target=run, daemon=True).start()


def _state(r, user: str, book_id: str, book: dict) -> dict:
    """Progress clamped to the current book.json, so a re-prepared, shorter book never crashes."""
    p = r.hgetall(_k("progress", user, book_id))
    chapters = len(book["chapters"])
    chapter = min(max(int(p.get("chapter", 1)), 1), chapters)
    beats = len(book["chapters"][chapter - 1]["beats"])
    beat = min(max(int(p.get("beat", 0)), 0), beats)
    return {"chapter": chapter, "chapters": chapters, "beat": beat, "beats": beats, "end_of_chapter": beat == beats}


def state(r, user: str, book_id: str) -> dict:
    return _state(r, user, book_id, books.load_book(book_id))


def _history(r, user: str, book_id: str) -> list[dict]:
    return [json.loads(m) for m in r.lrange(_k("history", user, book_id), 0, -1)]


def _push(r, user: str, book_id: str, *turns: dict) -> None:
    r.rpush(_k("history", user, book_id), *(json.dumps({"t": time.time(), **t}) for t in turns))


def open_chat(r, user: str, book_id: str, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    book = books.load_book(book_id)
    st = _state(r, user, book_id, book)
    history = _history(r, user, book_id)
    opener = None
    if not history and st["beat"] == 0:
        ops = book["openers"] if st["chapter"] == 1 else book["chapters"][st["chapter"] - 1]["openers"]
        if ops:  # a flagged book can have none
            o = random.choice(ops)
            opener = {"content": o["text"], "actions": o["actions"]}
    elif (st["beat"] > 0 and not st["end_of_chapter"] and history and history[-1]["kind"] != "opener"
          and now - history[-1]["t"] > C.RESUME_AFTER):
        opener = dict(RESUME)
        r.hset(_k("progress", user, book_id), "recap", 1)
    if opener:
        turn = {"role": "assistant", "kind": "opener", "show": opener["content"], "t": now, **opener}
        _push(r, user, book_id, turn)
        history.append(turn)
        # warm-up: load the model and its prompt cache while the friend reads the opener
        _background(llm.chat, build_messages(book, st["chapter"], history), options={"num_predict": 1})
    shown = [{"role": m["role"], "show": m["show"], **({"actions": m["actions"]} if "actions" in m else {})}
             for m in history]
    return st | {"title": book["title"], "author": book["author"],
                 "toc": [{"n": c["n"], "title": c["title"]} for c in book["chapters"]], "history": shown}


def _reply(book: dict, chapter: int, history: list[dict], content: str, allowed: set[str]):
    def make_stream(note: str | None, prefix: str):
        msgs = build_messages(book, chapter, history, content + (f"\n{note}" if note else ""))
        if prefix:
            # Checked 2026-12-11 on qwen3:1.7b via Ollama: a trailing assistant message is continued
            # ("Once upon a time" -> ", a lonely rabbit..."), not restarted, so the prefill works.
            msgs.append({"role": "assistant", "content": prefix})
        return llm.stream(msgs)
    return guard.guarded(make_stream, book["introduced"], allowed)


def go(r, user: str, book_id: str, friend: str | None = None):
    """The next burst of the chapter. Raises EndOfChapter here, before any streaming, if no beats are left."""
    book = books.load_book(book_id)
    st = _state(r, user, book_id, book)
    if st["end_of_chapter"]:
        raise EndOfChapter
    return _go(r, user, book_id, book, st["chapter"], st["beat"], friend)


async def _go(r, user, book_id, book, chapter, beat, friend):
    progress = _k("progress", user, book_id)
    beats = book["chapters"][chapter - 1]["beats"]
    end = next_burst(beats, beat)
    recap = beats[beat - 1]["what"] if beat and r.hget(progress, "recap") == "1" else None
    content = spill_turn(chapter, beats, beat, end, friend, recap)
    said = []
    async with contextlib.aclosing(_reply(book, chapter, _history(r, user, book_id), content,
                                          allowed_names(book, chapter, end))) as stream:
        async for s in stream:
            said.append(s)
            yield s
    # only reached when the stream ended cleanly: a failure or a closed connection changes nothing
    if not said:
        raise RuntimeError("guard dropped the whole reply")
    text = " ".join(said)
    with r.pipeline() as tx:  # MULTI/EXEC: history and cursor move together
        _push(tx, user, book_id, {"role": "user", "kind": "spill", "content": content, "show": friend or "Go on ▸"},
              {"role": "assistant", "kind": "reply", "content": text, "show": text})
        tx.hset(progress, mapping={"chapter": chapter, "beat": end, "recap": 0})
        tx.execute()


async def message(r, user: str, book_id: str, text: str):
    """Answer a typed message with earlier-chapter passages and memories. The cursor doesn't move."""
    book = books.load_book(book_id)
    st = _state(r, user, book_id, book)
    chapter, sent = st["chapter"], _k("sent", user, book_id)
    # ponytail: a passage is never resent, even after trim() drops the turn that carried it; clear sent ids on trim if that bites
    found = await asyncio.to_thread(books.search, book_id, text, chapter)  # embed + Qdrant: off the loop
    # ponytail: recall and the Redis reads stay on the loop (local, sub-ms); to_thread them if Redis goes remote
    passages = [p for p in found if not r.sismember(sent, p["id"])]
    content = friend_turn(text, passages, memory.recall(r, user, book_id, chapter))
    said = []
    async with contextlib.aclosing(_reply(book, chapter, _history(r, user, book_id), content,
                                          allowed_names(book, chapter, st["beat"]))) as stream:
        async for s in stream:
            said.append(s)
            yield s
    if not said:
        raise RuntimeError("guard dropped the whole reply")
    reply = " ".join(said)
    with r.pipeline() as tx:
        _push(tx, user, book_id, {"role": "user", "kind": "friend", "content": content, "show": text},
              {"role": "assistant", "kind": "reply", "content": reply, "show": reply})
        if passages:  # marked sent only once they're in history
            tx.sadd(sent, *(p["id"] for p in passages))
        tx.execute()
    _background(memory.remember, r, user, book_id, chapter, text)


def jump(r, user: str, book_id: str, n: int) -> dict:
    if not 1 <= n <= len(books.load_book(book_id)["chapters"]):
        raise ValueError(f"no chapter {n}")
    with r.pipeline() as tx:  # a crash mid-jump must not pair one chapter with another's history
        tx.hset(_k("progress", user, book_id), mapping={"chapter": n, "beat": 0, "recap": 0})
        tx.delete(_k("history", user, book_id), _k("sent", user, book_id))
        tx.execute()
    return open_chat(r, user, book_id)


# ponytail: the lock expires after 120 s so a crashed worker can't wedge a friend; a reply streaming longer loses it
def try_lock(r, user: str, book_id: str) -> bool:
    return bool(r.set(_k("lock", user, book_id), 1, nx=True, ex=120))


def unlock(r, user: str, book_id: str) -> None:
    r.delete(_k("lock", user, book_id))
