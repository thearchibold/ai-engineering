import time

import fakeredis
import pytest

from engine import gossip as g


def beat(who=(), juicy=False, what="x"):
    return {"what": what, "who": list(who), "quote": "", "juicy": juicy}


OPENERS = [{"text": "Hi!", "actions": ["Go on ▸"]}]
BOOK = {
    "id": "bk", "title": "T", "author": "A", "flagged": [],
    "introduced": {"Lizzy": 1, "Darcy": 2, "Wickham": 2},
    "openers": [{"text": "This book!", "actions": ["Tell me!"]}],
    "chapters": [
        {"n": 1, "title": "One", "text": "", "summary": "s1", "openers": OPENERS,
         "beats": [beat(["Lizzy"]), beat(["Lizzy"], True)]},
        {"n": 2, "title": "Two", "text": "", "summary": "s2", "openers": OPENERS,
         "beats": [beat(["Darcy"]), beat(["Darcy"], True, what="the snub"), beat(), beat(["Wickham"])]},
        {"n": 3, "title": "Three", "text": "", "summary": "s3", "openers": OPENERS, "beats": [beat()]},
    ],
}


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture(autouse=True)
def patched(monkeypatch):
    monkeypatch.setattr(g.books, "load_book", lambda book_id: BOOK)
    monkeypatch.setattr(g.llm, "chat", lambda *a, **k: "")
    monkeypatch.setattr(g.memory, "remember", lambda *a, **k: [])


@pytest.fixture
def searched(monkeypatch):
    seen = []
    def search(book_id, query, before_chapter, limit=4):
        seen.append(before_chapter)
        return [{"id": "p1", "chapter": 1, "text": "Lizzy at home"}]
    monkeypatch.setattr(g.books, "search", search)
    return seen


class FakeStream:
    def __init__(self):
        self.replies, self.calls, self.fail_after = [], [], None

    def __call__(self, messages, *, model=None):
        self.calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else "Some text. More text."
        n = len(reply)
        pieces = [p for p in (reply[:n // 3], reply[n // 3:2 * n // 3], reply[2 * n // 3:]) if p]
        async def gen():
            for i, p in enumerate(pieces):
                if self.fail_after is not None and i >= self.fail_after:
                    raise RuntimeError("ollama died")
                yield p
        return gen()


@pytest.fixture
def fake_stream(monkeypatch):
    fake = FakeStream()
    monkeypatch.setattr(g.llm, "stream", fake)
    return fake


async def test_first_open_gives_book_opener_once(r):
    s = g.open_chat(r, "ana", "bk")
    assert s["history"][-1]["actions"] and s["chapter"] == 1
    assert len(g.open_chat(r, "ana", "bk")["history"]) == 1


async def test_go_advances_to_first_juicy_and_saves_history(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Darcy walked in. Rude!"]
    out = [s async for s in g.go(r, "ana", "bk", "What?!")]
    assert out == ["Darcy walked in.", "Rude!"]
    assert g.state(r, "ana", "bk")["beat"] == 2
    sent = fake_stream.calls[0][-1]["content"]
    assert sent.startswith("[spill] Chapter 2, beats 1–2 of 4") and '[friend] "What?!"' in sent
    assert [m["show"] for m in g.open_chat(r, "ana", "bk")["history"]][-2:] == ["What?!", "Darcy walked in. Rude!"]


async def test_go_drops_not_yet_introduced_name(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Darcy came. Wickham too. ", "Wickham again. Bye."]   # 1st call leaks, retry leaks again
    out = [s async for s in g.go(r, "ana", "bk")]
    assert "Wickham" not in " ".join(out)


async def test_go_at_end_of_chapter(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    r.hset("progress:ana:bk", "beat", 4)
    with pytest.raises(g.EndOfChapter):
        [s async for s in g.go(r, "ana", "bk")]


async def test_message_rag_before_current_no_advance_no_resend(r, fake_stream, searched):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Ha. Yes.", "Again."]
    [s async for s in g.message(r, "ana", "bk", "who is Lizzy again?")]
    [s async for s in g.message(r, "ana", "bk", "and Lizzy?")]
    assert searched == [2, 2]                                   # before_chapter = current
    assert "Lizzy at home" in fake_stream.calls[0][-1]["content"]
    assert "Lizzy at home" not in fake_stream.calls[1][-1]["content"]
    assert g.state(r, "ana", "bk")["beat"] == 0


async def test_stream_failure_keeps_state(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.fail_after = 1                                  # raises RuntimeError after one piece
    with pytest.raises(RuntimeError):
        [s async for s in g.go(r, "ana", "bk")]
    assert g.state(r, "ana", "bk")["beat"] == 0
    assert all(m.get("kind") != "reply" for m in g.open_chat(r, "ana", "bk")["history"])


async def test_resume_after_break_recaps(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["One. Two."]
    [s async for s in g.go(r, "ana", "bk")]
    s = g.open_chat(r, "ana", "bk", now=time.time() + 31 * 60)
    assert s["history"][-1]["show"].startswith("Okay, where were we")
    fake_stream.replies = ["Recap. More."]
    [s async for s in g.go(r, "ana", "bk")]
    assert "recap in one line" in fake_stream.calls[-1][-1]["content"]


async def test_no_resume_opener_at_end_of_chapter(r, fake_stream):
    g.jump(r, "ana", "bk", 3)
    fake_stream.replies = ["One. Two."]
    [s async for s in g.go(r, "ana", "bk")]
    assert g.state(r, "ana", "bk")["end_of_chapter"]
    s = g.open_chat(r, "ana", "bk", now=time.time() + 31 * 60)
    assert not s["history"][-1]["show"].startswith("Okay, where were we")


def test_clamped_after_book_shrinks(r):
    r.hset("progress:ana:bk", mapping={"chapter": 9, "beat": 40, "recap": 0})
    s = g.state(r, "ana", "bk")
    assert s["chapter"] == 3 and s["beat"] <= s["beats"]


# Beyond the brief: the bits the route layer leans on.

def test_jump_out_of_range_and_lock(r):
    with pytest.raises(ValueError):
        g.jump(r, "ana", "bk", 4)
    assert g.try_lock(r, "ana", "bk") and not g.try_lock(r, "ana", "bk")
    g.unlock(r, "ana", "bk")
    assert g.try_lock(r, "ana", "bk")


async def test_guard_retry_gets_prefill_and_note(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Darcy came. Wickham too. ", "Bye."]
    out = [s async for s in g.go(r, "ana", "bk")]
    retry = fake_stream.calls[1]
    assert retry[-1] == {"role": "assistant", "content": "Darcy came."}
    assert "Don't mention Wickham" in retry[-2]["content"]
    assert g.open_chat(r, "ana", "bk")["history"][-1]["show"] == " ".join(out) == "Darcy came. Bye."


async def test_go_guard_drops_everything_saves_nothing(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Wickham came. ", "Wickham again."]   # first leaks, retry leaks too
    with pytest.raises(RuntimeError):
        [s async for s in g.go(r, "ana", "bk")]
    assert g.state(r, "ana", "bk")["beat"] == 0
    assert len(g.open_chat(r, "ana", "bk")["history"]) == 1     # just the chapter opener


async def test_message_guard_drops_everything_saves_nothing(r, fake_stream, searched):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Darcy is here. ", "Darcy again."]     # Darcy isn't told yet at beat 0
    with pytest.raises(RuntimeError):
        [s async for s in g.message(r, "ana", "bk", "hm?")]
    assert len(g.open_chat(r, "ana", "bk")["history"]) == 1
    assert not r.exists("sent:ana:bk")


async def test_failure_after_a_full_sentence_saves_nothing(r, fake_stream):
    g.jump(r, "ana", "bk", 2)
    fake_stream.replies = ["Yes. " + "x" * 10]                   # first piece is "Yes. ", then it fails
    fake_stream.fail_after = 1
    out = []
    with pytest.raises(RuntimeError):
        async for s in g.go(r, "ana", "bk"):
            out.append(s)
    assert out == ["Yes."]
    assert g.state(r, "ana", "bk")["beat"] == 0
    assert all(m.get("kind") != "reply" for m in g.open_chat(r, "ana", "bk")["history"])
