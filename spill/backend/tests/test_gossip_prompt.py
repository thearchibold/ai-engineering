from engine import gossip as g

B = lambda juicy=False, who=(): {"what": "x", "who": list(who), "quote": "", "juicy": juicy}

def test_next_burst():
    assert g.next_burst([B(), B(True), B(), B()], 0) == 2          # up to and incl. first juicy
    assert g.next_burst([B()] * 5, 0) == 3                          # no juicy: max 3
    assert g.next_burst([B(), B()], 0) == 2                         # fewer than 3
    assert g.next_burst([B()] * 5, 3) == 5 and g.next_burst([B()] * 2, 2) == 2

def test_spill_turn_marks_end_of_chapter():
    beats = [B(), B(True)]
    assert "end of the chapter" in g.spill_turn(3, beats, 0, 2)
    assert "Stop on a hook" in g.spill_turn(3, beats + [B()], 0, 2, friend="What?!")
    assert '[friend] "What?!"' in g.spill_turn(3, beats + [B()], 0, 2, friend="What?!")

def test_spill_turn_exact_format():
    t = g.spill_turn(3, [B(), B()], 0, 1, recap="r")
    assert t.startswith("[spill] Chapter 3, beats 1–1 of 2:\n[{")
    assert "\nFirst, recap in one line where we left off: r\n" in t

def test_friend_turn():
    assert g.friend_turn("hi", [], []) == '[friend] "hi"'
    t = g.friend_turn("hi", [{"chapter": 2, "text": "p"}], ["likes Ann"])
    assert t == 'You remember about your friend: likes Ann\nPassages from earlier chapters:\n[Chapter 2] p\n[friend] "hi"'

def test_story_so_far_last_15():
    book = {"chapters": [{"n": n, "summary": f"s{n}"} for n in range(1, 31)]}
    lines = g.story_so_far(book, 20).splitlines()
    assert len(lines) == 15 and lines[0] == "Chapter 5: s5" and lines[-1] == "Chapter 19: s19"
    assert g.story_so_far(book, 1) == "(this is the first chapter)"

def test_system_prompt_and_build_messages():
    book = {"title": "T", "author": "A", "chapters": [{"n": 1, "summary": "s1"}]}
    s = g.system_prompt(book, 2)
    assert s.endswith("\n\nThe book: T by A.\nThe story so far:\nChapter 1: s1")
    h = [{"role": "user", "content": "x", "kind": "spill", "t": 1.0}]
    m = g.build_messages(book, 2, h, extra="more")
    assert m == [{"role": "system", "content": s}, {"role": "user", "content": "x"},
                 {"role": "user", "content": "more"}]

def test_trim_keeps_spills_drops_oldest_chatter():
    h = [{"role": "user", "content": "[spill] " + "a" * 100, "kind": "spill"},
         {"role": "assistant", "content": "b" * 100, "kind": "reply"},
         {"role": "user", "content": "c" * 100, "kind": "friend"},
         {"role": "assistant", "content": "d" * 100, "kind": "reply"},
         {"role": "user", "content": "e" * 100, "kind": "friend"},
         {"role": "assistant", "content": "f" * 100, "kind": "reply"}]
    kept = g.trim(h, budget=400)
    assert kept[0]["kind"] == "spill" and kept[-1]["content"][0] == "f"
    assert not any(m["content"][0] == "c" for m in kept)
    assert g.trim(h, budget=10_000) == h
    assert [m["kind"] for m in g.trim(h, budget=1)] == ["spill"]

def test_allowed_names():
    book = {"introduced": {"Ann": 1, "Bob": 2, "Cat": 2},
            "chapters": [{"n": 1, "beats": []}, {"n": 2, "beats": [B(who=["Bob"]), B(who=["Cat"])]}]}
    assert g.allowed_names(book, 2, 1) == {"Ann", "Bob"}
