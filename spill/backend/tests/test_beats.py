import json
from engine import beats

TEXT = "Mr. Darcy looked at Elizabeth. “She is tolerable; but not handsome enough to tempt me.” Bingley sighed."
BEAT = {"what": "Darcy snubs Elizabeth", "who": ["Darcy", "Elizabeth"],
        "quote": "She is tolerable, but not handsome enough to tempt me", "juicy": True}

def test_quote_in():
    assert beats.quote_in(BEAT["quote"], TEXT)
    assert not beats.quote_in("I love you most ardently", TEXT)

def test_check_sheet_blanks_invented_quote_and_rejects_invented_name():
    bad_quote = {"summary": "s", "beats": [{**BEAT, "quote": "invented line"}]}
    assert beats.check_sheet(bad_quote, TEXT)["beats"][0]["quote"] == ""
    assert beats.check_sheet({"summary": "s", "beats": [{**BEAT, "who": ["Voldemort"]}]}, TEXT) is None

def test_parts_split_long_chapter():
    text = "\n\n".join(" ".join(["w"] * 1000) for _ in range(7))
    assert len(beats.parts(text, 3000)) == 3

def test_parts_oversized_paragraph_stands_alone():
    big = " ".join(["w"] * 50)
    assert beats.parts(f"a b\n\n{big}\n\nc d", 10) == ["a b", big, "c d"]

def test_beat_sheet_retries_then_flags(monkeypatch):
    replies = iter([json.dumps({"summary": "s", "beats": [{**BEAT, "who": ["Voldemort"]}]}),
                    json.dumps({"summary": "s", "beats": [BEAT]})])
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: next(replies))
    sheet, flagged = beats.beat_sheet(TEXT)
    assert sheet["beats"] == [BEAT] and flagged is False
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: json.dumps({"summary": "s", "beats": [{**BEAT, "who": ["Voldemort"]}]}))
    assert beats.beat_sheet(TEXT)[1] is True

def test_beat_sheet_survives_malformed_json(monkeypatch):
    replies = iter(["not json", "{}", json.dumps({"summary": "s", "beats": [BEAT]})])
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: next(replies))
    assert beats.beat_sheet(TEXT) == ({"summary": "s", "beats": [BEAT]}, False)
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: "not json")
    assert beats.beat_sheet(TEXT) == ({"summary": "", "beats": []}, True)

def test_introduced():
    chs = [{"n": 1, "beats": [{"who": ["Elizabeth"]}]}, {"n": 3, "beats": [{"who": ["Darcy", "Elizabeth"]}]}]
    assert beats.introduced(chs) == {"Elizabeth": 1, "Darcy": 3}

def test_openers_retry_on_leak(monkeypatch):
    leak = {"openers": [{"text": "Wickham is coming!", "actions": ["a", "b", "c"]}] * 3}
    clean = {"openers": [{"text": "Someone was RUDE.", "actions": ["Who?", "Rude how?", "Tell me"]}] * 3}
    replies = iter([json.dumps(leak), json.dumps(clean)])
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: next(replies))
    ops, flagged = beats.openers("chapter", "material", ["Wickham", "Darcy"], ["Darcy"])
    assert ops == clean["openers"] and flagged is False


def test_beat_sheet_malformed_beat_never_crashes(monkeypatch):
    for bad in ({"what": "x", "who": ["Voldemort"]}, {**BEAT, "who": ["Voldemort"], "quote": None}):
        monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: json.dumps({"summary": "s", "beats": [bad]}))
        assert beats.beat_sheet(TEXT) == ({"summary": "", "beats": []}, True)


def test_name_matches_across_line_wrap():
    wrapped = "He saw Mr.\nDarcy at the door."
    ok = {"summary": "s", "beats": [{**BEAT, "who": ["Mr. Darcy"], "quote": ""}]}
    assert beats.check_sheet(ok, wrapped) is not None
    assert beats.check_sheet({"summary": "s", "beats": [{**BEAT, "who": ["Dar"], "quote": ""}]}, wrapped) is None


def test_teacher_call_contract(monkeypatch):
    calls = []
    def fake(messages, **k):
        calls.append(k)
        return json.dumps({"summary": "s", "beats": [BEAT]})
    monkeypatch.setattr(beats.llm, "chat", fake)
    beats.beat_sheet(TEXT)
    k = calls[0]
    assert k["model"] == beats.C.TEACHER and k["format"]["required"] and k["options"]["temperature"] == 0.3


def test_openers_flagged_after_three_leaks(monkeypatch):
    leak = json.dumps({"openers": [{"text": "Wickham is coming!", "actions": ["a", "b", "c"]}] * 3})
    n = []
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: n.append(1) or leak)
    ops, flagged = beats.openers("book", "m", ["Wickham"], [])
    assert flagged is True and len(n) == 3 and len(ops) == 3


def test_openers_malformed_json_does_not_crash(monkeypatch):
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: "nope")
    assert beats.openers("chapter", "m", ["Wickham"], []) == ([], True)


def test_beat_sheet_joins_parts(monkeypatch):
    monkeypatch.setattr(beats.C, "TEACHER_WORDS", 3)
    text = "Darcy one two\n\nElizabeth three four"
    good = json.dumps({"summary": "A", "beats": [{**BEAT, "who": ["Darcy"], "quote": ""}]})
    bad = json.dumps({"summary": "B", "beats": [{**BEAT, "who": ["Voldemort"]}]})
    replies = iter([good, bad, bad, bad])
    monkeypatch.setattr(beats.llm, "chat", lambda *a, **k: next(replies))
    sheet, flagged = beats.beat_sheet(text)
    assert sheet["summary"] == "A B" and [b["who"] for b in sheet["beats"]] == [["Darcy"], ["Voldemort"]]
    assert flagged is True
