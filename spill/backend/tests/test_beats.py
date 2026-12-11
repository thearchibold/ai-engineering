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
