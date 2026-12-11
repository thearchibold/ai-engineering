from training.finetune import names, per_reply, to_messages

BOOK = {"title": "T", "author": "A", "introduced": {"Ann": 1, "Bob": 1, "Zed": 1},
        "chapters": [{"n": 1, "title": "One", "summary": "s", "openers": [],
                      "beats": [{"what": "Ann meets Bob", "who": ["Ann", "Bob"], "quote": "", "juicy": True},
                                {"what": "Zed arrives", "who": ["Zed"], "quote": "", "juicy": True}]}]}

def test_clean_conversation_in_runtime_format():
    msgs = to_messages(BOOK, 1, {"turns": [{"action": "go", "friend": "What?!", "partner": "So Ann meets Bob. Sparks!"}]})
    assert msgs[0]["role"] == "system" and msgs[1]["content"].startswith("[spill] Chapter 1, beats 1–1 of 2")

def test_rejects_leak_and_invented_name():
    assert to_messages(BOOK, 1, {"turns": [{"action": "go", "friend": "", "partner": "Ann meets Bob. Wait for Zed!"}]}) is None
    assert to_messages(BOOK, 1, {"turns": [{"action": "go", "friend": "", "partner": "Ann meets Bob and Gandalf."}]}) is None

def test_message_keeps_the_cursor_and_lowercase_is_rejected():
    go = {"action": "go", "friend": "", "partner": "Ann meets Bob!"}
    ask = {"action": "message", "friend": "and then?", "partner": "Patience! Someone is coming for Zed."}
    assert to_messages(BOOK, 1, {"turns": [go, ask]}) is None  # Zed not told yet: a message doesn't advance
    assert to_messages(BOOK, 1, {"turns": [{**go, "partner": "ann meets bob!"}]}) is None
    msgs = to_messages(BOOK, 1, {"opener": "Did you hear?", "memories": ["Ann: adores her"],
                                 "turns": [go, {**ask, "partner": "Patience, you'll see!"}]})
    assert msgs[1] == {"role": "assistant", "content": "Did you hear?"}
    assert msgs[-2]["content"] == 'You remember about your friend: Ann: adores her\n[friend] "and then?"'
    assert len(per_reply(msgs)) == 2  # the opener is book data, not a reply to learn

def test_names():
    assert names("Hi John, we're open Mon-Fri. Reply 'Confirmed' please.") == ["John"]
    assert names("So Mr. Darcy and Mrs Bennet met in Chapter 2.") == ["Darcy", "Bennet"]
    go = lambda reply: {"turns": [{"action": "go", "friend": "", "partner": reply}]}
    assert to_messages(BOOK, 1, go("Ann meets Bob and Mr. Gandalf!")) is None

def test_names_catches_all_caps_known_characters():
    assert names("Ugh, WICKHAM and NASA", ["George Wickham"]) == ["Wickham"]

def test_only_what_is_in_the_messages_counts_as_known():
    book = {"title": "T", "author": "A", "introduced": {"Ann": 1, "Kit": 1},
            "chapters": [{"n": 1, "title": "One", "summary": "s", "openers": [],
                          "beats": [{"what": "Ann visits Hartfield", "who": ["Ann"], "quote": "", "juicy": True},
                                    {"what": "Kit sulks", "who": ["Kit"], "quote": "", "juicy": True}]}]}
    msgs = to_messages(book, 1, {"start": 1, "turns": [{"action": "go", "friend": "", "partner": "Ann is at Hartfield!"}]})
    assert msgs[1]["content"].startswith("[spill] Chapter 1, beats 1–1 of 2")  # always from the first beat
    assert to_messages(book, 1, {"start": 1, "turns": [
        {"action": "go", "friend": "", "partner": "Kit sulks, and Ann from Hartfield laughs."}]}) is None

def test_rejects_quotes_not_in_the_beats():
    book = {**BOOK, "chapters": [{**BOOK["chapters"][0], "beats": [
        {**BOOK["chapters"][0]["beats"][0], "quote": "You are my only friend, Bob."}, BOOK["chapters"][0]["beats"][1]]}]}
    go = lambda reply: {"turns": [{"action": "go", "friend": "", "partner": reply}]}
    assert to_messages(book, 1, go('Ann meets Bob and says "you are a fool, sir!"')) is None
    assert to_messages(book, 1, go("Ann meets Bob and says “you are my only friend”. Sweet!")) is not None
