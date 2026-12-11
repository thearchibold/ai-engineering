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
    assert names("So Mr. Darcy and Mrs Bennet met in Chapter 2.") == ["Bennet"]
