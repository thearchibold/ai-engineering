from engine.guard import split_sentences, leaks, guarded

CHARS = ["Mr. Wickham", "Elizabeth Bennet", "Darcy"]

def test_split_sentences_keeps_honorifics():
    assert split_sentences("Mrs. Bennet is furious. Mr. Bennet is not. Dr. Who? Hmm") == (
        ["Mrs. Bennet is furious.", "Mr. Bennet is not.", "Dr. Who?"], "Hmm")


def test_split_sentences():
    assert split_sentences('Hi there! She said "no." And then') == (["Hi there!", 'She said "no."'], "And then")

def test_leaks():
    assert leaks("Wait till Wickham shows up!", CHARS, ["Elizabeth Bennet"]) == ["Wickham"]
    assert leaks("Elizabeth laughed at Darcy.", CHARS, ["Elizabeth Bennet", "Darcy"]) == []
    assert leaks("Mr. Smith sighed.", CHARS, []) == []        # "Mr" is a title, Smith isn't a character

async def test_guarded_regenerates_once_then_drops():
    calls = []
    def make_stream(note, prefix):
        calls.append((note, prefix))
        parts = ["Elizabeth is ", "mad. Wickham ", "is coming. More "] if note is None \
            else [" She storms off. Wickham again. Done."]
        async def gen():
            for p in parts:
                yield p
        return gen()
    out = [s async for s in guarded(make_stream, CHARS, ["Elizabeth Bennet"])]
    assert out == ["Elizabeth is mad.", "She storms off.", "Done."]
    assert calls[1][1] == "Elizabeth is mad." and "Wickham" in calls[1][0]

async def test_guarded_clean_reply_single_call():
    calls = []
    def make_stream(note, prefix):
        calls.append(note)
        async def gen():
            yield "Darcy refused. Rude!"
        return gen()
    out = [s async for s in guarded(make_stream, CHARS, ["Darcy"])]
    assert out == ["Darcy refused.", "Rude!"] and calls == [None]

def _tracked(parts, log, name):
    async def gen():
        try:
            for p in parts:
                yield p
        finally:
            log.append(f"closed {name}")
    return gen()

async def test_guarded_closes_first_stream_before_opening_second():
    log = []
    def make_stream(note, prefix):
        log.append("open 2" if note else "open 1")
        parts = ["Wickham is here. More."] if note is None else ["Fine."]
        return _tracked(parts, log, "2" if note else "1")
    out = [s async for s in guarded(make_stream, CHARS, [])]
    assert out == ["Fine."]
    assert log == ["open 1", "closed 1", "open 2", "closed 2"]

async def test_guarded_early_stop_closes_stream():
    log = []
    g = guarded(lambda note, prefix: _tracked(["One. Two. Three."], log, "1"), CHARS, [])
    assert await g.__anext__() == "One."
    await g.aclose()
    assert log == ["closed 1"]

def test_leaks_catches_all_caps():
    assert leaks("WICKHAM is coming!", CHARS, ["Elizabeth Bennet"]) == ["Wickham"]
