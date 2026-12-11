from engine.guard import split_sentences, leaks, guarded

CHARS = ["Mr. Wickham", "Elizabeth Bennet", "Darcy"]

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
