import json
import fakeredis
from engine import memory

def test_remember_grounded_dedup_and_recall_by_chapter(monkeypatch):
    r = fakeredis.FakeRedis(decode_responses=True)
    reply = {"character": "Collins", "feeling": "can't stand him"}
    monkeypatch.setattr(memory.llm, "chat", lambda *a, **k: json.dumps(reply))
    assert memory.remember(r, "ana", "pp", 5, "ugh I can't stand Collins") == [{**reply, "chapter": 5}]
    assert memory.remember(r, "ana", "pp", 6, "I really can't stand Collins") == []      # duplicate
    reply = {"character": "Darcy", "feeling": "loves him"}                               # invented
    assert memory.remember(r, "ana", "pp", 6, "what happened next?") == []
    assert memory.recall(r, "ana", "pp", 5) == ["Collins: can't stand him"]
    assert memory.recall(r, "ana", "pp", 4) == []

def test_malformed_model_output_saves_nothing(monkeypatch):
    r = fakeredis.FakeRedis(decode_responses=True)
    for bad in ["not json", "[1]", json.dumps({"character": 1, "feeling": None})]:
        monkeypatch.setattr(memory.llm, "chat", lambda *a, bad=bad, **k: bad)
        assert memory.remember(r, "ana", "pp", 1, "I hate Collins") == []
    assert memory.recall(r, "ana", "pp", 9) == []

def test_extraction_keeps_the_chat_num_ctx(monkeypatch):
    r = fakeredis.FakeRedis(decode_responses=True)
    seen = {}
    monkeypatch.setattr(memory.llm, "chat", lambda *a, **k: seen.update(k) or "{}")
    memory.remember(r, "ana", "pp", 1, "hi")
    assert "num_ctx" not in seen["options"]  # a different num_ctx makes Ollama reload the runner
