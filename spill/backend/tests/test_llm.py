import httpx
from engine import llm

def test_chat_sends_think_false_and_ctx(monkeypatch):
    seen = {}
    def fake_post(url, json, timeout):
        seen.update(url=url, body=json)
        return httpx.Response(200, json={"message": {"content": "hi"}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    assert llm.chat([{"role": "user", "content": "x"}], format={"type": "object"}) == "hi"
    assert seen["url"].endswith("/api/chat")
    assert seen["body"]["think"] is False and seen["body"]["stream"] is False
    assert seen["body"]["options"]["num_ctx"] == 8192
    assert seen["body"]["format"] == {"type": "object"}
