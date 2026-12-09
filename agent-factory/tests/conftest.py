"""Test doubles: a scripted model and a fake web, so tests need neither Ollama nor internet."""
import json

import pytest

from factory import ollama
from factory.config import load_factory
from factory.web import WebError


class FakeWeb:
    """Same interface as factory.web.Web."""

    def __init__(self, pages: dict[str, str] | None = None, results: list[dict] | None = None,
                 search_error: str | None = None):
        self.pages, self.results, self.search_error = pages or {}, results or [], search_error

    def search(self, query: str) -> list[dict]:
        if self.search_error:
            raise WebError(self.search_error)
        return self.results

    def read(self, url: str) -> str:
        if url not in self.pages:
            raise WebError(f"cannot fetch {url}")
        return self.pages[url]


@pytest.fixture
def fake_chat(monkeypatch):
    """script([reply, ...]) → the model returns these replies in order; returns the recorded calls."""
    def script(replies: list) -> list[dict]:
        queue, calls = list(replies), []

        def chat(model, messages, format=None, think=None, options=None, timeout=600):
            calls.append({"model": model, "messages": [dict(m) for m in messages], "format": format})
            assert queue, "fake_chat: the code made more model calls than scripted"
            reply = queue.pop(0)
            content = reply if isinstance(reply, str) else json.dumps(reply)
            return {"message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 10, "eval_count": 5}

        monkeypatch.setattr(ollama, "chat", chat)
        return calls
    return script


@pytest.fixture
def make_run(tmp_path):
    def make(pages=None, results=None, human=None, search_error=None):
        from factory.agent import Run
        from factory.trace import Trace
        return Run(cfg=load_factory(), web=FakeWeb(pages, results, search_error),
                   trace=Trace(tmp_path, echo=False), run_dir=tmp_path, human=human or (lambda p: ""))
    return make
