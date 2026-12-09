import sys
from pathlib import Path

import pytest

from factory import __main__ as cli
from factory import evaluate as ev
from factory.config import load_factory
from factory.evaluate import evaluate, recall
from factory.factory import RunResult
from factory.ollama import OllamaError


def test_recall():
    assert recall("Verified Access needs no VPN", ["verified access", "no vpn", "zero trust"]) == pytest.approx(2 / 3)
    assert recall("anything", []) == 1.0


def test_cli_ollama_down(monkeypatch):
    def down(*a, **k):
        raise OllamaError("cannot reach Ollama at http://localhost:11434")
    monkeypatch.setattr(cli, "run_task", down)
    monkeypatch.setattr(sys, "argv", ["factory", "run", "q", "--yes"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == "error: cannot reach Ollama at http://localhost:11434"


def test_evaluate_report(monkeypatch, tmp_path):
    scores = {"findings_proposed": 2, "findings_accepted": 1, "answer_check_passed": True, "model_calls": 8,
              "prompt_tokens": 900, "output_tokens": 120, "searches": 1, "pages": 1, "seconds": 42.0}
    seen = {}

    def fake_run(task, cfg, web, **kw):
        seen.update(kw)
        return RunResult("ok", "Verified Access needs no VPN [1].", [], [], False, scores, tmp_path)
    monkeypatch.setattr(ev, "run_task", fake_run)
    q = tmp_path / "q.yaml"
    q.write_text("- question: What is Verified Access?\n  facts: [no vpn]\n")
    report = evaluate(q, load_factory(), web=None, runs_dir=tmp_path)
    assert seen["yes"] is True
    assert "| 1.00 |" in report and "| ok |" in report and "What is Verified Access?" in report


def test_cli_run_prints_scores(monkeypatch, capsys, tmp_path):
    scores = {"model_calls": 8, "assignments": 2}
    monkeypatch.setattr(cli, "run_task", lambda *a, **k: RunResult("ok", "A [1].", [], [], False, scores, tmp_path))
    monkeypatch.setattr(sys, "argv", ["factory", "run", "q", "--yes"])
    cli.main()
    out = capsys.readouterr().out
    assert "model_calls: 8" in out and "assignments: 2" in out
