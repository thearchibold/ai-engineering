import pytest
from pathlib import Path

from factory.config import load_factory


def test_repo_factory_yaml_is_valid():
    f = load_factory(Path("factory.yaml"))
    assert set(f.agents) >= {"foreman", "researcher", "writer"}
    assert f.model_for("researcher") == "qwen3:4b"
    assert f.agents["foreman"].max_turns == 8 and f.agents["foreman"].max_assignments == 5
    assert f.budgets.searches == 8 and f.budgets.pages == 10 and f.budgets.run_seconds == 900


def test_per_agent_model_override(tmp_path):
    p = tmp_path / "f.yaml"
    p.write_text("agents:\n  foreman: {prompt: a, model: big}\n  researcher: {prompt: b}\n  writer: {prompt: c}\n")
    f = load_factory(p)
    assert f.model_for("foreman") == "big" and f.model_for("writer") == "qwen3:4b"


def test_missing_agent_is_readable_error(tmp_path):
    p = tmp_path / "f.yaml"
    p.write_text("agents:\n  foreman: {prompt: a}\n")
    with pytest.raises(ValueError, match="researcher"):
        load_factory(p)


ROLES = "  foreman: {prompt: a}\n  writer: {prompt: c}\n"


@pytest.mark.parametrize("text,bad", [
    ("budgets: {page: 2}\nagents:\n" + ROLES + "  researcher: {prompt: b}\n", "page"),   # typo for pages
    ("agents:\n" + ROLES + "  researcher: {prompt: b, max_turn: 1}\n", "max_turn"),
    ("agents:\n" + ROLES + "  researcher: {prompt: b}\n  critic: {prompt: d}\n", "critic"),  # no code runs it
])
def test_typos_are_readable_errors(tmp_path, text, bad):
    p = tmp_path / "f.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match=bad):
        load_factory(p)
