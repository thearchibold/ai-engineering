"""The factory's definition (factory.yaml): which agents exist, their prompts, models and budgets."""
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

REQUIRED_AGENTS = ("foreman", "researcher", "writer")


class _Strict(BaseModel):
    # A typo ("page: 2") must fail loudly; silently keeping the default would make an
    # experiment look like it had no effect.
    model_config = ConfigDict(extra="forbid")


class AgentDef(_Strict):
    prompt: str
    model: str | None = None          # None → the factory's default model
    think: bool = False               # qwen3 thinking mode
    num_ctx: int = 8192
    max_turns: int = 6
    max_assignments: int | None = None   # foreman only


class Budgets(_Strict):
    run_seconds: int = 900
    searches: int = 8
    pages: int = 10


class Checkpoints(_Strict):
    approve_plan: bool = True


class Factory(_Strict):
    model: str = "qwen3:4b"
    budgets: Budgets = Budgets()
    checkpoints: Checkpoints = Checkpoints()
    agents: dict[str, AgentDef]

    def model_for(self, agent: str) -> str:
        return self.agents[agent].model or self.model


def load_factory(path: Path = Path("factory.yaml")) -> Factory:
    try:
        factory = Factory.model_validate(yaml.safe_load(path.read_text()))
    except (OSError, yaml.YAMLError, ValidationError) as e:
        raise ValueError(f"invalid factory file {path}: {e}") from e
    missing = [a for a in REQUIRED_AGENTS if a not in factory.agents]
    if missing:
        raise ValueError(f"{path} is missing agents: {', '.join(missing)}")
    unknown = [a for a in factory.agents if a not in REQUIRED_AGENTS]
    if unknown:     # the code runs exactly these three roles
        raise ValueError(f"{path} has unknown agents: {', '.join(unknown)} (roles: {', '.join(REQUIRED_AGENTS)})")
    return factory
