"""One agent loop for every role.

An agent = instructions + history + tools. Each turn: send the history to the model, get
back ONE action as JSON (constrained by a schema), run that tool, append the result,
repeat — until a tool says "done" or a budget runs out. The roles (foreman, researcher)
differ only in prompt, action schema, tools and budget.
"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, model_validator

from factory import ollama
from factory.config import Factory
from factory.trace import Trace


class Finding(BaseModel):
    claim: str
    quote: str
    url: str


@dataclass
class Run:
    """Everything shared by the agents of one run: config, web, trace, budgets used, findings."""
    cfg: Factory
    web: Any                      # factory.web.Web, or a fake in tests
    trace: Trace
    run_dir: Path
    human: Callable[[str], str]
    started: float = field(default_factory=time.monotonic)
    searches: int = 0
    pages: int = 0
    assignments: int = 0
    model_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    proposed: int = 0
    findings: list[Finding] = field(default_factory=list)
    page_text: dict[str, str] = field(default_factory=dict)

    def time_left(self) -> float:
        return self.cfg.budgets.run_seconds - (time.monotonic() - self.started)

    def budget_line(self) -> str:
        b, max_assign = self.cfg.budgets, self.cfg.agents["foreman"].max_assignments
        parts = [f"{b.searches - self.searches} searches", f"{b.pages - self.pages} pages"]
        if max_assign is not None:
            parts.append(f"{max_assign - self.assignments} assignments")
        return "Budget left: " + ", ".join(parts + [f"{max(0, int(self.time_left()))} s"])


# --- Action schemas -----------------------------------------------------------
# `reason` comes first, so the model writes why before it writes what.
# Flat objects (no oneOf unions) keep Ollama's schema-to-grammar conversion simple;
# the per-tool required arguments are checked here instead.

REQUIRED_ARGS = {"assign": ("worker", "instruction"), "ask_human": ("question",),
                 "search": ("query",), "read": ("url",)}


class _Action(BaseModel):
    @model_validator(mode="after")
    def _required_args(self):
        missing = [a for a in REQUIRED_ARGS.get(self.tool, ()) if not getattr(self, a).strip()]
        if missing:
            raise ValueError(f"tool '{self.tool}' needs: {', '.join(missing)}")
        return self


class Plan(BaseModel):
    reason: str
    sub_questions: list[str] = Field(min_length=1, max_length=5)


class ForemanAction(_Action):
    reason: str
    tool: Literal["assign", "ask_human", "finish"]
    worker: str = ""
    instruction: str = ""
    question: str = ""


class ResearcherAction(_Action):
    reason: str
    tool: Literal["search", "read", "done"]
    query: str = ""
    url: str = ""


class FindingDraft(BaseModel):
    claim: str
    quote: str


class PageFindings(BaseModel):
    reason: str
    findings: list[FindingDraft]


# --- Calling the model ------------------------------------------------------------

class StepFailed(Exception):
    """The model gave two invalid replies in a row."""


M = TypeVar("M", bound=BaseModel)


def _call(run: Run, agent: str, messages: list[dict], format: dict | None, forced: bool) -> str:
    a = run.cfg.agents[agent]
    start = time.perf_counter()
    resp = ollama.chat(run.cfg.model_for(agent), messages, format=format, think=a.think,
                       options={"num_ctx": a.num_ctx})
    reply = resp["message"]["content"]
    p, o = resp.get("prompt_eval_count", 0), resp.get("eval_count", 0)
    run.model_calls += 1
    run.prompt_tokens += p
    run.output_tokens += o
    run.trace.add("model_call", agent=agent, forced=forced, messages=list(messages), reply=reply,
                  seconds=round(time.perf_counter() - start, 2), prompt_tokens=p, output_tokens=o)
    return reply


def _first_error(e: ValidationError) -> str:
    err = e.errors()[0]
    loc = ".".join(str(x) for x in err["loc"])
    return f"{loc + ': ' if loc else ''}{err['msg']}"


def ask(run: Run, agent: str, messages: list[dict], schema: type[M], forced: bool = False) -> M:
    """Constrained decoding (Ollama `format`) + validation; an invalid reply gets one retry."""
    attempt = list(messages)          # the failed exchange doesn't stay in the agent's history
    error = ""
    for _ in range(2):
        reply = _call(run, agent, attempt, schema.model_json_schema(), forced)
        try:
            return schema.model_validate_json(reply)
        except ValidationError as e:
            error = _first_error(e)
            run.trace.add("rejected_reply", agent=agent, reply=reply, error=error)
            attempt += [{"role": "assistant", "content": reply},
                        {"role": "user", "content": f"Your reply was invalid: {error}. Reply again with valid JSON."}]
    raise StepFailed(f"{agent} gave two invalid replies; last error: {error}")


def ask_text(run: Run, agent: str, messages: list[dict]) -> str:
    """Free-text reply. qwen3 can leak its reasoning into the text even with think=false
    (seen live: '…reasoning…</think> answer'); keep only what follows the last </think>.
    The trace keeps the raw reply. Schema-constrained calls can't leak: the grammar forbids it."""
    return _call(run, agent, messages, None, False).rpartition("</think>")[2].strip()


# --- The loop ---------------------------------------------------------------------

@dataclass
class ToolResult:
    text: str                                            # what the agent sees
    done: bool = False                                   # ends the agent's loop
    force: type[BaseModel] | None = None                 # the next reply must match this schema
    on_forced: Callable[[Run, BaseModel], str] | None = None   # handles that reply, returns feedback
    compact_to: str | None = None                        # then replace this result in the history


Tool = Callable[[Run, BaseModel], ToolResult]


def run_agent(run: Run, agent: str, messages: list[dict], action_model: type[BaseModel],
              tools: dict[str, Tool]) -> tuple[list[dict], bool]:
    """Run one agent until a tool returns done=True (→ True) or a limit stops it (→ False)."""
    for _ in range(run.cfg.agents[agent].max_turns):
        if run.time_left() <= 0:
            run.trace.add("budget", agent=agent, what="run_seconds")
            return messages, False
        try:
            action = ask(run, agent, messages, action_model)
        except StepFailed:
            return messages, False
        messages.append({"role": "assistant", "content": action.model_dump_json()})
        tool = tools.get(action.tool)
        result = tool(run, action) if tool else ToolResult(f"error: tool '{action.tool}' is not available")
        args = {k: v for k, v in action.model_dump(exclude={"reason", "tool"}).items() if v}
        run.trace.add("tool_call", agent=agent, tool=action.tool, args=args, reason=action.reason,
                      result=result.text[:500])
        messages.append({"role": "user",
                         "content": f"Tool result ({action.tool}):\n{result.text}\n\n{run.budget_line()}"})

        if result.force:              # the code, not the model, decides what this turn is for
            try:
                reply = ask(run, agent, messages, result.force, forced=True)
            except StepFailed:
                reply = None
            feedback = result.on_forced(run, reply) if reply and result.on_forced else "No findings recorded."
            if result.compact_to:     # context compaction: drop the page, keep what was learned
                run.trace.add("compaction", agent=agent, removed_chars=len(messages[-1]["content"]))
                messages[-1] = {"role": "user", "content": result.compact_to}
            if reply:
                messages.append({"role": "assistant", "content": reply.model_dump_json()})
            messages.append({"role": "user", "content": feedback})

        if result.done:
            return messages, True
    return messages, False
