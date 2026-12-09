"""The trace: every model call, tool call and decision of a run, in order.

Printed live as one line per step, saved as runs/<run>/trace.json, rendered by `factory trace`.
"""
import json
import time
from pathlib import Path


def _short(text, n: int = 100) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _line(e: dict) -> str | None:
    """One-line summary of an event; None for events too noisy to print live."""
    k, agent = e["kind"], e.get("agent", "")
    if k == "plan":
        return "foreman → plan: " + " | ".join(e["sub_questions"])
    if k == "checkpoint":
        return f"checkpoint {e['name']}: {e['decision']}"
    if k == "model_call":
        forced = " (forced)" if e.get("forced") else ""
        return f"   · {agent} model call{forced}: {e['seconds']}s, {e['prompt_tokens']}+{e['output_tokens']} tokens"
    if k == "rejected_reply":
        return f"{agent} ✗ invalid reply: {_short(e['error'])}"
    if k == "tool_call":
        args = " ".join(f"{a}={_short(v, 60)!r}" for a, v in e["args"].items())
        return f"{agent} → {e['tool']} {args}"
    if k == "finding_rejected":
        return f"{agent} ✗ finding rejected ({e['reason']}): {_short(e['quote'], 60)!r}"
    if k == "compaction":
        return f"{agent} ⌫ removed {e['removed_chars']} chars of page text from its history"
    if k == "budget":
        return f"⚠ {agent} stopped: {e['what']} budget used up"
    if k == "human":
        return f"human ← {_short(e['question'])}"
    if k == "writer_check":
        return "writer: answer check " + ("passed" if not e["failures"] else f"failed ({len(e['failures'])})")
    if k == "result":
        return f"result: {e['status']}" + (" (budget exhausted)" if e["budget_exhausted"] else "")
    return None


class Trace:
    def __init__(self, run_dir: Path, echo: bool = True):
        self.run_dir, self.echo, self.events = run_dir, echo, []
        self._start = time.monotonic()

    def add(self, kind: str, **data) -> None:
        event = {"t": round(time.monotonic() - self._start, 3), "kind": kind, **data}
        self.events.append(event)
        if self.echo and (line := _line(event)):
            print(line, flush=True)

    def save(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "trace.json"
        path.write_text(json.dumps({"events": self.events}, indent=2, ensure_ascii=False))
        return path


def render(trace_path: Path) -> str:
    """Readable timeline of a saved run: one line per event, plus raw replies and tool results."""
    out = []
    for e in json.loads(trace_path.read_text())["events"]:
        out.append(f"[{e['t']:7.1f}s] {_line(e) or e['kind']}")
        if e["kind"] == "model_call":
            out.append("            reply: " + e["reply"].replace("\n", "\n                   "))
        elif e["kind"] == "tool_call":
            out.append(f"            reason: {e.get('reason', '')}")
            out.append("            result: " + e["result"].replace("\n", "\n                    "))
        elif e["kind"] == "writer_check":
            out += [f"            - {f}" for f in e["failures"]]
    return "\n".join(out)
