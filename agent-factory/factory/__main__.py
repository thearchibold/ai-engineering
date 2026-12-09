"""CLI: factory run | eval | trace"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

from factory.config import load_factory
from factory.factory import Aborted, run_task
from factory.ollama import OllamaError
from factory.web import Web


def cmd_run(args) -> None:
    r = run_task(args.question, load_factory(args.config), Web(mode="live"), yes=args.yes)
    print(f"\n=== Answer ({r.status}{', budget exhausted' if r.budget_exhausted else ''}) ===\n")
    print(r.answer or "(no answer)")
    if r.sources:
        print("\nSources:\n" + "\n".join(f"[{i}] {f.url}" for i, f in enumerate(r.sources, 1)))
    if r.failures:
        print("\nNeeds review:\n" + "\n".join(f"- {f}" for f in r.failures))
    print("\nScores: " + ", ".join(f"{k}: {v}" for k, v in r.scores.items()))
    print(f"Trace: {r.run_dir / 'trace.json'}")


def cmd_eval(args) -> None:
    from factory.evaluate import evaluate
    web = Web(mode="live" if args.refresh else "replay")
    report = evaluate(args.questions, load_factory(args.config), web, args.limit)
    out = Path("reports") / f"{datetime.now():%Y%m%d-%H%M%S}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report)
    print("\n" + report + f"\nwritten to {out}")


def cmd_trace(args) -> None:
    from factory.trace import render
    print(render(args.run_dir / "trace.json"))


def main() -> None:
    ap = argparse.ArgumentParser(prog="factory")
    sub = ap.add_subparsers(required=True)

    run = sub.add_parser("run", help="research one question")
    run.add_argument("question")
    run.add_argument("--yes", action="store_true", help="skip the plan checkpoint; no human questions")
    run.add_argument("--config", type=Path, default=Path("factory.yaml"))
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="score the factory on a question set")
    ev.add_argument("questions", type=Path)
    ev.add_argument("--refresh", action="store_true", help="re-fetch the web instead of replaying the cache")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--config", type=Path, default=Path("factory.yaml"))
    ev.set_defaults(func=cmd_eval)

    tr = sub.add_parser("trace", help="print the timeline of a past run")
    tr.add_argument("run_dir", type=Path)
    tr.set_defaults(func=cmd_trace)

    args = ap.parse_args()
    try:
        args.func(args)
    except (OllamaError, ValueError, OSError) as e:
        sys.exit(f"error: {e}")
    except Aborted:
        sys.exit("aborted")


if __name__ == "__main__":
    main()
