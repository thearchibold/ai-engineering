"""CLI: python -m harness run | eval | serve"""
import argparse
import json
import sys
from pathlib import Path

from harness.ollama import OllamaError


def cmd_run(args) -> None:
    from harness.pipeline import run_pipeline
    r = run_pipeline(args.file, args.profile, use_cache=not args.no_cache)
    print(json.dumps({"status": r.status, "data": r.data, "failed_checks": r.failed_checks,
                      "trace_path": r.trace["trace_path"]}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(prog="harness")
    sub = ap.add_subparsers(required=True)

    run = sub.add_parser("run", help="extract one invoice")
    run.add_argument("file", type=Path)
    run.add_argument("--profile", default="supplier_invoice")
    run.add_argument("--no-cache", action="store_true", help="re-run OCR even if cached")
    run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    try:
        args.func(args)
    except (OllamaError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
