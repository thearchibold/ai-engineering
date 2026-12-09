"""CLI: python -m harness run | eval | serve"""
import argparse
import json
import sys
from pathlib import Path

from harness.ollama import OllamaError


def cmd_run(args) -> None:
    from harness.pipeline import run_pipeline
    r = run_pipeline(args.file, args.profile, use_cache=not args.no_cache, ocr_model=args.ocr_model)
    print(json.dumps({"status": r.status, "data": r.data, "failed_checks": r.failed_checks,
                      "trace_path": r.trace["trace_path"]}, indent=2, ensure_ascii=False))


def cmd_eval(args) -> None:
    from datetime import datetime
    from functools import partial
    from harness.evaluate import evaluate, render_report, summarize
    from harness.pipeline import run_baseline, run_pipeline
    runners = {"pipeline": partial(run_pipeline, ocr_model=args.ocr_model)}
    if args.baseline:
        runners["baseline"] = partial(run_baseline, ocr_model=args.ocr_model)
    summaries = {}
    for mode, runner in runners.items():   # all of one mode, then the next
        print(f"== {mode}")
        summaries[mode] = summarize(evaluate(args.dataset, runner, args.profile, args.limit))
    report = render_report(summaries)
    out = Path("reports") / f"{datetime.now():%Y%m%d-%H%M%S}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report)
    print(f"\nOCR model: {args.ocr_model}\n" + report + f"\nwritten to {out}")


def cmd_serve(args) -> None:
    import uvicorn
    from harness.server import create_app
    uvicorn.run(create_app(), host=args.host, port=args.port)


def main() -> None:
    from harness.pipeline import DEFAULT_OCR_MODEL, OCR_MODELS
    ocr_model = dict(default=DEFAULT_OCR_MODEL, choices=list(OCR_MODELS), help="OCR model (default: %(default)s)")
    ap = argparse.ArgumentParser(prog="harness")
    sub = ap.add_subparsers(required=True)

    run = sub.add_parser("run", help="extract one invoice")
    run.add_argument("file", type=Path)
    run.add_argument("--profile", default="supplier_invoice")
    run.add_argument("--no-cache", action="store_true", help="re-run OCR even if cached")
    run.add_argument("--ocr-model", **ocr_model)
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="score against ground truth")
    ev.add_argument("dataset", type=Path)
    ev.add_argument("--profile", default="supplier_invoice")
    ev.add_argument("--baseline", action="store_true", help="also run the one-step baseline")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--ocr-model", **ocr_model)
    ev.set_defaults(func=cmd_eval)

    srv = sub.add_parser("serve", help="start the HTTP API")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    try:
        args.func(args)
    except (OllamaError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
