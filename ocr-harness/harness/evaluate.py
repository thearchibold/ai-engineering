"""Measure against ground truth: per-field accuracy, flags, and silent errors.

A dataset is any folder of <name>.{png,jpg,jpeg,pdf} with a sibling <name>.json holding
the correct answer, so real client invoices plug in the same way as synthetic ones.
"""
import difflib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable

from harness.normalize import norm_text
from harness.profiles import load_profile

SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf"}


@dataclass
class DocResult:
    name: str
    status: str
    correct: dict[str, bool]
    trace: dict

    @property
    def all_correct(self) -> bool:
        return all(self.correct.values())


def _leaf(path: str) -> str:
    return re.sub(r"\[\d+\]", "", path).split(".")[-1]


def _equal(pred, truth, fuzzy: bool) -> bool:
    if pred is None or truth is None:
        return pred is None and truth is None
    if fuzzy:
        return difflib.SequenceMatcher(None, norm_text(str(pred)), norm_text(str(truth))).ratio() >= 0.9
    try:
        return Decimal(str(pred)) == Decimal(str(truth))
    except InvalidOperation:
        return norm_text(str(pred)) == norm_text(str(truth))


def _sorted(items, key: str):
    try:
        return sorted(items, key=lambda i: Decimal(str(i[key])))
    except (InvalidOperation, KeyError, TypeError):
        return items


def score(pred: dict | None, truth: dict, profile) -> dict[str, bool]:
    """Per-field correctness. Keys are paths like 'line_items[0].quantity'."""
    out: dict[str, bool] = {}

    def walk(t, p, path: str) -> None:
        if isinstance(t, dict):
            for k, v in t.items():
                walk(v, p.get(k) if isinstance(p, dict) else None, f"{path}.{k}" if path else k)
        elif isinstance(t, list):
            key = profile.LIST_SORT_KEYS.get(_leaf(path))
            if key:
                t = _sorted(t, key)
                p = _sorted(p, key) if isinstance(p, list) else p
            same_len = isinstance(p, list) and len(p) == len(t)   # count differs → every item wrong
            for i, v in enumerate(t):
                walk(v, p[i] if same_len else None, f"{path}[{i}]")
        else:
            out[path] = _equal(p, t, _leaf(path) in profile.FUZZY_FIELDS)

    walk(truth, pred, "")
    return out


def evaluate(dataset: Path, runner: Callable, profile: str, limit: int | None = None) -> list[DocResult]:
    P = load_profile(profile)
    files = sorted(f for f in dataset.iterdir() if f.suffix.lower() in SUFFIXES and f.with_suffix(".json").exists())
    files = files[:limit] if limit else files
    results = []
    for i, f in enumerate(files, 1):
        r = runner(f, profile)
        truth = json.loads(f.with_suffix(".json").read_text())
        results.append(DocResult(f.name, r.status, score(r.data, truth, P), r.trace))
        print(f"[{i}/{len(files)}] {f.name} {r.status}{'' if results[-1].all_correct else ' (wrong fields)'}",
              flush=True)
    return results


def summarize(docs: list[DocResult]) -> dict:
    n = len(docs)
    wrong = [d for d in docs if not d.all_correct]
    fields: dict[str, list[bool]] = defaultdict(list)
    for d in docs:
        for path, ok in d.correct.items():
            fields[re.sub(r"\[\d+\]", "[]", path)].append(ok)

    pages = sum(d.trace["pages"] for d in docs)
    uncached = sum(d.trace["pages"] - d.trace["ocr_cache_hits"] for d in docs)
    t = defaultdict(float)
    for d in docs:
        for k, v in d.trace["timings"].items():
            t[k] += v
    return {
        "n": n,
        "doc_accuracy": (n - len(wrong)) / n,
        "flag_rate": sum(d.status == "needs_review" for d in docs) / n,
        "silent_error_rate": sum(d.status == "ok" and not d.all_correct for d in docs) / n,
        "catch_rate": sum(d.status == "needs_review" for d in wrong) / len(wrong) if wrong else None,
        "field_accuracy": {k: sum(v) / len(v) for k, v in sorted(fields.items())},
        "sec_per_page": {
            "ocr": t["ocr"] / uncached if uncached else None,    # cached pages would look free
            "extract": t["extract"] / pages,
            "total": (t["load"] + t["ocr"] + t["extract"] + t["validate"] - t["model_load"]) / pages,
        },
        "model_load_seconds": t["model_load"] / n,
    }


def _fmt(v, pct: bool = True) -> str:
    if v is None:
        return "–"
    return f"{v:.0%}" if pct else f"{v:.1f}"


def render_report(summaries: dict[str, dict]) -> str:
    modes = list(summaries)
    head = "| | " + " | ".join(modes) + " |\n|---|" + "---|" * len(modes) + "\n"

    def row(label, get, pct=True):
        return f"| {label} | " + " | ".join(_fmt(get(summaries[m]), pct) for m in modes) + " |\n"

    out = f"# Evaluation report\n\nDocuments: {summaries[modes[0]]['n']}\n\n" + head
    out += row("**Silent error rate** (ok but wrong)", lambda s: s["silent_error_rate"])
    out += row("Catch rate (wrong → flagged)", lambda s: s["catch_rate"])
    out += row("Document accuracy (all fields right)", lambda s: s["doc_accuracy"])
    out += row("Flag rate (needs_review)", lambda s: s["flag_rate"])
    out += row("OCR s/page (uncached pages)", lambda s: s["sec_per_page"]["ocr"], pct=False)
    out += row("Extract s/page", lambda s: s["sec_per_page"]["extract"], pct=False)
    out += row("Total s/page (warm, excl. model load)", lambda s: s["sec_per_page"]["total"], pct=False)
    out += row("Model load s/doc", lambda s: s["model_load_seconds"], pct=False)

    out += "\n## Field accuracy\n\n" + head
    for f in summaries[modes[0]]["field_accuracy"]:
        out += row(f, lambda s, f=f: s["field_accuracy"].get(f))
    return out
