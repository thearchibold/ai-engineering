"""The harness: invoice file → validated JSON, or needs_review with reasons.

    load → ocr (deepseek-ocr or glm-ocr) → extract (qwen3, schema-constrained) → validate → retry once → result

Every model call is recorded in a trace written to runs/.
"""
import hashlib
import io
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
from PIL import Image, ImageOps
from pydantic import ValidationError

from harness import ollama
from harness.normalize import find_dates, find_numbers, squash
from harness.profiles import load_profile

DEFAULT_OCR_MODEL = "deepseek-ocr:latest"
EXTRACT_MODEL = "qwen3:4b"
# OCR passes per page for each selectable OCR model: pass name → (heading, prompt).
# The extraction model gets every pass, each under its heading.
OCR_MODELS = {
    # Two passes, because each alone loses something (measured on synthetic invoices):
    # - "markdown" keeps table structure but often drops header/footer text (supplier, VAT ID);
    # - "lines" (grounding mode) finds more text but returns loose words with boxes, no table rows.
    "deepseek-ocr:latest": {
        "markdown": ("Layout (markdown)", "<image>\nConvert the document to markdown."),
        "lines": ("All text lines", "<image>\n<|grounding|>OCR this image."),
    },
    # One pass keeps header, table rows and footer (checked on synthetic invoices).
    "glm-ocr:latest": {"text": ("Text", "Text Recognition:")},
}
MAX_SIDE = 2048      # longest image side sent to OCR
MAX_PAGES = 20       # invoices are short; anything longer is probably the wrong file
PDF_DPI = 200
RUNS_DIR = Path("runs")
CACHE_DIR = Path("cache/ocr")


@dataclass
class Result:
    status: Literal["ok", "needs_review"]
    data: dict | None
    failed_checks: list[str]
    trace: dict


# --- Stage 1: load ---------------------------------------------------------

def _to_png(img: Image.Image) -> bytes:
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def load_pages(path: Path) -> list[bytes]:
    """Input normalization: any PNG/JPG/PDF → upright RGB PNG pages, longest side ≤ MAX_SIDE.

    Bounded at the trust boundary: at most MAX_PAGES pages, each PDF page rendered straight
    at ≤ MAX_SIDE pixels, and Pillow's decompression-bomb guard turned into a readable error.
    """
    try:
        if path.suffix.lower() != ".pdf":
            return [_to_png(ImageOps.exif_transpose(Image.open(path)))]   # phone photos carry rotation in EXIF
        pdf = pdfium.PdfDocument(path)
        if not 1 <= len(pdf) <= MAX_PAGES:
            raise ValueError(f"{path.name} has {len(pdf)} pages; expected 1–{MAX_PAGES} pages")
        pages = []
        for page in pdf:   # one page at a time, so memory stays bounded
            scale = min(PDF_DPI / 72, MAX_SIDE / max(page.get_size()))
            pages.append(_to_png(page.render(scale=scale).to_pil()))  # type: ignore  # float scale is fine
        return pages
    except (pdfium.PdfiumError, OSError, Image.DecompressionBombError) as e:
        raise ValueError(f"cannot read file {path.name}: {e}") from e


# --- Tracing helpers -------------------------------------------------------

def _new_trace(path: Path, profile: str, mode: str, ocr_model: str = DEFAULT_OCR_MODEL) -> dict:
    return {"file": str(path), "profile": profile, "mode": mode, "ocr_model": ocr_model, "started_at": datetime.now().isoformat(),
            "pages": 0, "ocr_cache_hits": 0, "calls": [], "ocr_text": "", "attempts": 0,
            "status": None, "failed_checks": [],
            "timings": {"load": 0.0, "ocr": 0.0, "extract": 0.0, "validate": 0.0, "model_load": 0.0}}


@contextmanager
def _stage(trace: dict, name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        trace["timings"][name] += time.perf_counter() - start


def _call(trace: dict, stage: str, model: str, prompt: str, **kwargs) -> str:
    """Every model call goes through here, so every prompt and raw response lands in the trace."""
    start = time.perf_counter()
    resp = ollama.generate(model, prompt, **kwargs)
    load_s = resp.get("load_duration", 0) / 1e9
    trace["timings"]["model_load"] += load_s
    trace["calls"].append({"stage": stage, "model": model, "prompt": prompt, "response": resp["response"],
                           "seconds": round(time.perf_counter() - start, 3), "load_seconds": round(load_s, 3)})
    return resp["response"]


# --- Stage 2: OCR ----------------------------------------------------------

def strip_grounding(text: str) -> str:
    """Drop DeepSeek-OCR's layout boxes, keep the text.

    Raw model format: <|ref|>type<|/ref|><|det|>[[box]]<|/det|>. Through Ollama the special
    tokens are removed, leaving 'text[[x1, y1, x2, y2]]'. Handle both.
    """
    text = re.sub(r"<\|ref\|>.*?<\|/ref\|>\s*<\|det\|>.*?<\|/det\|>", "", text, flags=re.S)
    text = re.sub(r"<\|/?(ref|det)\|>", "", text)
    text = re.sub(r"\[\[[\d,\s]+\]\]", "", text)
    return text.strip()


def _ocr_pass(image: bytes, model: str, name: str, trace: dict, use_cache: bool) -> tuple[str, bool]:
    """Cache the expensive stage: same image + model + prompt → same text, no model call."""
    prompt = OCR_MODELS[model][name][1]
    key = hashlib.sha256(image + model.encode() + prompt.encode()).hexdigest()
    cached = CACHE_DIR / f"{key}.md"
    if use_cache and cached.exists():
        return cached.read_text(), True
    text = strip_grounding(_call(trace, f"ocr:{name}", model, prompt, images=[image]))
    if use_cache:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text)
    return text, False


def ocr_page(image: bytes, trace: dict, use_cache: bool = True, model: str = DEFAULT_OCR_MODEL) -> str:
    passes = [(heading, *_ocr_pass(image, model, name, trace, use_cache))
              for name, (heading, _) in OCR_MODELS[model].items()]
    if all(hit for _, _, hit in passes):
        trace["ocr_cache_hits"] += 1
    return "\n\n".join(f"### {heading}\n{text}" for heading, text, _ in passes)


def ocr_document(pages: list[bytes], trace: dict, use_cache: bool = True, model: str = DEFAULT_OCR_MODEL) -> str:
    return "\n\n---\n\n".join(ocr_page(p, trace, use_cache, model) for p in pages)


def check_ocr_model(model: str) -> None:
    if model not in OCR_MODELS:
        raise ValueError(f"unknown OCR model: {model}; choose one of {', '.join(OCR_MODELS)}")


# --- Stage 3: extract ------------------------------------------------------

def extract(ocr_text: str, profile, trace: dict, previous: tuple[str, list[str]] | None = None) -> str:
    """Constrained decoding: Ollama's `format` forces output that matches the profile's JSON schema."""
    prompt = profile.EXTRACT_PROMPT.format(document=ocr_text)
    if previous:   # retry with error feedback
        raw, fails = previous
        prompt += (f"\n\nYour previous answer:\n{raw}\n\nIt failed these checks:\n"
                   + "\n".join(f"- {f}" for f in fails) + "\nFix them using only the document text.")
    return _call(trace, "extract", EXTRACT_MODEL, prompt, format=profile.SCHEMA.model_json_schema(),
                 think=False, options={"num_ctx": 8192})


# --- Stage 4: validate -----------------------------------------------------

def _contains_token(value: str, text: str) -> bool:
    """Whole-token match, tolerant of OCR spaces inside the value ('DE 123 456 789').

    A plain substring test would accept a truncated ID: 'RE-2026' inside 'RE-2026-0042'.
    """
    chars = squash(value)
    if not chars:
        return False
    pattern = r"\s*".join(re.escape(c) for c in chars)
    return re.search(rf"(?<![\w-]){pattern}(?![\w-])", text) is not None


def grounding(doc, ocr_text: str, fields: list[str]) -> list[str]:
    """Arithmetic can't catch a misread ID. Require key values to literally appear in the OCR text."""
    numbers, dates, text = find_numbers(ocr_text), find_dates(ocr_text), ocr_text.casefold()
    fails = []
    for field in fields:
        value = getattr(doc, field)
        if value is None:
            continue
        if isinstance(value, date):
            found = value in dates
        elif isinstance(value, Decimal):
            found = value in numbers
        else:
            found = _contains_token(str(value), text)
        if not found:
            fails.append(f"grounding:{field}: '{value}' not found in OCR text")
    return fails


def validate(raw: str, ocr_text: str, profile) -> tuple[dict | None, list[str]]:
    """Never trust model output: parse against the schema, then run the profile's checks and grounding."""
    try:
        doc = profile.SCHEMA.model_validate_json(raw)
    except ValidationError as e:
        err = e.errors()[0]
        loc = ".".join(str(x) for x in err["loc"])
        return None, [f"schema: {loc + ': ' if loc else ''}{err['msg']}"]
    try:
        fails = profile.checks(doc) + grounding(doc, ocr_text, profile.GROUNDED_FIELDS)
    except ArithmeticError as e:    # e.g. quantity=1e30 overflows Decimal.quantize
        return None, [f"schema: number out of range ({type(e).__name__})"]
    return doc.model_dump(mode="json"), fails


# --- Orchestration ---------------------------------------------------------

def _finish(trace: dict, data: dict | None, fails: list[str]) -> Result:
    """Escalate instead of guessing: any remaining failure → needs_review."""
    status = "needs_review" if fails else "ok"
    trace.update(status=status, failed_checks=fails)
    trace["timings"] = {k: round(v, 3) for k, v in trace["timings"].items()}
    RUNS_DIR.mkdir(exist_ok=True)
    suffix = "" if trace["mode"] == "pipeline" else f"-{trace['mode']}"
    out = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{Path(trace['file']).stem}{suffix}.json"
    trace["trace_path"] = str(out)
    out.write_text(json.dumps(trace, indent=2, ensure_ascii=False))
    return Result(status, data, fails, trace)


def run_pipeline(path: Path, profile: str = "supplier_invoice", use_cache: bool = True,
                 ocr_model: str = DEFAULT_OCR_MODEL) -> Result:
    check_ocr_model(ocr_model)
    P = load_profile(profile)
    trace = _new_trace(path, profile, "pipeline", ocr_model)
    with _stage(trace, "load"):
        pages = load_pages(path)
    trace["pages"] = len(pages)
    with _stage(trace, "ocr"):
        ocr_text = ocr_document(pages, trace, use_cache, ocr_model)
    trace["ocr_text"] = ocr_text

    raw, fails, data = "", [], None
    for attempt in (1, 2):
        with _stage(trace, "extract"):
            raw = extract(ocr_text, P, trace, previous=(raw, fails) if attempt == 2 else None)
        with _stage(trace, "validate"):
            data, fails = validate(raw, ocr_text, P)
        trace["attempts"] = attempt
        if not fails:
            break
    return _finish(trace, data, fails)


def run_baseline(path: Path, profile: str = "supplier_invoice", ocr_model: str = DEFAULT_OCR_MODEL) -> Result:
    """Approach A, kept to measure what the extra stages buy: the OCR model asked for JSON directly.

    Same validation as the pipeline (grounding uses the cached OCR text), but no retry.
    """
    check_ocr_model(ocr_model)
    P = load_profile(profile)
    trace = _new_trace(path, profile, "baseline", ocr_model)
    with _stage(trace, "load"):
        pages = load_pages(path)
    trace["pages"] = len(pages)
    with _stage(trace, "ocr"):
        ocr_text = ocr_document(pages, trace, model=ocr_model)
    trace["ocr_text"] = ocr_text
    prompt = (("<image>\n" if ocr_model.startswith("deepseek") else "")   # DeepSeek-OCR's image tag
              + "Extract this invoice as JSON matching this schema:\n"
              + json.dumps(P.SCHEMA.model_json_schema()))
    with _stage(trace, "extract"):
        raw = _call(trace, "extract", ocr_model, prompt, images=[pages[0]])
    with _stage(trace, "validate"):
        data, fails = validate(raw, ocr_text, P)
    trace["attempts"] = 1
    return _finish(trace, data, fails)
