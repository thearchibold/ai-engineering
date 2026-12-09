import io
import json
import random
from pathlib import Path
from datetime import date
from decimal import Decimal as D

import pytest
from PIL import Image

from harness.profiles import list_profiles, load_profile
from harness.normalize import find_dates, find_numbers, norm_text, parse_number, squash


# --- Task 1: normalization -------------------------------------------------

def test_parse_number_both_locales():
    assert parse_number("1.234,56") == D("1234.56")
    assert parse_number("1,234.56") == D("1234.56")
    assert parse_number("1234,56") == D("1234.56")
    assert parse_number("1234.56") == D("1234.56")
    assert parse_number("1.234") == D("1234")       # one sep, 3 digits after → thousands
    assert parse_number("12,5") == D("12.5")        # one sep, 1–2 digits after → decimal
    assert parse_number("€ 1.234,56") == D("1234.56")
    assert parse_number("-12,00") == D("-12.00")
    assert parse_number("abc") is None


def test_find_numbers_in_text():
    assert {D("1234.56"), D("19")} <= find_numbers("Gesamt: 1.234,56 EUR (MwSt. 19 %)")


def test_find_dates_all_forms():
    t = ("26.11.2026 1.2.2026 2026-03-04 05/06/2026 7 November 2026 8 Nov 2026 "
         "November 9, 2026 10. März 2026")
    assert find_dates(t) == {date(2026, 11, 26), date(2026, 2, 1), date(2026, 3, 4), date(2026, 6, 5),
                             date(2026, 11, 7), date(2026, 11, 8), date(2026, 11, 9), date(2026, 3, 10)}


def test_text_normalizers():
    assert norm_text("Musterstr. 1,\nBerlin") == "musterstr. 1 berlin"
    assert squash(" DE 123 456 789 ") == "de123456789"


# --- Task 2: supplier invoice profile ---------------------------------------

def invoice_dict():
    return {
        "supplier_name": "Muster GmbH", "supplier_address": "Hauptstr. 1, 10115 Berlin",
        "supplier_vat_id": "DE123456789", "invoice_number": "RE-2026-0042",
        "invoice_date": "2026-11-26", "due_date": "2026-12-10", "currency": "EUR",
        "line_items": [
            {"description": "Schrauben", "quantity": "10", "unit_price": "1.50", "line_total": "15.00", "vat_rate": "19"},
            {"description": "Buch", "quantity": "1", "unit_price": "20.00", "line_total": "20.00", "vat_rate": "7"}],
        "subtotal": "35.00",
        "vat": [{"rate": "19", "base": "15.00", "amount": "2.85"}, {"rate": "7", "base": "20.00", "amount": "1.40"}],
        "total": "39.25"}


def valid_invoice():   # shared helper, reused by Tasks 4 and 5 tests
    return load_profile("supplier_invoice").SCHEMA.model_validate(invoice_dict())


def test_valid_invoice_passes_checks():
    assert load_profile("supplier_invoice").checks(valid_invoice()) == []


@pytest.mark.parametrize("field,value,check_id", [
    ("subtotal", "36.00", "subtotal"),
    ("total", "40.00", "total"),
    ("supplier_vat_id", "DE12345", "vat_id"),
    ("due_date", "2026-11-01", "due_date"),
])
def test_broken_invoice_fails_named_check(field, value, check_id):
    P = load_profile("supplier_invoice")
    d = invoice_dict(); d[field] = value
    assert any(f.startswith(check_id) for f in P.checks(P.SCHEMA.model_validate(d)))


def test_line_and_vat_checks():
    P = load_profile("supplier_invoice")
    inv = valid_invoice()
    inv.line_items[0].line_total = D("16.00")
    inv.vat[1].amount = D("1.50")
    fails = P.checks(inv)
    assert any(f.startswith("line_total") for f in fails)
    assert any(f.startswith("vat_amount") for f in fails)


def test_profile_loader_rejects_bad_names():
    assert "supplier_invoice" in list_profiles()
    for bad in ["../etc", "Supplier", "nope"]:
        with pytest.raises(ValueError):
            load_profile(bad)


# --- Task 3: synthetic invoice generator -------------------------------------

def test_generated_truth_is_valid_and_consistent():
    from generate import make_invoice
    P = load_profile("supplier_invoice")
    rng = random.Random(1)
    for lang in ["de", "en"] * 20:
        inv = P.SCHEMA.model_validate(make_invoice(rng, lang))
        assert P.checks(inv) == []


def test_generator_is_seeded():
    from generate import make_invoice
    assert make_invoice(random.Random(7), "de") == make_invoice(random.Random(7), "de")


def test_generator_font_has_german_and_currency_glyphs():
    from PIL import Image, ImageDraw
    from generate import _font
    font = _font(20)

    def pixels(ch):
        im = Image.new("L", (40, 40))
        ImageDraw.Draw(im).text((5, 5), ch, font=font, fill=255)
        return im.tobytes()

    missing = pixels("\ue000")                          # private-use char → "missing glyph" box
    for ch in "äöüßÄÖÜ€£":
        assert pixels(ch) != missing, ch


# --- Task 4: pipeline -----------------------------------------------------------

from harness import pipeline  # noqa: E402


def test_strip_grounding():
    t = "<|ref|>title<|/ref|><|det|>[[1,2,3,4]]<|/det|>\n# Rechnung\n<|ref|>text<|/ref|><|det|>[[5,6,7,8]]<|/det|>\nRE-1"
    assert pipeline.strip_grounding(t).split() == ["#", "Rechnung", "RE-1"]


def test_strip_grounding_ollama_format():
    # Ollama drops the special tokens, leaving text followed by its box
    t = "RECHNUNG[[55, 57, 264, 82]]\nUSt-IdNr.DE789658324[[680, 74, 911, 89]]\n294936[[57, 172, 121, 188]]"
    assert pipeline.strip_grounding(t) == "RECHNUNG\nUSt-IdNr.DE789658324\n294936"


def test_ocr_page_runs_both_passes_and_caches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def gen(model, prompt, **kw):
        calls.append(prompt)
        text = "| a | b |" if prompt == pipeline.OCR_MODELS["deepseek-ocr:latest"]["markdown"][1] else "Kelly Inc[[1, 2, 3, 4]]"
        return {"response": text, "total_duration": 1e9, "load_duration": 0}
    monkeypatch.setattr(pipeline.ollama, "generate", gen)
    trace = pipeline._new_trace(Path("x.png"), "supplier_invoice", "pipeline")
    text = pipeline.ocr_page(b"img", trace)
    assert "| a | b |" in text and "Kelly Inc" in text and "[[" not in text
    assert len(calls) == 2 and trace["ocr_cache_hits"] == 0
    assert pipeline.ocr_page(b"img", trace) == text
    assert len(calls) == 2 and trace["ocr_cache_hits"] == 1     # whole page served from cache


def test_load_pages_upright_and_downscaled(tmp_path):
    img = Image.new("RGB", (4000, 3000), "white")
    exif = img.getexif(); exif[0x0112] = 6          # rotate 90° on display
    img.save(tmp_path / "photo.jpg", exif=exif)
    [png] = pipeline.load_pages(tmp_path / "photo.jpg")
    out = Image.open(io.BytesIO(png))
    assert out.size == (1536, 2048)                 # portrait, longest side 2048


def test_load_pages_multipage_pdf(tmp_path):
    pages = [Image.new("RGB", (800, 1000), "white") for _ in range(2)]
    pages[0].save(tmp_path / "two.pdf", "PDF", save_all=True, append_images=pages[1:])
    assert len(pipeline.load_pages(tmp_path / "two.pdf")) == 2


def test_load_pages_unreadable_file_is_value_error(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4 truncated")
    with pytest.raises(ValueError):
        pipeline.load_pages(tmp_path / "bad.pdf")


OCR = "Rechnung RE-2026-0042 USt-IdNr. DE123456789 Datum 26.11.2026 Gesamt 39,25"


def test_validate_rejects_junk():
    P = load_profile("supplier_invoice")
    for raw in ["not json", '{"supplier_name": null}', "Here is the JSON: {}"]:
        data, fails = pipeline.validate(raw, OCR, P)
        assert data is None and fails[0].startswith("schema:")


def test_validate_grounding():
    P = load_profile("supplier_invoice")
    good = valid_invoice().model_dump_json()
    assert pipeline.validate(good, OCR, P)[1] == []
    bad = valid_invoice().model_copy(update={"invoice_number": "RE-2026-0043"}).model_dump_json()
    assert any(f.startswith("grounding:invoice_number") for f in pipeline.validate(bad, OCR, P)[1])


def fake_generate(responses):
    calls = []

    def gen(model, prompt, **kw):
        calls.append(prompt)
        r = responses.pop(0) if model == pipeline.EXTRACT_MODEL else OCR
        return {"response": r, "total_duration": 1e9, "load_duration": 0}
    return gen, calls


def test_retry_then_ok(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "a.png")
    gen, calls = fake_generate(["not json", valid_invoice().model_dump_json()])
    monkeypatch.setattr(pipeline.ollama, "generate", gen)
    monkeypatch.chdir(tmp_path)
    r = pipeline.run_pipeline(tmp_path / "a.png", use_cache=False)
    assert r.status == "ok" and r.trace["attempts"] == 2
    assert "It failed these checks" in calls[-1]
    assert Path(r.trace["trace_path"]).exists()


def test_two_failures_need_review(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "a.png")
    gen, _ = fake_generate(["not json", "still not json"])
    monkeypatch.setattr(pipeline.ollama, "generate", gen)
    monkeypatch.chdir(tmp_path)
    r = pipeline.run_pipeline(tmp_path / "a.png", use_cache=False)
    assert r.status == "needs_review" and r.failed_checks[0].startswith("schema:")


# --- Task 5: evaluation -----------------------------------------------------------

def test_score_rules():
    from harness.evaluate import score
    P = load_profile("supplier_invoice")
    truth = valid_invoice().model_dump(mode="json")
    pred = json.loads(json.dumps(truth))
    pred["supplier_address"] = "Hauptstr. 1\n10115 Berlin"     # fuzzy ok
    pred["vat"].reverse()                                       # matched by rate
    pred["total"] = "39.26"
    s = score(pred, truth, P)
    assert s["supplier_address"] and s["vat[0].amount"] and not s["total"]
    pred["line_items"].pop()
    s = score(pred, truth, P)
    assert not any(v for k, v in s.items() if k.startswith("line_items"))
    assert not any(score(None, truth, P).values())


def test_summarize_rates():
    from harness.evaluate import DocResult, summarize
    t = {"pages": 1, "ocr_cache_hits": 0, "timings": {"load": 0, "ocr": 2, "extract": 1, "validate": 0, "model_load": 0}}
    docs = [DocResult("a", "ok", {"x": True}, t), DocResult("b", "ok", {"x": False}, t),
            DocResult("c", "needs_review", {"x": False}, t), DocResult("d", "needs_review", {"x": True}, t)]
    s = summarize(docs)
    assert (s["doc_accuracy"], s["flag_rate"], s["silent_error_rate"], s["catch_rate"]) == (0.5, 0.5, 0.25, 0.5)
    assert s["sec_per_page"]["ocr"] == 2


# --- Final review fixes --------------------------------------------------------------

def test_grounding_rejects_truncated_id():
    P = load_profile("supplier_invoice")
    short = valid_invoice().model_copy(update={"invoice_number": "RE-2026"}).model_dump_json()
    assert any(f.startswith("grounding:invoice_number") for f in pipeline.validate(short, OCR, P)[1])


def test_grounding_tolerates_spaces_inside_id():
    P = load_profile("supplier_invoice")
    spaced = OCR.replace("DE123456789", "DE 123 456 789")
    assert pipeline.validate(valid_invoice().model_dump_json(), spaced, P)[1] == []


def test_huge_number_is_a_failure_not_a_crash():
    P = load_profile("supplier_invoice")
    d = invoice_dict(); d["line_items"][0]["quantity"] = "1e30"
    data, fails = pipeline.validate(json.dumps(d), OCR, P)
    assert fails and fails[0].startswith("schema:")


def test_empty_invoice_fails_checks():
    P = load_profile("supplier_invoice")
    d = invoice_dict(); d.update(line_items=[], vat=[], subtotal="0", total="0")
    fails = P.checks(P.SCHEMA.model_validate(d))
    assert any(f.startswith("line_total") for f in fails) and any(f.startswith("total") for f in fails)


def test_load_pages_giant_pdf_page_renders_small(tmp_path):
    Image.new("RGB", (1000, 1000), "white").save(tmp_path / "huge.pdf", "PDF", resolution=5)  # 14400 pt page
    [png] = pipeline.load_pages(tmp_path / "huge.pdf")
    assert max(Image.open(io.BytesIO(png)).size) <= pipeline.MAX_SIDE


def test_load_pages_rejects_too_many_pages(tmp_path):
    pages = [Image.new("RGB", (50, 50), "white") for _ in range(pipeline.MAX_PAGES + 1)]
    pages[0].save(tmp_path / "many.pdf", "PDF", save_all=True, append_images=pages[1:])
    with pytest.raises(ValueError, match="pages"):
        pipeline.load_pages(tmp_path / "many.pdf")


def test_load_pages_decompression_bomb_is_value_error(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "big.png")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)   # 10 000 px > 2× limit → bomb error
    with pytest.raises(ValueError):
        pipeline.load_pages(tmp_path / "big.png")
