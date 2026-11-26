from datetime import date
from decimal import Decimal as D

import pytest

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
