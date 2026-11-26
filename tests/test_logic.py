from datetime import date
from decimal import Decimal as D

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
