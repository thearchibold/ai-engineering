"""Locale-aware parsing of numbers, dates and text (German + English invoices).

Used in two places: grounding checks (does the extracted value really appear in
the OCR text?) and scoring (is the prediction equal to the ground truth?).
"""
import re
from datetime import date
from decimal import Decimal, InvalidOperation


def parse_number(s: str) -> Decimal | None:
    """'1.234,56', '1,234.56', '1234,56', '€ 12,5' → Decimal. None if no number."""
    t = re.sub(r"[^\d.,-]", "", s)
    negative = t.startswith("-")
    t = t.replace("-", "").strip(".,")
    if not re.search(r"\d", t):
        return None
    if "." in t and "," in t:
        # Both present: the rightmost one is the decimal separator.
        dec = "." if t.rfind(".") > t.rfind(",") else ","
        t = t.replace("," if dec == "." else ".", "").replace(dec, ".")
    elif "." in t or "," in t:
        sep = "." if "." in t else ","
        # A single separator followed by 1–2 digits is decimal; otherwise thousands.
        if t.count(sep) == 1 and re.search(rf"\{sep}\d{{1,2}}$", t):
            t = t.replace(sep, ".")
        else:
            t = t.replace(sep, "")
    try:
        n = Decimal(t)
    except InvalidOperation:
        return None
    return -n if negative else n


def find_numbers(text: str) -> set[Decimal]:
    found = (parse_number(m) for m in re.findall(r"-?\d[\d.,]*\d|\d", text))
    return {n for n in found if n is not None}


_EN = ["january", "february", "march", "april", "may", "june", "july",
       "august", "september", "october", "november", "december"]
_DE = ["januar", "februar", "märz", "april", "mai", "juni", "juli",
       "august", "september", "oktober", "november", "dezember"]
MONTHS = {name: i + 1 for names in (_EN, _DE) for i, name in enumerate(names)}
MONTHS |= {name[:3]: i + 1 for names in (_EN, _DE) for i, name in enumerate(names)}
MONTHS["maerz"] = 3

_W = r"([A-Za-zÄÖÜäöü]+)"
_DATE_PATTERNS = [  # (regex, function mapping groups → (year, month, day))
    (r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", lambda d, m, y: (y, m, d)),
    (r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda y, m, d: (y, m, d)),
    (r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", lambda d, m, y: (y, m, d)),  # day-first (EU)
    (rf"\b(\d{{1,2}})\.?\s+{_W}\.?\s+(\d{{4}})\b", lambda d, m, y: (y, m, d)),
    (rf"\b{_W}\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", lambda m, d, y: (y, m, d)),
]


def _month(m: str) -> int | None:
    return int(m) if m.isdigit() else MONTHS.get(m.casefold())


def find_dates(text: str) -> set[date]:
    out = set()
    for pattern, order in _DATE_PATTERNS:
        for groups in re.findall(pattern, text):
            y, m, d = order(*groups)
            month = _month(m)
            if month is None:
                continue
            try:
                out.add(date(int(y), month, int(d)))
            except ValueError:
                pass  # e.g. 31.02.2026
    return out


def norm_text(s: str) -> str:
    """For fuzzy text comparison: casefold, commas/newlines → space, collapse whitespace."""
    return " ".join(re.sub(r"[,\n]", " ", s).casefold().split())


def squash(s: str) -> str:
    """For substring grounding: casefold and drop all whitespace."""
    return "".join(s.casefold().split())
