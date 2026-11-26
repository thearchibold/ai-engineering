"""Profile: supplier invoices (German or English)."""
import re
from collections import defaultdict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel


# --- Output contract -------------------------------------------------------

class LineItem(BaseModel):
    description: str
    quantity: Decimal
    unit_price: Decimal
    line_total: Decimal
    vat_rate: Decimal          # percent, e.g. 19


class VatEntry(BaseModel):
    rate: Decimal              # percent
    base: Decimal              # net amount taxed at this rate
    amount: Decimal            # VAT amount


class Invoice(BaseModel):
    supplier_name: str
    supplier_address: str
    supplier_vat_id: str
    invoice_number: str
    invoice_date: date
    due_date: date | None = None
    currency: str              # ISO 4217, e.g. "EUR"
    line_items: list[LineItem]
    subtotal: Decimal
    vat: list[VatEntry]
    total: Decimal


SCHEMA = Invoice

# Identifier-like fields that must literally appear in the OCR text.
GROUNDED_FIELDS = ["invoice_number", "supplier_vat_id", "invoice_date", "total"]
# Free-text leaf fields scored with fuzzy matching in the evaluation.
FUZZY_FIELDS = {"supplier_name", "supplier_address", "description"}
# Lists compared after sorting by this key (VAT entries have no natural order).
LIST_SORT_KEYS = {"vat": "rate"}

EXTRACT_PROMPT = """You extract data from a supplier invoice. The invoice text below was \
produced by OCR and may be in German or English.

The text has two parts: a markdown layout (good for tables) and a list of all text lines \
(more complete, but without table structure). Use both.

Rules:
- Use only values that appear in the document. Never invent a value.
- supplier = the company that issued the invoice (letterhead, usually next to its VAT ID). \
It is NOT the recipient listed under "Rechnung an" / "Bill to".
- subtotal = the net total of all lines (Nettobetrag / Subtotal), before VAT. It equals the \
sum of the line totals.
- Numbers: plain decimals with a dot, no thousands separators (1.234,56 → 1234.56).
- Dates: YYYY-MM-DD (26.11.2026 → 2026-11-26).
- VAT rates: percent as a number (19 % → 19).
- currency: ISO code (€ → EUR, £ → GBP).
- vat: one entry per VAT rate with its net base and VAT amount.
- If there is no due date, use null.

Invoice text:
{document}"""


# --- Business checks -------------------------------------------------------

CENT = Decimal("0.01")


def _q(x: Decimal) -> Decimal:
    return x.quantize(CENT, ROUND_HALF_UP)


def _close(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= CENT


def checks(inv: Invoice) -> list[str]:
    """Deterministic rules the model's output must satisfy. Each failure starts with its check id."""
    fails = []
    if not inv.line_items:
        fails.append("line_total: invoice has no line items")
    if inv.total <= 0:
        fails.append(f"total: total {inv.total} must be greater than 0")

    for i, li in enumerate(inv.line_items, 1):
        expected = _q(li.quantity * li.unit_price)
        if not _close(expected, li.line_total):
            fails.append(f"line_total: line {i}: {li.quantity} × {li.unit_price} = {expected} ≠ {li.line_total}")

    lines_sum = sum((li.line_total for li in inv.line_items), Decimal(0))
    if not _close(lines_sum, inv.subtotal):
        fails.append(f"subtotal: sum of lines {lines_sum} ≠ subtotal {inv.subtotal}")

    by_rate: dict[Decimal, Decimal] = defaultdict(Decimal)
    for li in inv.line_items:
        by_rate[li.vat_rate] += li.line_total
    for rate in set(by_rate) - {v.rate for v in inv.vat}:
        fails.append(f"vat_base: lines at {rate}% but no VAT entry for that rate")
    for v in inv.vat:
        if not _close(by_rate.get(v.rate, Decimal(0)), v.base):
            fails.append(f"vat_base: {v.rate}%: lines at this rate sum to {by_rate.get(v.rate, 0)} ≠ base {v.base}")
        expected = _q(v.base * v.rate / 100)
        if not _close(expected, v.amount):
            fails.append(f"vat_amount: {v.rate}% of {v.base} = {expected} ≠ {v.amount}")
    bases = sum((v.base for v in inv.vat), Decimal(0))
    if not _close(bases, inv.subtotal):
        fails.append(f"vat_base: sum of VAT bases {bases} ≠ subtotal {inv.subtotal}")

    expected_total = inv.subtotal + sum((v.amount for v in inv.vat), Decimal(0))
    if not _close(expected_total, inv.total):
        fails.append(f"total: subtotal + VAT = {expected_total} ≠ total {inv.total}")

    if inv.due_date and inv.due_date < inv.invoice_date:
        fails.append(f"due_date: {inv.due_date} is before invoice date {inv.invoice_date}")

    vat_id = "".join(inv.supplier_vat_id.split()).upper()
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{2,12}", vat_id) or (
        vat_id.startswith("DE") and not re.fullmatch(r"DE\d{9}", vat_id)
    ):
        fails.append(f"vat_id: {inv.supplier_vat_id!r} is not a valid EU VAT ID")

    return fails
