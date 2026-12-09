"""Synthetic supplier invoices with ground truth.

    uv run python generate.py --n 50 --seed 1 [--out data/synthetic]

Writes inv_0001.png (or .pdf) + inv_0001.json per invoice. Same seed → same files.
Synthetic invoices are cleaner than real ones: scores on them are optimistic.
"""
import argparse
import io
import json
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from faker import Faker
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FAKERS = {"de": Faker("de_DE"), "en": Faker("en_GB")}
CENT = Decimal("0.01")

PRODUCTS = {
    "de": ["Schrauben M6 (100 Stk.)", "Kupferrohr 15 mm", "Dichtungsring", "Kabelbinder", "Wandfarbe weiß 10 l",
           "Montagearbeiten", "Anfahrtspauschale", "Druckerpapier A4", "Fachbuch Elektrotechnik", "Kaffeebohnen 1 kg",
           "Werkzeugkoffer", "Silikon transparent", "Steckdose Unterputz", "Fliesenkleber 25 kg", "Wartungsvertrag"],
    "en": ["Copper pipe 15 mm", "Screws M6 (100 pcs)", "Cable ties", "Installation labour", "Call-out fee",
           "Printer paper A4", "Coffee beans 1 kg", "Toolbox", "Sealant clear", "Maintenance contract",
           "Wall paint white 10 l", "LED panel 60x60", "Tile adhesive 25 kg"],
}
# English invoices come from other EU suppliers: (country code, VAT ID maker, VAT rate)
EN_SUPPLIERS = [
    ("NL", lambda r: f"NL{r.randrange(10**9):09d}B01", 21),
    ("IE", lambda r: f"IE{r.randrange(10**7):07d}{r.choice('ABCDEFGHW')}", 23),
    ("AT", lambda r: f"ATU{r.randrange(10**8):08d}", 20),
    ("BE", lambda r: f"BE0{r.randrange(10**9):09d}", 21),
]

LABELS = {
    "de": dict(title="Rechnung", number="Rechnungsnummer", date="Rechnungsdatum", due="Fällig am",
               vat_id="USt-IdNr.", to="Rechnung an", desc="Beschreibung", qty="Menge", price="Einzelpreis",
               amount="Betrag", rate="MwSt.", net="Nettobetrag", vat_line="zzgl. MwSt. {rate} % auf {base}",
               total="Gesamtbetrag"),
    "en": dict(title="Invoice", number="Invoice No.", date="Invoice Date", due="Due Date", vat_id="VAT No.",
               to="Bill to", desc="Description", qty="Qty", price="Unit Price", amount="Amount", rate="VAT",
               net="Subtotal", vat_line="VAT {rate}% on {base}", total="Total"),
}


def _q(x: Decimal) -> Decimal:
    return x.quantize(CENT, ROUND_HALF_UP)


# --- Ground truth ----------------------------------------------------------

def make_invoice(rng: random.Random, lang: str) -> dict:
    fake = FAKERS[lang]
    fake.seed_instance(rng.getrandbits(32))
    inv_date = date(2026, 1, 1) + timedelta(days=rng.randrange(330))

    if lang == "de":
        address = f"{fake.street_address()}, {fake.postcode()} {fake.city()}"
        vat_id = f"DE{rng.randrange(10**8, 10**9):09d}"
        number = rng.choice([f"RE-{inv_date.year}-{rng.randrange(1, 9999):04d}", f"{rng.randrange(10**5, 10**6)}"])
        currency = "EUR"
        mixed = rng.random() < 0.3
        rates = [19, 7] if mixed else [rng.choice([19, 19, 19, 7])]
    else:
        address = fake.address().replace("\n", ", ")
        _, make_id, rate = rng.choice(EN_SUPPLIERS)
        vat_id = make_id(rng)
        number = f"INV-{rng.randrange(1, 99999):05d}"
        currency = rng.choice(["EUR", "EUR", "GBP"])
        rates = [rate]

    items = []
    for desc in rng.sample(PRODUCTS[lang], rng.randint(1, 8)):
        qty = Decimal(rng.randint(1, 20)) if rng.random() < 0.7 else Decimal(rng.randint(5, 200)) / 10
        price = Decimal(rng.randint(50, 50000)) / 100
        items.append({"description": desc, "quantity": qty, "unit_price": price,
                      "line_total": _q(qty * price), "vat_rate": Decimal(rng.choice(rates))})
    if len(rates) == 2 and len({i["vat_rate"] for i in items}) == 1 and len(items) > 1:
        items[-1]["vat_rate"] = Decimal(7 if items[0]["vat_rate"] == 19 else 19)  # make mixed really mixed

    subtotal = sum((i["line_total"] for i in items), Decimal(0))
    vat = []
    for rate in sorted({i["vat_rate"] for i in items}, reverse=True):
        base = sum((i["line_total"] for i in items if i["vat_rate"] == rate), Decimal(0))
        vat.append({"rate": rate, "base": base, "amount": _q(base * rate / 100)})
    total = subtotal + sum((v["amount"] for v in vat), Decimal(0))

    due = None if rng.random() < 0.2 else inv_date + timedelta(days=rng.choice([14, 30]))
    return _to_json({
        "supplier_name": fake.company(), "supplier_address": address, "supplier_vat_id": vat_id,
        "invoice_number": number, "invoice_date": inv_date, "due_date": due, "currency": currency,
        "line_items": items, "subtotal": subtotal, "vat": vat, "total": total,
    }) # pyright: ignore[reportReturnType]


def _to_json(obj):
    """Same shape as Invoice.model_dump(mode='json'): Decimals and dates as strings."""
    if isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json(v) for v in obj]
    if isinstance(obj, (Decimal, date)):
        return str(obj) if isinstance(obj, Decimal) else obj.isoformat()
    return obj


# --- Rendering -------------------------------------------------------------

def _money(x: str, lang: str, currency: str = "") -> str:
    s = f"{Decimal(x):,.2f}"
    if lang == "de":
        s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    sym = {"EUR": "€", "GBP": "£"}.get(currency, "")
    return f"{s} {sym}".strip() if lang == "de" else f"{sym}{s}"


def _num(x: str, lang: str) -> str:
    s = str(Decimal(x).normalize()) if "." in x else x
    return s.replace(".", ",") if lang == "de" else s


def _date(iso: str, lang: str) -> str:
    d = date.fromisoformat(iso)
    return d.strftime("%d.%m.%Y") if lang == "de" else f"{d.day} {d.strftime('%b')} {d.year}"


# Pillow's built-in font lacks umlauts and €/£, so use a system TrueType font.
# One font family per layout for visual variety; DejaVu as the Linux fallback.
FONTS = [
    ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    ["/System/Library/Fonts/Supplemental/Georgia.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
    ["/System/Library/Fonts/Supplemental/Courier New.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
]


def _font(size: int, layout: int = 0) -> ImageFont.FreeTypeFont:
    for path in FONTS[layout]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise SystemExit(f"no font with umlauts found; tried {FONTS[layout]}")


def render(invoice: dict, lang: str, layout: int, rng: random.Random) -> Image.Image:
    """Draw the invoice on an A4 page at 150 DPI. layout: 0 classic, 1 boxed, 2 compact."""
    L, inv, cur = LABELS[lang], invoice, invoice["currency"]
    W, H, M = 1240, 1754, 90
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    base = 22 if layout != 2 else 19
    f, fb, fbig = _font(base, layout), _font(base + 2, layout), _font(base * 2, layout)

    def text(x, y, s, font=f, right=False):
        d.text((x - d.textlength(s, font=font) if right else x, y), s, font=font, fill="black")

    fake = FAKERS[lang]
    fake.seed_instance(rng.getrandbits(32))
    recipient = [fake.company(), fake.street_address(), f"{fake.postcode()} {fake.city()}"]
    supplier = [inv["supplier_name"], inv["supplier_address"]]
    meta = [(L["number"], inv["invoice_number"]), (L["date"], _date(inv["invoice_date"], lang))]
    if inv["due_date"]:
        meta.append((L["due"], _date(inv["due_date"], lang)))
    vat_id_line = f"{L['vat_id']} {inv['supplier_vat_id']}"

    if layout == 0:      # supplier top-left, title + meta right
        text(M, M, supplier[0], fbig)
        text(M, M + 60, supplier[1]); text(M, M + 90, vat_id_line)
        text(W - M, M, L["title"], fbig, right=True)
        for i, (k, v) in enumerate(meta):
            text(W - M, M + 70 + i * 30, f"{k}: {v}", right=True)
        y = 330
    elif layout == 1:    # title top-left, supplier block right, meta in one row
        text(M, M, L["title"].upper(), fbig)
        for i, s in enumerate(supplier + [vat_id_line]):
            text(W - M, M + i * 30, s, fb if i == 0 else f, right=True)
        y = 260
        for i, (k, v) in enumerate(meta):
            text(M + i * 360, y, k, fb); text(M + i * 360, y + 30, v)
        y = 360
    else:                # compact: supplier one line, VAT ID in footer
        text(M, M, f"{supplier[0]} · {supplier[1]}", fb)
        text(M, M + 50, L["title"], fbig)
        text(M, M + 110, "   ".join(f"{k}: {v}" for k, v in meta))
        text(M, H - M, vat_id_line)
        y = 270

    text(M, y, L["to"], fb)
    for i, s in enumerate(recipient):
        text(M, y + 32 + i * 28, s)
    y += 180

    cols = [M, M + 540, M + 680, M + 860, W - M]  # desc | qty | price | rate | amount(right)
    heads = [L["desc"], L["qty"], L["price"], L["rate"], L["amount"]]
    if layout == 1:
        d.rectangle([M - 10, y - 8, W - M + 10, y + 34], fill=(225, 225, 225))
    for i, h in enumerate(heads):
        text(cols[i], y, h, fb, right=(i == 4))
    y += 44
    if layout != 2:
        d.line([M - 10, y - 6, W - M + 10, y - 6], fill="black", width=2)
    for li in inv["line_items"]:
        row = [li["description"], _num(li["quantity"], lang), _money(li["unit_price"], lang),
               f"{_num(li['vat_rate'], lang)} %", _money(li["line_total"], lang)]
        for i, s in enumerate(row):
            text(cols[i], y, s, right=(i == 4))
        y += 36
        if layout == 1:
            d.line([M - 10, y - 6, W - M + 10, y - 6], fill=(160, 160, 160))
    if layout == 1:
        d.rectangle([M - 10, y - 44 - 36 * len(inv["line_items"]) - 8, W - M + 10, y - 6], outline="black")

    y += 30
    rows = [(L["net"], _money(inv["subtotal"], lang, cur))]
    for v in inv["vat"]:
        rows.append((L["vat_line"].format(rate=_num(v["rate"], lang), base=_money(v["base"], lang)),
                     _money(v["amount"], lang, cur)))
    rows.append((L["total"], _money(inv["total"], lang, cur)))
    for i, (k, v) in enumerate(rows):
        bold = i == len(rows) - 1
        text(W - M - 280, y, k, fb if bold else f, right=True)
        text(W - M, y, v, fb if bold else f, right=True)
        y += 36
    return img


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Imitate scans and phone photos: rotation, blur, noise, JPEG artefacts, low contrast."""
    if rng.random() < 0.4:
        img = img.rotate(rng.uniform(-2, 2), resample=Image.BICUBIC, fillcolor="white") # type: ignore
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.4:
        noise = Image.frombytes("L", img.size, rng.randbytes(img.width * img.height)).convert("RGB")
        img = Image.blend(img, noise, rng.uniform(0.04, 0.10))
    if rng.random() < 0.4:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(40, 70))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if rng.random() < 0.4:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 0.9))
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for i in range(1, args.n + 1):
        lang = "de" if rng.random() < 0.8 else "en"
        inv = make_invoice(rng, lang)
        img = degrade(render(inv, lang, rng.randrange(3), rng), rng)
        name = f"inv_{i:04d}"
        if rng.random() < 0.2:
            img.save(args.out / f"{name}.pdf", "PDF", resolution=150)
        else:
            img.save(args.out / f"{name}.png")
        (args.out / f"{name}.json").write_text(json.dumps(inv, indent=2, ensure_ascii=False))
    print(f"wrote {args.n} invoices to {args.out}")


if __name__ == "__main__":
    main()
