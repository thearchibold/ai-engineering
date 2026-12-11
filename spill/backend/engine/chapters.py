import re
from pathlib import Path

import pymupdf

MIN_WORDS = 200
MIN_CHAPTERS = 3
# ponytail: roman-only form also matches all-caps lines like MIX/CIVIL; tighten to valid numerals or require a blank line before if it bites
HEADING = re.compile(r"(?m)^\s*((?i:chapter\s+([ivxlcdm]+|\d+|[a-z-]+)\b.*)|[IVXLCDM]+\.?)\s*$")


def _keep(chs: list[dict]) -> list[dict]:
    # ponytail: fixed 200-word floor also drops genuinely short chapters; make it relative to the median chapter if that matters
    return [c for c in chs if len(c["text"].split()) >= MIN_WORDS]


def split_text(text: str) -> list[dict]:
    start, end = re.search(r"\*\*\* START OF[^\n]*", text), re.search(r"\*\*\* END OF[^\n]*", text)
    if start and end and start.end() < end.start():
        text = text[start.end():end.start()]
    marks = list(HEADING.finditer(text))
    chs = [
        {"title": m.group(1).strip(), "text": text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else None].strip()}
        for i, m in enumerate(marks)
    ]
    return _keep(chs)


def chapters_from_toc(toc: list[list], pages: list[str]) -> list[dict]:
    top = min(t[0] for t in toc)
    # ponytail: page granularity; entries sharing a page are merged under the first title (reflowed EPUBs), so real sub-page chapters are lost. Split on anchors for finer cuts
    by_page: dict[int, str] = {}
    for level, title, page in sorted((t for t in toc if t[0] == top and t[2] >= 1), key=lambda t: t[2]):
        by_page.setdefault(page, title)
    entries = [(title, page) for page, title in by_page.items()]
    chs = []
    for i, (title, page) in enumerate(entries):
        end = entries[i + 1][1] if i + 1 < len(entries) else len(pages) + 1
        chs.append({"title": title.strip(), "text": "\n".join(pages[page - 1: end - 1]).strip()})
    return _keep(chs)


def load_chapters(path: Path) -> list[dict]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".txt":
        chs = split_text(path.read_text(errors="replace"))
    elif ext in (".epub", ".pdf"):
        with pymupdf.open(path) as doc:
            pages = [p.get_text() for p in doc]
            toc = doc.get_toc() if ext == ".epub" else []
        # ponytail: PDFs ignore their outline (often absent or noisy); pass doc.get_toc() too if PDFs prove well-bookmarked
        chs = chapters_from_toc(toc, pages) if toc else []
        if len(chs) < MIN_CHAPTERS:
            chs = split_text("\n".join(pages))
    else:
        raise ValueError(f"unsupported file type: {path.suffix}")
    if len(chs) < MIN_CHAPTERS:
        raise ValueError(f"found {len(chs)} chapters in {path.name}; need at least {MIN_CHAPTERS}")
    return chs
