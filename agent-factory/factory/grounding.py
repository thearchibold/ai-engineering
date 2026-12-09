"""Grounding: code, not the model, decides what counts as supported by a source.

- a finding's quote must literally appear on the page it came from;
- every sentence of the answer must cite a finding that exists.
"""
import re
import unicodedata

MIN_QUOTE_CHARS = 20     # shorter quotes ("AWS") match almost any page and prove nothing

CITE = r"\[(\d+(?:\s*,\s*\d+)*)\]"
CITES_AFTER_STOP = re.compile(r"([.!?])((?:\s*\[\d+(?:\s*,\s*\d+)*\])+)")   # "Foo.[1]" or "Foo. [1]"
ONLY_CITES = re.compile(r"(?:\[\d+(?:\s*,\s*\d+)*\]\s*)+")


def squash(text: str) -> str:
    """Normalize for matching: unicode forms, case, curly quotes, whitespace runs."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("‘’“”", "''\"\""))
    return re.sub(r"\s+", " ", text).strip()


def quote_on_page(quote: str, page: str) -> bool:
    q = squash(quote)
    return len(q) >= MIN_QUOTE_CHARS and q in squash(page)


def _sentences(answer: str) -> list[str]:
    """Split into sentences. A line break always ends a sentence, and a citation written
    after the full stop is moved before it, so it can't spill over onto the next sentence."""
    # ponytail: regex sentence split; "e.g. x" splits early and flags a false uncited
    # sentence. Upgrade: a proper sentence tokenizer.
    out: list[str] = []
    for line in answer.splitlines():
        line = re.sub(r"^(?:[-*]|\d+\.)\s+", "", line.strip())
        if not line or line.startswith("#"):
            continue
        line = CITES_AFTER_STOP.sub(r"\2\1", line)          # "Foo. [1]" → "Foo [1]."
        for frag in re.split(r"(?<=[.!?])\s+", line):
            frag = frag.strip()
            if out and ONLY_CITES.fullmatch(frag):            # "[1]" alone on its line
                out[-1] += " " + frag
            elif frag:
                out.append(frag)
    return out


def check_answer(answer: str, n_findings: int) -> list[str]:
    """Failures of the citation rules; an empty list means the answer passes."""
    # ponytail: checks that each sentence cites a real finding, not that the finding
    # supports it. Upgrade: word overlap with the finding's quote, then a model as judge.
    sentences = _sentences(answer)
    if not sentences:
        return ["empty answer"]
    fails, unknown = [], []
    for s in sentences:
        cites = re.findall(CITE, s)
        if not cites:
            fails.append(f"uncited sentence: '{s}'")
        for group in cites:
            for n in (int(x) for x in group.split(",")):
                if not 1 <= n <= n_findings and n not in unknown:
                    unknown.append(n)
    return fails + [f"unknown citation: [{n}]" for n in unknown]
