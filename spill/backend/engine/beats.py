"""Beat sheets and openers: the teacher model writes, code checks."""
import json
import re
from typing import Iterable, Literal

from engine import constants as C
from engine import guard, llm

_OPTS = {"num_ctx": 8192, "temperature": 0.3}
_STR = {"type": "string"}
_SHEET = {"type": "object", "required": ["summary", "beats"], "properties": {
    "summary": _STR,
    "beats": {"type": "array", "minItems": 3, "maxItems": 12, "items": {
        "type": "object", "required": ["what", "who", "quote", "juicy"], "properties": {
            "what": _STR, "who": {"type": "array", "items": _STR}, "quote": _STR,
            "juicy": {"type": "boolean"}}}}}}
_OPENERS = {"type": "object", "required": ["openers"], "properties": {
    "openers": {"type": "array", "minItems": 3, "maxItems": 3, "items": {
        "type": "object", "required": ["text", "actions"], "properties": {
            "text": _STR,
            "actions": {"type": "array", "minItems": 3, "maxItems": 3, "items": _STR}}}}}}

_SHEET_PROMPT = (
    "Turn this book text into a beat sheet. Give a one-paragraph summary and {count} beats in story order. "
    "Each beat: what happens, who is in it (names exactly as written in the text), one short verbatim "
    "quote copied from the text (or an empty string), and juicy=true if it is gossip-worthy. "
    "Use only what the text says."
)
_OPENER_PROMPTS = {
    "chapter": (
        "Write 3 different 'did you hear...' teases of this chapter's beats, as a gossiping friend. "
        "Name no one who isn't introduced yet and reveal no beat. For each, give 3 short actions: "
        "questions the tease makes the friend want to ask."),
    "book": (
        "Write 3 different suspenseful 'sit down, you need to hear this' back-cover set-ups from these "
        "first chapters: who, where, what's wrong, and one unanswered hook. Never reveal a later twist. "
        "For each, give 3 short actions: questions the set-up makes the friend want to ask."),
}


def _name_in(name: str, text: str) -> bool:
    # ponytail: regex name match, case-sensitive (proper nouns), whitespace-flexible for wrapped lines; no aliases or nicknames, add an alias list if teachers use them
    pat = r"\s+".join(re.escape(w) for w in name.split())
    return bool(pat) and re.search(rf"(?<!\w){pat}(?!\w)", text) is not None


def _norm(s: str) -> str:
    return re.sub(r"\W+", "", s.lower())


def quote_in(quote: str, text: str) -> bool:
    return _norm(quote) in _norm(text)


def _blank(sheet: dict, text: str) -> dict:
    return {**sheet, "beats": [{**b, "quote": b["quote"] if quote_in(b["quote"], text) else ""}
                               for b in sheet["beats"]]}


def check_sheet(sheet: dict, text: str) -> dict | None:
    for b in sheet["beats"]:
        for name in b["who"]:
            if not _name_in(name, text):
                return None
    return _blank(sheet, text)


def parts(text: str, max_words: int | None = None) -> list[str]:
    # ponytail: paragraph-only splitting; one oversized paragraph becomes its own part and may exceed the teacher context. Split on sentences if that bites.
    max_words = max_words or C.TEACHER_WORDS
    out, cur, n = [], [], 0
    for p in (p for p in re.split(r"\n\s*\n", text) if p.strip()):
        w = len(p.split())
        if cur and n + w > max_words:
            out.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        out.append("\n\n".join(cur))
    return out


def _ask(system: str, user: str, schema: dict) -> dict:
    return json.loads(llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                               model=C.TEACHER, format=schema, options=_OPTS))


def _sheet_for(text: str, count: str) -> tuple[dict, bool]:
    last = {"summary": "", "beats": []}
    # ponytail: retries repeat the same prompt with no feedback about what failed; feed the bad names back if retries keep failing
    for _ in range(3):
        try:
            raw = _ask(_SHEET_PROMPT.format(count=count), text, _SHEET)
            checked = check_sheet(raw, text)
            if checked:
                return checked, False
            last = _blank(raw, text)
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            continue
    return last, True


def beat_sheet(text: str) -> tuple[dict, bool]:
    chunks = parts(text)
    # ponytail: the schema allows 3-12 per call but the prompt asks 6-12 for a whole chapter, 3-8 per part when split; tune to the teacher's output
    count = "6-12" if len(chunks) == 1 else "3-8"
    results = [_sheet_for(p, count) for p in chunks]
    return ({"summary": " ".join(s["summary"] for s, _ in results),
             "beats": [b for s, _ in results for b in s["beats"]]},
            any(f for _, f in results))


def introduced(chapters: list[dict]) -> dict[str, int]:
    first: dict[str, int] = {}
    for ch in sorted(chapters, key=lambda c: c["n"]):
        for b in ch["beats"]:
            for name in b["who"]:
                first.setdefault(name, ch["n"])
    return first


def openers(kind: Literal["book", "chapter"], material: str, characters: Iterable[str],
            allowed: Iterable[str]) -> tuple[list[dict], bool]:
    characters, allowed = list(characters), list(allowed)
    last: list[dict] = []
    for _ in range(3):
        try:
            ops = _ask(_OPENER_PROMPTS[kind], material, _OPENERS)["openers"]
            said = " ".join(o["text"] + " " + " ".join(o["actions"]) for o in ops)
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        last = ops
        if not guard.leaks(said, characters, allowed):
            return ops, False
    return last, True
