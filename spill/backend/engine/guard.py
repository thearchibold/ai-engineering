"""Name guard: keep the model from naming characters who haven't appeared yet."""
import re
from typing import AsyncIterator, Callable, Iterable

_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
_TITLES = {"Mr", "Mrs", "Miss", "Ms", "Dr", "Lady", "Lord", "Sir", "Madam", "The", "Aunt", "Uncle"}


def split_sentences(buf: str) -> tuple[list[str], str]:
    sentences, pos = [], 0
    for m in _END.finditer(buf):
        if m.group().startswith(".") and re.search(r"\b(?:Mr|Mrs|Ms|Dr|St)$", buf[:m.start()]):
            continue  # "Mr. Bennet" is not a sentence end
        sentences.append(buf[pos:m.end()].strip())
        pos = m.end()
    return sentences, buf[pos:].lstrip()


def _name_words(names: Iterable[str]) -> set[str]:
    words = {w for n in names for w in re.split(r"[ .]", n)}
    return {w for w in words if len(w) >= 2 and w[0].isupper() and w not in _TITLES}


# ponytail: shared surnames (Mr. Bennet vs Elizabeth Bennet) pass once one is allowed; nicknames aren't caught; a per-character alias list if that matters.
def leaks(text: str, characters: Iterable[str], allowed: Iterable[str]) -> list[str]:
    hidden = _name_words(characters) - _name_words(allowed)
    return sorted(w for w in hidden if re.search(rf"\b(?:{re.escape(w)}|{re.escape(w.upper())})\b", text))


async def _sentences(stream: AsyncIterator[str]) -> AsyncIterator[str]:
    """Sentences from a stream; always closes the stream when done, stopped or failed."""
    buf = ""
    try:
        async for piece in stream:
            sents, buf = split_sentences(buf + piece)
            for s in sents:
                yield s
        if buf.strip():
            yield buf.strip()
    finally:
        if hasattr(stream, "aclose"):
            await stream.aclose()


async def guarded(
    make_stream: Callable[[str | None, str], AsyncIterator[str]],
    characters: Iterable[str],
    allowed: Iterable[str],
) -> AsyncIterator[str]:
    characters, allowed = list(characters), list(allowed)
    released: list[str] = []
    bad: list[str] = []
    sents = _sentences(make_stream(None, ""))
    try:
        async for s in sents:
            bad = leaks(s, characters, allowed)
            if bad:
                break
            released.append(s)
            yield s
    finally:
        await sents.aclose()
    if not bad:
        return
    note = f"Don't mention {', '.join(bad)} yet: they haven't appeared in the story."
    sents = _sentences(make_stream(note, " ".join(released)))
    try:
        async for s in sents:
            if not leaks(s, characters, allowed):
                yield s
    finally:
        await sents.aclose()
