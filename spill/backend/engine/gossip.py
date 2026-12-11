"""Gossip prompt assembly: what the chat model sees. Pure functions; the turn formats are pinned
(the fine-tuning data reuses them exactly)."""

import json

from engine import constants as C


def next_burst(beats: list[dict], start: int) -> int:
    """Exclusive end: up to and including the first juicy beat, at most 3 beats."""
    end = min(start + 3, len(beats))
    for i in range(start, end):
        if beats[i]["juicy"]:
            return i + 1
    return end


def story_so_far(book: dict, chapter: int) -> str:
    prior = [c for c in book["chapters"] if c["n"] < chapter][-C.STORY_CHAPTERS:]
    return "\n".join(f"Chapter {c['n']}: {c['summary']}" for c in prior) or "(this is the first chapter)"


def system_prompt(book: dict, chapter: int) -> str:
    return (f"{C.SYSTEM}\n\nThe book: {book['title']} by {book['author']}.\n"
            f"The story so far:\n{story_so_far(book, chapter)}")


def spill_turn(chapter: int, beats: list[dict], start: int, end: int,
               friend: str | None = None, recap: str | None = None) -> str:
    out = f"[spill] Chapter {chapter}, beats {start + 1}–{end} of {len(beats)}:\n{json.dumps(beats[start:end])}"
    if recap:
        out += f"\nFirst, recap in one line where we left off: {recap}"
    if friend:
        out += f'\n[friend] "{friend}"'
    out += ("\nThat's the end of the chapter: wrap it up." if end == len(beats)
            else "\nStop on a hook: there's more to come.")
    return out


def friend_turn(text: str, passages: list[dict], memories: list[str]) -> str:
    out = ""
    if memories:
        out += f"You remember about your friend: {'; '.join(memories)}\n"
    if passages:
        out += "Passages from earlier chapters:\n"
        out += "\n".join(f"[Chapter {p['chapter']}] {p['text']}" for p in passages) + "\n"
    return out + f'[friend] "{text}"'


def trim(history: list[dict], budget: int | None = None) -> list[dict]:
    budget = C.HISTORY_CHARS if budget is None else budget
    kept = list(history)
    while sum(len(m["content"]) for m in kept) > budget:
        i = next((i for i, m in enumerate(kept) if m["kind"] in ("friend", "reply")), None)
        if i is None:
            break
        # a friend goes with the reply after it; an orphan reply goes alone
        n = 2 if kept[i]["kind"] == "friend" and i + 1 < len(kept) and kept[i + 1]["kind"] == "reply" else 1
        del kept[i:i + n]
    return kept


def build_messages(book: dict, chapter: int, history: list[dict], extra: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(book, chapter)}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in trim(history)]
    if extra:
        msgs.append({"role": "user", "content": extra})
    return msgs


def allowed_names(book: dict, chapter: int, told_until: int) -> set[str]:
    names = {n for n, c in book["introduced"].items() if c < chapter}
    cur = next((c for c in book["chapters"] if c["n"] == chapter), None)
    for b in (cur["beats"][:told_until] if cur else []):
        names.update(b["who"])
    return names
