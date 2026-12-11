"""A friend's opinions about characters, tagged by chapter so jumping back doesn't leak later ones."""

import json
import re

from engine import constants as C
from engine import llm

SCHEMA = {"type": "object", "required": ["character", "feeling"],
          "properties": {"character": {"type": "string"}, "feeling": {"type": "string"}}}
EXTRACT = """From one message about a book, copy two things if the reader states an opinion about a character, otherwise leave both empty.
character: the character's name, as written in the message.
feeling: the reader's feeling about them, in a few words.
Questions and plot talk are not opinions. Examples:
"What happens next?" -> character: "", feeling: ""
"Ugh, I can't stand Collins." -> character: "Collins", feeling: "can't stand him"
"Elizabeth is so brave, I adore her" -> character: "Elizabeth", feeling: "adores her, brave\""""


def _key(user: str, book_id: str) -> str:
    return f"memory:{user}:{book_id}"


def _saved(r, user: str, book_id: str) -> list[dict]:
    return [json.loads(m) for m in r.lrange(_key(user, book_id), 0, -1)]


def remember(r, user: str, book_id: str, chapter: int, message: str) -> list[dict]:
    """Save the opinion in one message, if there is a grounded, new one; return what was saved."""
    raw = llm.chat([{"role": "system", "content": EXTRACT}, {"role": "user", "content": message}],
                   model=C.MODEL, format=SCHEMA, options={"temperature": 0, "num_ctx": 2048})
    try:
        got = json.loads(raw)
        character, feeling = got["character"].strip(), got["feeling"].strip()
    except (ValueError, KeyError, TypeError, AttributeError):
        return []  # malformed model output: save nothing
    # Grounded: the character must be in the message and the feeling must share a word with it.
    said = set(re.findall(r"[a-z]{4,}", message.lower()))
    if not (character and feeling and character.casefold() in message.casefold()
            and set(re.findall(r"[a-z]{4,}", feeling.lower())) & said):
        return []
    pair = (character.casefold(), feeling.casefold())
    if any((m["character"].casefold(), m["feeling"].casefold()) == pair for m in _saved(r, user, book_id)):
        return []
    memory = {"character": character, "feeling": feeling, "chapter": chapter}
    r.rpush(_key(user, book_id), json.dumps(memory))
    return [memory]


def recall(r, user: str, book_id: str, chapter: int) -> list[str]:
    """'<character>: <feeling>' for memories from chapters up to `chapter`."""
    return [f"{m['character']}: {m['feeling']}" for m in _saved(r, user, book_id) if m["chapter"] <= chapter]
