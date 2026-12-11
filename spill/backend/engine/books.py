"""Owner's CLI: prepare a book (Mac), index it (server), and the spoiler-safe search the chat uses."""

import argparse
import hashlib
import json
import re
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, FieldCondition, Filter, FilterSelector, HasIdCondition, MatchValue,
                                   PointStruct, Range, VectorParams)

from engine import constants as C, beats, chapters, llm

vector = QdrantClient(host=C.QDRANT_HOST, port=C.QDRANT_PORT)  # lazy: no connection until used
CHUNK_WORDS, OVERLAP_WORDS, EMBED_BATCH = 120, 20, 64


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _check_id(book_id: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", book_id):
        raise ValueError(f"bad book id: {book_id!r}")
    return book_id


def prepare(path: Path, title: str, author: str, book_id: str | None = None) -> Path:
    book_id = _check_id(book_id or slug(title))
    chs = [{"n": n, **c} for n, c in enumerate(chapters.load_chapters(path), 1)]
    flagged: list[str] = []
    for ch in chs:
        print(f"beats: chapter {ch['n']}/{len(chs)} {ch['title']}")
        sheet, bad = beats.beat_sheet(ch["text"])
        ch["summary"], ch["beats"] = sheet["summary"], sheet["beats"]
        if bad:
            flagged.append(f"chapter {ch['n']} beat sheet")
    intro = beats.introduced(chs)
    everyone = list(intro)

    def known(upto: int) -> list[str]:
        return [name for name, n in intro.items() if n <= upto]

    for ch in chs:
        print(f"openers: chapter {ch['n']}/{len(chs)}")
        ch["openers"], bad = beats.openers("chapter", json.dumps(ch["beats"]), everyone, known(ch["n"]))
        if bad:
            flagged.append(f"chapter {ch['n']} openers")
    material = "\n\n".join(f"{c['summary']}\n{json.dumps(c['beats'])}" for c in chs[:3])
    book_openers, bad = beats.openers("book", material, everyone, known(3))
    if bad:
        flagged.append("book openers")
    book = {"id": book_id, "title": title, "author": author, "introduced": intro,
            "openers": book_openers, "flagged": flagged, "chapters": chs}
    out = C.BOOKS / book_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "indexed").unlink(missing_ok=True)
    (out / "book.json").write_text(json.dumps(book, indent=2))
    for f in flagged:
        print(f"FLAGGED, hand-fix book.json: {f}")
    return out / "book.json"


def _chunks(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = CHUNK_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, max(len(words) - OVERLAP_WORDS, 1), step)]


def _digest(book_id: str) -> str:
    return hashlib.sha256((C.BOOKS / book_id / "book.json").read_bytes()).hexdigest()


def _is(book_id: str) -> FieldCondition:
    return FieldCondition(key="book", match=MatchValue(value=book_id))


def index(book_id: str) -> int:
    book = load_book(book_id)
    if [c["n"] for c in book["chapters"]] != list(range(1, len(book["chapters"]) + 1)):
        raise ValueError(f"book {book_id!r}: chapter numbers must be exactly 1..N in order; renumber n (and 'introduced') after deleting chapters")
    items = [(ch["n"], i, c) for ch in book["chapters"] for i, c in enumerate(_chunks(ch["text"]))]
    if not items:
        raise ValueError(f"book {book_id!r} has no text to index")
    vecs: list[list[float]] = []
    for i in range(0, len(items), EMBED_BATCH):
        vecs += llm.embed(["search_document: " + c for _, _, c in items[i:i + EMBED_BATCH]])
    if not vector.collection_exists("books"):
        vector.create_collection("books", vectors_config=VectorParams(size=len(vecs[0]), distance=Distance.COSINE))
    points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{book_id}|{n}|{i}")), vector=v,
                          payload={"book": book_id, "chapter": n, "text": c})
              for (n, i, c), v in zip(items, vecs)]
    for i in range(0, len(points), 256):
        vector.upsert("books", points=points[i:i + 256])
    # ponytail: a failed run leaves old + partially-new points until rerun; stale ones go only after the upsert succeeds
    stale = Filter(must=[_is(book_id)], must_not=[HasIdCondition(has_id=[p.id for p in points])])
    vector.delete("books", points_selector=FilterSelector(filter=stale))
    (C.BOOKS / book_id / "indexed").write_text(_digest(book_id))
    return len(points)


def search(book_id: str, query: str, before_chapter: int, limit: int = 4) -> list[dict]:
    if before_chapter <= 1:
        return []
    flt = Filter(must=[_is(book_id), FieldCondition(key="chapter", range=Range(lt=before_chapter))])
    res = vector.query_points("books", query=llm.embed(["search_query: " + query])[0],
                              query_filter=flt, limit=limit, with_payload=True)
    return [{"id": str(p.id), "chapter": p.payload["chapter"], "text": p.payload["text"]} for p in res.points]


def load_book(book_id: str) -> dict:
    _check_id(book_id)
    # ponytail: re-reads book.json per request (~1 MB, ~10 ms); cache by mtime if it shows up in profiles
    return json.loads((C.BOOKS / book_id / "book.json").read_text())


def list_books() -> list[dict]:
    out = []
    for marker in sorted(C.BOOKS.glob("*/indexed")):
        if marker.read_text() != _digest(marker.parent.name):
            continue  # book.json changed since indexing (re-prepared and rsynced): index again
        b = load_book(marker.parent.name)
        out.append({"id": b["id"], "title": b["title"], "author": b["author"], "chapters": len(b["chapters"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m engine.books")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("file", type=Path)
    p.add_argument("--title", required=True)
    p.add_argument("--author", required=True)
    p.add_argument("--id")
    sub.add_parser("index").add_argument("id")
    a = ap.parse_args()
    if a.cmd == "prepare":
        print(prepare(a.file, a.title, a.author, a.id))
    else:
        print(f"indexed {index(a.id)} chunks")


if __name__ == "__main__":
    main()
