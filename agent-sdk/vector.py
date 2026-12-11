"""Index a folder of business documents into a named Qdrant collection, and search it.

    uv run python vector.py                                     # documents/<KNOWLEDGE> -> collection KNOWLEDGE
    uv run python vector.py --ask "Where is your office?"       # ...then test a search
    uv run python vector.py documents/acme                      # another folder -> collection "acme"
    uv run python vector.py documents/acme --name acme-v2       # ...under a name you pick

One collection per business: the retriever (agent.py) searches the one it's given.
"""

import argparse
import time
import uuid
from pathlib import Path

import httpx
import pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import (CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation, Distance,
                                  PointStruct, VectorParams)

from constants import DOCUMENTS, EMBED_MODEL, KNOWLEDGE, OLLAMA_URL, QDRANT_HOST, QDRANT_PORT

vector = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors with Ollama. Similar meaning -> nearby vectors."""
    r = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=900,  # a busy CPU server can queue embeddings behind chat replies for minutes
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def chunk(path: Path, size: int = 80, overlap: int = 15) -> list[dict]:
    """~`size`-word chunks of consecutive text blocks, tagged with the heading above them.

    PyMuPDF's text blocks are paragraphs in a CV, but single lines in a slide-style PDF,
    so no block is ever dropped: blocks are merged until a chunk has `size` words.
    A short line without end punctuation is a heading: it starts a new chunk (once the
    current one has some substance) and labels the chunks after it.
    Each chunk also starts with the last `overlap` words of the one before, so a label
    and what it labels stay together across a split ("Locate us: Marvel House" + the street).
    PyMuPDF also opens .txt, .md, .epub, .xps...
    """
    chunks, section, lines, tail = [], "", [], ""

    def flush():
        nonlocal tail
        if lines:
            text = " ".join(lines)
            chunks.append({"source": path.name, "section": section, "text": f"{tail} {text}".strip()})
            tail = " ".join(text.split()[-overlap:]) if overlap else ""  # [-0:] would be every word
            lines.clear()

    for page in pymupdf.open(path):
        for block in page.get_text("blocks"):
            text = " ".join(block[4].split())  # unwrap PDF line breaks
            if not text:
                continue
            if len(text.split()) <= 6 and not text.endswith((".", ",", ";", ":")):
                if sum(len(l.split()) for l in lines) >= 30:
                    flush()
                if not lines:
                    section = text
            lines.append(text)
            if sum(len(l.split()) for l in lines) >= size:
                flush()
    flush()
    return chunks


def index(folder: Path, name: str) -> int:
    """Embed every file in `folder` as the documents of tenant `name`, replacing what was there.

    Live: the agents never search a half-built index. Each run builds a new collection
    "<name>--<timestamp>", then atomically points the alias `name` (what agents search) at
    it, then deletes the previous one. Rebuilt from scratch, so edited or deleted files
    leave no leftovers.
    """
    chunks = []
    for path in sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")):
        try:
            found = chunk(path)
        except pymupdf.FileDataError:
            print(f"skipped {path.name}: not a document PyMuPDF can open")
            continue
        print(f"{path.name}: {len(found)} chunks" + ("  (no text: scanned? it needs OCR first)" if not found else ""))
        chunks += found
    if not chunks:
        raise SystemExit(f"No text found in {folder}")
    # nomic-embed-text expects a task prefix: search_document for stored text,
    # search_query for questions. The section goes in too, so "2024 work" can match.
    vectors = embed([f"search_document: {c['section']}\n{c['text']}" for c in chunks])

    new = f"{name}--{time.strftime('%Y%m%d-%H%M%S')}"
    vector.create_collection(new, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
    # Ids from the content: an unchanged chunk keeps its id across re-indexing, so the
    # agents' per-conversation cache of passages already sent (agent.py) stays correct.
    vector.upsert(new, points=[PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}|{c['section']}|{c['text']}")),
                                           vector=v, payload=c) for c, v in zip(chunks, vectors)])
    old = [a.collection_name for a in vector.get_aliases().aliases if a.alias_name == name]
    # collection_exists() is also true for an alias, so look at the real collection names.
    if name in {c.name for c in vector.get_collections().collections}:  # indexed before aliases: a plain collection
        vector.delete_collection(name)  # one-time switch; searches fail for a moment
        old = []
    # One request = atomic: a search sees the old version or the new one, never neither.
    vector.update_collection_aliases(change_aliases_operations=(
        [DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=name))] if old else []) + [
        CreateAliasOperation(create_alias=CreateAlias(collection_name=new, alias_name=name))])
    for collection in old:
        vector.delete_collection(collection)
    return len(chunks)


def tenants() -> set[str]:
    """Every tenant with indexed documents: the aliases agents search."""
    return {a.alias_name for a in vector.get_aliases().aliases}


def search(name: str, question: str, limit: int = 3):
    """The `limit` chunks of collection `name` closest in meaning to `question`."""
    [q] = embed([f"search_query: {question}"])
    return vector.query_points(name, query=q, limit=limit, with_payload=True).points


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DOCUMENTS / KNOWLEDGE,
                   help="folder of documents (default: DOCUMENTS/KNOWLEDGE from constants.py)")
    p.add_argument("--name", help="collection name for the retriever (default: the folder's name)")
    p.add_argument("--ask", help="a test question to search for after indexing")
    a = p.parse_args()
    name = a.name or a.folder.name
    print(f"Indexed {index(a.folder, name)} chunks from {a.folder} into '{name}'")
    if a.ask:
        for hit in search(name, a.ask):
            h = hit.payload
            print(f"\n{hit.score:.3f}  {h['source']} [{h['section']}]\n  {h['text'][:160]}")  # type: ignore
