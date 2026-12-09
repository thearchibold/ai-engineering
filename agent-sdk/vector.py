import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx
import pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

COLLECTION = "documents"  # every indexed file lands here, tagged with its "source"
EMBED_MODEL = "nomic-embed-text"  # local embedding model served by Ollama

vector = QdrantClient(host="localhost", port=6333)


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors with Ollama. Similar meaning -> nearby vectors."""
    r = httpx.post(
        "http://localhost:11434/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def chunk_pdf(path: Path) -> list[dict]:
    """One chunk per paragraph, tagged with the nearest heading above it.

    PyMuPDF's text blocks are paragraphs (it also opens .txt, .md, .epub, .docx...).
    Short blocks without a colon are treated as headings
    ("Fanatics games (FTP)\\nFeb 2024 to present"); everything else is a chunk.
    """
    chunks, section = [], ""
    for page in pymupdf.open(path):
        for block in page.get_text("blocks"):
            text = " ".join(block[4].split())  # unwrap PDF line breaks
            if not text:
                continue
            if len(text.split()) < 15 and ":" not in text:
                section = text
            else:
                chunks.append({"section": section, "text": text})
    return chunks


def index(path: Path) -> int:
    """Embed one file into the shared collection, replacing its previous chunks."""
    source = path.name
    chunks = [{**c, "source": source} for c in chunk_pdf(path)]
    if not chunks:
        raise SystemExit(f"No text found in {path} (scanned PDF? it needs OCR first)")
    # nomic-embed-text expects a task prefix: search_document for stored text,
    # search_query for questions. The section goes in too, so "2024 work" can match.
    vectors = embed([f"search_document: {c['section']}\n{c['text']}" for c in chunks])

    if not vector.collection_exists(COLLECTION):
        vector.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )
    # Drop this file's old chunks so re-indexing an edited file leaves no leftovers.
    only_this_file = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
    vector.delete(COLLECTION, points_selector=FilterSelector(filter=only_this_file))
    vector.upsert(
        COLLECTION,
        points=[
            PointStruct(id=str(uuid5(NAMESPACE_URL, f"{source}#{i}")), vector=v, payload=c)
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ],
    )
    return len(chunks)


def search(question: str, limit: int = 3):
    [q] = embed([f"search_query: {question}"])
    return vector.query_points(COLLECTION, query=q, limit=limit, with_payload=True).points


if __name__ == "__main__":
    # python vector.py <file> ["optional test question"]
    if len(sys.argv) < 2:
        raise SystemExit('usage: python vector.py <file.pdf> ["question"]')
    path = Path(sys.argv[1])
    print(f"Indexed {index(path)} chunks from {path.name} into '{COLLECTION}'")
    if len(sys.argv) > 2:
        for hit in search(sys.argv[2]):
            p = hit.payload
            print(f"\n{hit.score:.3f}  {p['source']} [{p['section']}]\n  {p['text'][:160]}") # type: ignore
