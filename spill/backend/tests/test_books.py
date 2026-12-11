import hashlib, json
import pytest
from qdrant_client import QdrantClient
from engine import books, beats, constants as C

def fake_embed(texts):
    return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]

@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "BOOKS", tmp_path)
    monkeypatch.setattr(books, "vector", QdrantClient(":memory:"))
    monkeypatch.setattr(books.llm, "embed", fake_embed)
    return tmp_path

def test_prepare_writes_book_json(lib, tmp_path, monkeypatch):
    src = tmp_path / "b.txt"
    src.write_text("\n".join(f"CHAPTER {r}.\n" + " ".join([w] * 250) for r, w in [("I", "a"), ("II", "b"), ("III", "c")]))
    who = {1: ["Ann"], 2: ["Ann", "Bob"], 3: ["Cat"]}
    calls = iter([1, 2, 3])
    monkeypatch.setattr(beats, "beat_sheet", lambda text: ({"summary": "s", "beats": [
        {"what": "x", "who": who[next(calls)], "quote": "", "juicy": True}]}, False))
    monkeypatch.setattr(beats, "openers", lambda kind, m, c, a: ([{"text": "ooh", "actions": ["a", "b", "c"]}] * 3, False))
    path = books.prepare(src, "My Book", "Me")
    book = json.loads(path.read_text())
    assert book["id"] == "my-book" and len(book["chapters"]) == 3
    assert book["introduced"] == {"Ann": 1, "Bob": 2, "Cat": 3}
    assert book["chapters"][0]["text"] and book["openers"]
    assert books.list_books() == []                      # not indexed yet

def test_index_search_never_returns_current_or_later(lib):
    book = {"id": "bk", "title": "T", "author": "A", "introduced": {}, "openers": [], "flagged": [],
            "chapters": [{"n": n, "title": f"C{n}", "text": " ".join([f"word{n}"] * 300),
                          "summary": "", "beats": [], "openers": []} for n in (1, 2, 3)]}
    (lib / "bk").mkdir()
    (lib / "bk" / "book.json").write_text(json.dumps(book))
    first = books.index("bk")
    assert books.index("bk") == first                    # re-index replaces, no duplicates
    assert books.vector.count("books").count == first
    hits = books.search("bk", "word2", before_chapter=3, limit=50)
    assert hits and all(h["chapter"] < 3 for h in hits)
    assert books.search("bk", "word1", before_chapter=1) == []
    assert [b["id"] for b in books.list_books()] == ["bk"]

def _write(lib, chapters_n):
    book = {"id": "bk", "title": "T", "author": "A", "introduced": {}, "openers": [], "flagged": [],
            "chapters": [{"n": n, "title": f"C{n}", "text": " ".join([f"word{n}"] * 300),
                          "summary": "", "beats": [], "openers": []} for n in chapters_n]}
    (lib / "bk").mkdir(exist_ok=True)
    (lib / "bk" / "book.json").write_text(json.dumps(book))

def test_reindex_after_shrink_drops_stale_points(lib):
    _write(lib, (1, 2, 3))
    books.index("bk")
    _write(lib, (1, 2))
    n = books.index("bk")
    assert books.vector.count("books").count == n
    assert all(h["chapter"] < 3 for h in books.search("bk", "word3", before_chapter=99, limit=50))

def test_bad_ids_and_empty_book(lib, tmp_path):
    src = tmp_path / "b.txt"
    src.write_text("x")
    with pytest.raises(ValueError):
        books.prepare(src, "T", "A", book_id="../../x")
    with pytest.raises(ValueError):
        books.prepare(src, "!!!", "A")
    with pytest.raises(ValueError):
        books.load_book("../x")
    with pytest.raises(ValueError):
        books.index("../x")
    _write(lib, ())
    with pytest.raises(ValueError):
        books.index("bk")
    assert books._chunks("") == []

def test_index_refuses_misnumbered_chapters(lib):
    _write(lib, (2, 3))                                  # chapter 1 deleted, n not renumbered
    with pytest.raises(ValueError, match="1..N"):
        books.index("bk")

def test_changed_book_json_is_not_listed_until_reindexed(lib):
    _write(lib, (1, 2))
    books.index("bk")
    assert [b["id"] for b in books.list_books()] == ["bk"]
    _write(lib, (1, 2, 3))
    assert books.list_books() == []
    books.index("bk")
    assert [b["id"] for b in books.list_books()] == ["bk"]
