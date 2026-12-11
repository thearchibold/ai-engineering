import pytest
from engine.chapters import split_text, chapters_from_toc, load_chapters

W = lambda word, n=250: " ".join([word] * n)
BOOK = f"""The Project Gutenberg eBook of Test
*** START OF THE PROJECT GUTENBERG EBOOK TEST ***
Contents
CHAPTER I.
CHAPTER II.
Chapter 3

CHAPTER I.
{W("alpha")}
CHAPTER II.
{W("beta")}
Chapter 3
{W("gamma")}
*** END OF THE PROJECT GUTENBERG EBOOK TEST ***
License {W("legal")}"""

def test_split_text_strips_gutenberg_and_contents():
    chs = split_text(BOOK)
    assert [c["title"] for c in chs] == ["CHAPTER I.", "CHAPTER II.", "Chapter 3"]
    assert "beta" in chs[1]["text"] and "alpha" not in chs[1]["text"]
    assert "legal" not in chs[2]["text"]

def test_roman_numeral_only_headings():
    text = "\n".join(f"{n}\n{W(w)}" for n, w in [("I.", "a"), ("II.", "b"), ("III.", "c")])
    assert len(split_text(text)) == 3

def test_chapters_from_toc_drops_short_front_matter():
    toc = [[1, "Cover", 1], [1, "Chapter 1", 2], [1, "Chapter 2", 4], [1, "Chapter 3", 5]]
    pages = ["cover", W("a"), W("b"), W("c"), W("d")]
    chs = chapters_from_toc(toc, pages)
    assert [c["title"] for c in chs] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert "a" in chs[0]["text"] and "b" in chs[0]["text"] and "c" not in chs[0]["text"]
    assert chs[1]["text"] == W("c") and chs[2]["text"] == W("d")

def test_toc_skips_unresolved_and_merges_shared_page():
    toc = [[1, "Broken", -1], [1, "Chapter 1", 1], [1, "Also 1", 1], [1, "Chapter 2", 2], [1, "Chapter 3", 3]]
    chs = chapters_from_toc(toc, [W("a"), W("b"), W("c")])
    assert [c["title"] for c in chs] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert [c["text"] for c in chs] == [W("a"), W("b"), W("c")]

def test_load_chapters_txt(tmp_path):
    p = tmp_path / "ok.txt"
    p.write_text("\n".join(f"CHAPTER {n}.\n{W(w)}" for n, w in [("I", "a"), ("II", "b"), ("III", "c")]))
    assert [c["title"] for c in load_chapters(p)] == ["CHAPTER I.", "CHAPTER II.", "CHAPTER III."]

def test_unsupported_extension(tmp_path):
    p = tmp_path / "x.docx"
    p.write_text("x")
    with pytest.raises(ValueError, match="unsupported"):
        load_chapters(p)

def test_too_few_chapters(tmp_path):
    p = tmp_path / "short.txt"
    p.write_text(f"CHAPTER I.\n{W('a')}\nCHAPTER II.\n{W('b')}")
    with pytest.raises(ValueError, match="need at least 3"):
        load_chapters(p)
