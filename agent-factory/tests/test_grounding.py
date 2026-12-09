from factory.grounding import check_answer, quote_on_page

PAGE = "AWS Verified Access   lets you\nprovide secure access to corporate applications without a VPN."


def test_quote_on_page_tolerates_case_and_whitespace():
    assert quote_on_page("aws verified access lets you provide secure access", PAGE)


def test_quote_not_on_page_rejected():
    assert not quote_on_page("Verified Access requires a VPN for every user", PAGE)


def test_trivial_quote_rejected():
    assert not quote_on_page("AWS", PAGE)          # too short to prove anything


def test_check_answer_all_cited():
    assert check_answer("Verified Access removes the VPN [1]. It checks device posture [1, 2].", 2) == []


def test_check_answer_uncited_sentence():
    fails = check_answer("Verified Access removes the VPN [1]. It is free.", 1)
    assert fails == ["uncited sentence: 'It is free.'"]


def test_check_answer_unknown_citation():
    assert check_answer("It is fast [3].", 2) == ["unknown citation: [3]"]


def test_check_answer_citation_after_period():
    assert check_answer("Foo is bar. [1] Version 3.5 added it [2].", 2) == []


def test_check_answer_ignores_headings_and_blank_lines():
    assert check_answer("## Summary\n\n- Foo is bar [1].\n", 1) == []


def test_check_answer_empty():
    assert check_answer("   ", 1) == ["empty answer"]


def test_check_answer_cite_glued_to_period_does_not_cover_next_sentence():
    # "Foo.[1] Invented." — Wikipedia style; the [1] must not cover the invented sentence
    assert check_answer("Foo is bar.[1] Invented claim.", 1) == ["uncited sentence: 'Invented claim.'"]


def test_check_answer_line_break_ends_a_sentence():
    # bullet lines without a full stop must not merge into the next, cited line
    assert check_answer("- It is free\n- Foo is bar [1].", 1) == ["uncited sentence: 'It is free'"]


def test_check_answer_citation_on_its_own_line():
    assert check_answer("Foo is bar.\n[1]", 1) == []
