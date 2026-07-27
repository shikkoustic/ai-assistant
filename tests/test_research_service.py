"""
tests/test_research_service.py
--------------------------------
Covers the bare-URL autolinker in research/service.py: the Research Agent's
Writer often ends a report with a plain "Sources" list of unwrapped URLs
(no markdown link syntax), which python-markdown's core renderer leaves as
plain, unclickable text — and without word-wrapping, long URLs overflowed
their container. _autolink_bare_urls wraps bare URLs in angle brackets
(<https://...>) before conversion so they become real, clickable, wrappable
<a> links.
"""

import markdown

from research.service import _autolink_bare_urls


def test_bare_url_becomes_clickable_link():
    text = "See the study at https://example.com/paper for details."
    html = markdown.markdown(_autolink_bare_urls(text))
    assert '<a href="https://example.com/paper">' in html


def test_numbered_sources_list_all_linked():
    text = (
        "## Sources\n\n"
        "1. https://example.com/a\n"
        "2. https://example.com/b\n"
    )
    html = markdown.markdown(_autolink_bare_urls(text))
    assert html.count("<a href=") == 2
    assert '<a href="https://example.com/a">' in html
    assert '<a href="https://example.com/b">' in html


def test_url_with_query_string_wrapped_correctly():
    text = "https://play.google.com/store/apps/details?id=some.app&hl=en_US"
    linked = _autolink_bare_urls(text)
    assert linked == "<https://play.google.com/store/apps/details?id=some.app&hl=en_US>"


def test_already_markdown_linked_url_not_double_wrapped():
    text = "See [this paper](https://example.com/paper) for details."
    linked = _autolink_bare_urls(text)
    assert linked == text   # unchanged — already valid markdown link syntax


def test_already_angle_bracketed_url_not_double_wrapped():
    text = "Citation: <https://example.com/paper>."
    linked = _autolink_bare_urls(text)
    assert linked == text


def test_trailing_punctuation_excluded_from_link():
    text = "Visit https://example.com/page. Done."
    linked = _autolink_bare_urls(text)
    assert linked == "Visit <https://example.com/page>. Done."


def test_url_in_parentheses_wrapped_without_swallowing_paren():
    text = "See the source (https://example.com/paper)."
    linked = _autolink_bare_urls(text)
    assert linked == "See the source (<https://example.com/paper>)."
