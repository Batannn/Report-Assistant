"""Tests for turning [n] citations into links."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.report.citations import link_citations  # noqa: E402
from src.research_assistant.schemas import PaperSummary  # noqa: E402


def source(url):
    return PaperSummary(
        paper_id="p", title="T", authors=[], year=2024, url=url,
        objective="", methodology="", key_findings="", limitations="",
    )


SOURCES = [source("https://a.org/1"), source("https://doi.org/10.1/x(2)"), source("")]
ONE = r"[\[1\]](<https://a.org/1>)"
TWO = r"[\[2\]](<https://doi.org/10.1/x(2)>)"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Shown [1].", f"Shown {ONE}."),
        ("Shown[1][2]", f"Shown{ONE}{TWO}"),
        ("Both [1, 2]", f"Both {ONE}{TWO}"),
        ("### [1] Title", f"### {ONE} Title"),
        ("- **[1]** Author", f"- **{ONE}** Author"),
    ],
)
def test_citations_become_links(text, expected):
    assert link_citations(text, SOURCES) == expected


@pytest.mark.parametrize(
    "text",
    ["No such source [9], [0] or [1, 9]", "No link [3]", "[1](https://x.org)", "$x[1]$", "`a[1]`", "[2024 data]"],
)
def test_everything_else_is_unchanged(text):
    assert link_citations(text, SOURCES) == text
