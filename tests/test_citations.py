"""Tests for turning [n] citations into links."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.report.citations import (  # noqa: E402
    audit_citations,
    check_citations,
    cited_numbers,
    link_citations,
    strip_references,
)
from src.research_assistant.schemas import PaperSummary, ResearchReport  # noqa: E402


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


def test_ranges_are_expanded():
    assert link_citations("[1-2]", SOURCES) == ONE + TWO
    assert cited_numbers("1, 3–5") == [1, 3, 4, 5]


# ---------- reference list ----------

@pytest.mark.parametrize("heading", ["## References", "## 5. References", "# **References:**", "### Bibliography"])
def test_reference_section_is_removed(heading):
    level = heading.split()[0]
    text = f"# T\n\nText\n\n{heading}\n\n- [1] Invented\n\n{level}# Sub\n\nx\n\n{level} Next\n\nKept"
    assert strip_references(text) == f"# T\n\nText\n\n{level} Next\n\nKept"


def test_text_about_references_is_kept():
    text = "## Cross-references in papers\n\nReferences\n"
    assert strip_references(text) == text.rstrip()


# ---------- checks ----------

def check(markdown, **findings):
    sources = [source("u").model_copy(update={"key_findings": findings.get(f"s{n}", "")}) for n in (1, 2)]
    return check_citations(ResearchReport(topic="T", markdown_content=markdown, sources=sources))


def test_clean_report_has_no_problems():
    assert check("Efficiency reached 26.1% [1]. Few steps in 2023 [2].", s1="It is 26.1 %") == []


def test_unknown_and_unused_sources_are_reported():
    assert check("Text [1] and [7].") == ["[7] does not match any paper", "[2] is never cited"]


def test_value_missing_from_the_cited_paper_is_reported():
    assert check("It reached 31.5% [1]. Other [2].", s1="It is 26.1%", s2="31.5%") == [
        "31.5% is not in the summary of [1]"
    ]


def test_measured_values_and_the_reference_list_are_not_reported():
    markdown = "We got 1.67 V, unlike [1, 2].\n\n## References\n\n- [9] 9.99\n\n## Appendix: Experimental Data\n\n| U | 1.67 |"
    assert check(markdown) == []


def test_audit_citations_tracks_coverage_and_verifies_against_abstracts():
    sources = [
        source("https://a.org/1").model_copy(update={"paper_id": "p1", "key_findings": "High efficiency."}),
        source("https://a.org/2").model_copy(update={"paper_id": "p2", "key_findings": "Stable."}),
    ]
    report = ResearchReport(topic="T", markdown_content="Efficiency reached 26.1% [1].", sources=sources)

    without_abstracts = audit_citations(report)
    assert without_abstracts.citation_coverage == 0.5
    assert without_abstracts.inline_citation_count == 1
    assert without_abstracts.uncited_sources == [2]
    assert without_abstracts.unsupported_values == ["26.1% is not in the summary of [1]"]

    with_abstracts = audit_citations(report, abstracts={"p1": "The device achieved 26.1% power conversion."})
    assert with_abstracts.unsupported_values == []
