"""Tests for cross-source de-duplication. All arXiv / OpenAlex traffic is mocked: no network."""
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import arxiv
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.schemas import Paper  # noqa: E402
from src.research_assistant.search import arxiv_client  # noqa: E402
from src.research_assistant.search.dedup import (  # noqa: E402
    NO_ABSTRACT,
    deduplicate_papers,
    extract_arxiv_id,
    normalize_doi,
)


def paper(paper_id="W1", title="Graph Networks", authors=("Ada Lovelace",), year=2024,
          abstract="An abstract.", url="https://openalex.org/W1"):
    return Paper(paper_id=paper_id, title=title, authors=list(authors), year=year,
                 abstract=abstract, url=url)


# ---------- normalization ----------

@pytest.mark.parametrize("value", [
    "10.1000/ABC.1", "doi:10.1000/abc.1", "https://doi.org/10.1000/Abc.1",
    "http://dx.doi.org/10.1000%2Fabc.1", " https://doi.org/10.1000/abc.1/ ",
])
def test_normalize_doi(value):
    assert normalize_doi(value) == "10.1000/abc.1"


def test_normalize_doi_rejects_other_urls():
    assert normalize_doi("https://openalex.org/W1") is None
    assert normalize_doi("") is None


@pytest.mark.parametrize("paper_id, url, expected", [
    ("2401.00001v3", "", "2401.00001"),
    ("cs/0112017v1", "", "cs/0112017"),
    ("W1", "http://arxiv.org/abs/2401.00001v1", "2401.00001"),
    ("W1", "https://arxiv.org/pdf/2401.00001v2.pdf", "2401.00001"),
    ("W1", "https://doi.org/10.48550/arXiv.2401.00001", "2401.00001"),
    ("W1", "https://doi.org/10.1000/abc", None),
])
def test_extract_arxiv_id(paper_id, url, expected):
    assert extract_arxiv_id(paper(paper_id=paper_id, url=url)) == expected


# ---------- matching ----------

def test_match_by_doi_ignores_title_differences():
    a = paper(title="Short title", url="https://doi.org/10.1000/X")
    b = paper(paper_id="W2", title="A different title", url="http://dx.doi.org/10.1000/x")
    assert deduplicate_papers([a, b]) == [a]


def test_match_by_arxiv_id_across_versions():
    a = paper(paper_id="2401.00001v1", title="Old title", url="http://arxiv.org/abs/2401.00001v1")
    b = paper(title="New title", url="https://doi.org/10.48550/arxiv.2401.00001")
    (merged,) = deduplicate_papers([a, b])
    assert merged.url == b.url  # the record with the DOI is more complete


def test_match_by_title_and_first_author_ignores_case_punctuation_accents():
    a = paper(title="Graph-Networks: A Survey!", authors=["José Núñez", "B"])
    b = paper(paper_id="W2", title="graph networks a survey", authors=["Jose Nunez"])
    assert len(deduplicate_papers([a, b])) == 1


@pytest.mark.parametrize("other", [
    {"authors": ["Alan Turing"]},
    {"title": "Another Work"},
])
def test_different_works_are_kept(other):
    b = paper(paper_id="W2", url="https://openalex.org/W2", **other)
    assert len(deduplicate_papers([paper(), b])) == 2


@pytest.mark.parametrize("fields", [
    {"authors": []}, {"authors": ["Unknown"]}, {"title": "Untitled"}, {"title": "???"},
])
def test_placeholder_title_or_author_never_matches(fields):
    a = paper(url="", **fields)
    b = paper(paper_id="W2", url="", **fields)
    assert len(deduplicate_papers([a, b])) == 2


def test_transitive_match_joins_groups():
    a = paper(paper_id="A", title="One", url="https://doi.org/10.1000/x")
    b = paper(paper_id="2401.00001v1", title="Two", url="")
    bridge = paper(paper_id="2401.00001v2", title="Three", url="https://doi.org/10.1000/x")
    assert len(deduplicate_papers([a, b, bridge])) == 1


# ---------- merging and order ----------

def test_most_complete_record_wins_and_gaps_are_filled():
    sparse = paper(paper_id="W1", year=2023, abstract=NO_ABSTRACT, url="")
    full = paper(paper_id="W2", year=0, url="https://doi.org/10.1000/x")
    (merged,) = deduplicate_papers([sparse, full])
    assert merged.paper_id == "W2"
    assert (merged.year, merged.abstract) == (2023, "An abstract.")
    assert full.year == 0  # inputs untouched


def test_tie_keeps_first_record_but_retains_doi():
    from_arxiv = paper(paper_id="2401.00001v1", url="http://arxiv.org/abs/2401.00001v1")
    from_openalex = paper(abstract=NO_ABSTRACT, url="https://doi.org/10.1000/x")
    (merged,) = deduplicate_papers([from_arxiv, from_openalex])
    assert merged.paper_id == "2401.00001v1"
    assert merged.abstract == "An abstract."
    assert merged.url == "https://doi.org/10.1000/x"


def test_order_is_stable_and_uses_first_occurrence():
    a = paper(paper_id="A", title="Alpha", url="", abstract=NO_ABSTRACT)
    b = paper(paper_id="B", title="Beta", url="")
    a_better = paper(paper_id="A2", title="Alpha")
    c = paper(paper_id="C", title="Gamma", url="")
    assert [p.paper_id for p in deduplicate_papers([a, b, a_better, c])] == ["A2", "B", "C"]
    assert deduplicate_papers([]) == []


# ---------- search flow ----------

@pytest.fixture
def sources(monkeypatch):
    """arXiv yields `results` and then fails with 429; OpenAlex returns `items`."""
    monkeypatch.setattr(arxiv_client.time, "sleep", lambda seconds: None)

    def _set(results, items):
        class FailingClient:
            def __init__(self, *args, **kwargs):
                pass

            def results(self, search):
                yield from results
                raise arxiv.HTTPError("u", 0, 429)

        body = json.dumps({"results": items}).encode("utf-8")
        monkeypatch.setattr(arxiv_client.arxiv, "Client", FailingClient)
        monkeypatch.setattr(arxiv_client.urllib.request, "urlopen",
                            lambda req, timeout=None: io.BytesIO(body))
    return _set


def arxiv_result(short_id="2401.00001v1", title="Graph Networks"):
    return arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{short_id}", published=datetime(2024, 1, 2),
        title=title, summary="From arXiv.", authors=[arxiv.Result.Author("Ada Lovelace")],
    )


def openalex_item(work_id="W1", title="Graph networks.", doi=None):
    return {
        "id": f"https://openalex.org/{work_id}", "title": title, "publication_year": 2024,
        "doi": doi, "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
        "abstract_inverted_index": {"From": [0], "OpenAlex.": [1]},
    }


@pytest.mark.parametrize("doi", [
    "https://doi.org/10.48550/arxiv.2401.00001",  # matched by arXiv ID
    "https://doi.org/10.1000/journal",            # matched by title + first author
    None,
])
def test_same_paper_from_arxiv_and_openalex_appears_once(sources, doi):
    sources([arxiv_result()], [openalex_item(doi=doi), openalex_item("W2", "Other work")])
    papers = arxiv_client.search_papers("graphs", max_results=5)
    assert [p.title for p in papers][1:] == ["Other work"]
    assert len(papers) == 2
    if doi:
        assert papers[0].url == doi


def test_duplicates_do_not_use_up_max_results(sources):
    sources([arxiv_result()], [openalex_item(), openalex_item("W2", "Other work")])
    papers = arxiv_client.search_papers("graphs", max_results=2)
    assert len(papers) == 2 and papers[1].paper_id == "W2"


def test_partial_arxiv_results_survive_empty_openalex(sources):
    sources([arxiv_result()], [])
    assert [p.paper_id for p in arxiv_client.search_papers("graphs")] == ["2401.00001v1"]


def test_single_source_is_not_deduplicated(sources):
    sources([], [openalex_item(), openalex_item("W2")])
    assert len(arxiv_client.search_papers("graphs")) == 2
