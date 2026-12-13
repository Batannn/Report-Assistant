"""Tests for the Semantic Scholar connector. All HTTP / arXiv traffic is mocked: no network."""
import io
import json
import sys
import urllib.error
import urllib.parse
from datetime import datetime
from email.message import Message
from pathlib import Path

import arxiv
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.schemas import Paper  # noqa: E402
from src.research_assistant.search import arxiv_client  # noqa: E402

ITEM = {
    "paperId": "abc123",
    "title": "  Scholar Paper ",
    "year": 2022,
    "abstract": "From Semantic Scholar.",
    "url": "https://www.semanticscholar.org/paper/abc123",
    "externalIds": {"DOI": "10.1000/s2"},
    "authors": [{"authorId": "1", "name": "Ada Lovelace"}],
}


def http_error(status, retry_after=None):
    headers = Message()
    if retry_after:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("u", status, "error", headers, None)


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(arxiv_client.time, "sleep", recorded.append)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    return recorded


@pytest.fixture
def web(monkeypatch):
    """arXiv yields `arxiv_results` then fails; urlopen replays outcomes per source.

    Each outcome is a JSON body or an exception; the last one repeats.
    """
    def _set(openalex=(http_error(503),), scholar=({"data": [ITEM]},),
             arxiv_results=(), arxiv_status=429):
        calls = {"openalex": [], "scholar": []}
        outcomes = {"openalex": list(openalex), "scholar": list(scholar)}

        class FailingClient:
            def __init__(self, *args, **kwargs):
                pass

            def results(self, search):
                yield from arxiv_results
                raise arxiv.HTTPError("u", 0, arxiv_status)

        def fake_urlopen(req, timeout=None):
            source = "openalex" if "openalex.org" in req.full_url else "scholar"
            calls[source].append(req)
            queue = outcomes[source]
            outcome = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(outcome, Exception):
                raise outcome
            return io.BytesIO(json.dumps(outcome).encode("utf-8"))

        monkeypatch.setattr(arxiv_client.arxiv, "Client", FailingClient)
        monkeypatch.setattr(arxiv_client.urllib.request, "urlopen", fake_urlopen)
        return calls
    return _set


def query_of(request):
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.full_url).query))


def test_used_after_openalex_and_maps_to_paper(web):
    calls = web()
    papers = arxiv_client.search_papers("self-attention", max_results=3)

    assert papers == [Paper(
        paper_id="abc123", title="Scholar Paper", authors=["Ada Lovelace"], year=2022,
        abstract="From Semantic Scholar.", url="https://doi.org/10.1000/s2",
    )]
    assert len(calls["openalex"]) == arxiv_client.MAX_RETRIES + 1
    (request,) = calls["scholar"]
    assert request.full_url.startswith(arxiv_client.SEMANTIC_SCHOLAR_URL)
    assert query_of(request) == {
        "query": "self attention", "limit": "3",
        "fields": arxiv_client.SEMANTIC_SCHOLAR_FIELDS,
    }


def test_not_called_when_openalex_answers(web):
    calls = web(openalex=[{"results": []}])
    assert arxiv_client.search_papers("x") == []
    assert calls["scholar"] == []


def test_non_temporary_openalex_error_is_raised(web):
    calls = web(openalex=[http_error(400)])
    with pytest.raises(urllib.error.HTTPError):
        arxiv_client.search_papers("x")
    assert calls["scholar"] == []


@pytest.mark.parametrize("value, header", [(None, None), ("  ", None), (" secret ", "secret")])
def test_api_key_is_optional(web, monkeypatch, value, header):
    if value is not None:
        monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", value)
    calls = web()
    assert len(arxiv_client.search_papers("x")) == 1
    assert calls["scholar"][0].get_header("X-api-key") == header
    assert calls["openalex"][0].get_header("X-api-key") is None  # key goes to one host only


@pytest.mark.parametrize("bounds, expected", [
    ({"year_from": 2020}, "2020-"),
    ({"year_to": 2023}, "-2023"),
    ({"year_from": 2020, "year_to": 2023}, "2020-2023"),
])
def test_year_filter(web, bounds, expected):
    calls = web()
    arxiv_client.search_papers("x", **bounds)
    assert query_of(calls["scholar"][0])["year"] == expected


def test_limit_is_capped(web):
    calls = web()
    arxiv_client.search_papers("x", max_results=250)
    assert query_of(calls["scholar"][0])["limit"] == "100"


def test_429_is_retried_honouring_retry_after(web, sleeps):
    calls = web(openalex=[http_error(429, "2")], scholar=[http_error(429, "7"), {"data": [ITEM]}])
    assert len(arxiv_client.search_papers("x")) == 1
    assert len(calls["scholar"]) == 2
    assert sleeps[-1] == 7.0


def test_error_is_raised_when_retries_run_out(web):
    calls = web(scholar=[http_error(429)])
    with pytest.raises(urllib.error.HTTPError):
        arxiv_client.search_papers("x")
    assert len(calls["scholar"]) == arxiv_client.MAX_RETRIES + 1


def test_missing_fields_and_url_choices(web):
    web(scholar=[{"data": [
        {"paperId": "p1", "title": None, "year": None, "abstract": None,
         "externalIds": None, "authors": None},
        {"paperId": "p2", "externalIds": {"ArXiv": "2401.00001"}},
        {"paperId": "p3", "url": "https://www.semanticscholar.org/paper/p3"},
    ]}])
    first, second, third = arxiv_client.search_papers("x")
    assert first == Paper(paper_id="p1", title="Untitled", authors=[], year=0,
                          abstract=arxiv_client.NO_ABSTRACT, url="")
    assert second.url == "https://arxiv.org/abs/2401.00001"
    assert third.url == "https://www.semanticscholar.org/paper/p3"


def test_no_matches_response_without_data(web):
    web(scholar=[{"total": 0}])
    assert arxiv_client.search_papers("x") == []


def test_partial_arxiv_results_are_deduplicated(web):
    result = arxiv.Result(
        entry_id="http://arxiv.org/abs/2401.00001v1", published=datetime(2024, 1, 2),
        title="Scholar paper", summary="From arXiv.",
        authors=[arxiv.Result.Author("Ada Lovelace")],
    )
    web(arxiv_results=[result])
    (paper,) = arxiv_client.search_papers("x")
    assert paper.url == "https://doi.org/10.1000/s2"
