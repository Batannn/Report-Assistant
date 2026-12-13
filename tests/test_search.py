"""Tests for the search module. All HTTP / arxiv traffic is mocked: no network."""
import io
import json
import logging
import sys
import urllib.error
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import format_datetime
from pathlib import Path

import arxiv
import pytest
import requests

# The package is imported as `src.research_assistant...`, so the repo root must be importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.schemas import Paper  # noqa: E402
from src.research_assistant.search import arxiv_client  # noqa: E402


# ---------- helpers ----------

def make_arxiv_result(short_id="2401.00001v1", title="A Title", summary="An abstract.",
                      authors=("Ada Lovelace", "Alan Turing"), year=2024):
    result = arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{short_id}",
        published=datetime(year, 1, 2),
        title=title,
        summary=summary,
        authors=[arxiv.Result.Author(name) for name in authors],
    )
    return result


class FakeClient:
    """Stand-in for arxiv.Client; `outcome` is a list of results or an exception to raise."""
    outcome = []

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs

    last_search = None

    def results(self, search):
        FakeClient.last_search = search
        if isinstance(self.outcome, Exception):
            raise self.outcome
        yield from self.outcome


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Replace time.sleep (also used by the arxiv library) and record the requested delays."""
    recorded = []
    monkeypatch.setattr(arxiv_client.time, "sleep", recorded.append)
    # Remove the library's own 5s request spacing so only our retry delays are recorded.
    monkeypatch.setattr(arxiv_client, "ARXIV_DELAY_SECONDS", 0.0)
    return recorded


@pytest.fixture
def fake_arxiv(monkeypatch):
    def _set(outcome):
        FakeClient.outcome = outcome
        monkeypatch.setattr(arxiv_client.arxiv, "Client", FakeClient)
    return _set


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_openalex(monkeypatch):
    """Patch urlopen; returns a list that records the requests made."""
    calls = []

    def _set(body, exc=None):
        def fake_urlopen(req, timeout=None):
            req.timeout_used = timeout
            calls.append(req)
            if exc:
                raise exc
            raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            return FakeResponse(raw)
        monkeypatch.setattr(arxiv_client.urllib.request, "urlopen", fake_urlopen)
        return calls
    return _set


OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/W123",
            "title": "  OpenAlex Paper  ",
            "publication_year": 2021,
            "doi": "https://doi.org/10.1/abc",
            "authorships": [{"author": {"display_name": "Grace Hopper"}}],
            "abstract_inverted_index": {"Hello": [0], "world": [1]},
        }
    ]
}


# ---------- arXiv: normal / empty / malformed ----------

def test_normal_result_maps_to_papers(fake_arxiv):
    fake_arxiv([
        make_arxiv_result(title="Line one\nline two", summary="Abstract\nwith newline"),
        make_arxiv_result(short_id="2401.00002v2", title="Second"),
    ])
    papers = arxiv_client.search_papers("graphs", max_results=2)

    assert len(papers) == 2
    assert all(isinstance(p, Paper) for p in papers)
    first = papers[0]
    assert first.paper_id == "2401.00001v1"
    assert first.title == "Line one line two"
    assert first.abstract == "Abstract with newline"
    assert first.authors == ["Ada Lovelace", "Alan Turing"]
    assert first.year == 2024
    assert first.url == "http://arxiv.org/abs/2401.00001v1"


def test_empty_result_returns_empty_list(fake_arxiv, fake_openalex):
    fake_arxiv([])
    calls = fake_openalex(OPENALEX_PAYLOAD)
    assert arxiv_client.search_papers("nothing") == []
    assert calls == []  # empty arXiv results must not trigger the fallback


def test_malformed_arxiv_result_raises(fake_arxiv):
    bad = make_arxiv_result()
    bad.published = None  # malformed entry: no publication date
    fake_arxiv([bad])
    with pytest.raises(AttributeError):
        arxiv_client.search_papers("broken")


# ---------- arXiv HTTP errors / OpenAlex fallback ----------

def test_429_falls_back_to_openalex(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("http://export.arxiv.org/api/query", 2, 429))
    calls = fake_openalex(OPENALEX_PAYLOAD)

    papers = arxiv_client.search_papers("rate limited topic", max_results=3)

    assert len(calls) == 1
    assert "api.openalex.org/works" in calls[0].full_url
    assert "per_page=3" in calls[0].full_url
    assert "rate%20limited%20topic" in calls[0].full_url
    assert papers == [
        Paper(
            paper_id="W123",
            title="OpenAlex Paper",
            authors=["Grace Hopper"],
            year=2021,
            abstract="Hello world",
            url="https://doi.org/10.1/abc",
        )
    ]


def test_non_retryable_http_error_is_reraised_without_fallback(fake_arxiv, fake_openalex, sleeps):
    fake_arxiv(arxiv.HTTPError("http://export.arxiv.org/api/query", 0, 404))
    calls = fake_openalex(OPENALEX_PAYLOAD)
    with pytest.raises(arxiv.HTTPError):
        arxiv_client.search_papers("not found")
    assert calls == []
    assert sleeps == []  # no retries for non-temporary errors


def test_openalex_missing_fields_use_defaults(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 1, 429))
    fake_openalex({"results": [{"id": "https://openalex.org/W9", "title": None,
                                "publication_year": None, "authorships": []}]})
    (paper,) = arxiv_client.search_papers("sparse")
    assert paper.title == "Untitled"
    assert paper.year == 0
    assert paper.abstract == "No abstract available."
    assert paper.authors == []
    assert paper.url == "https://openalex.org/W9"


def test_openalex_empty_results(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 1, 429))
    fake_openalex({"results": []})
    assert arxiv_client.search_papers("none") == []


def test_openalex_malformed_json_raises(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 1, 429))
    fake_openalex(b"<html>not json</html>")
    with pytest.raises(json.JSONDecodeError):
        arxiv_client.search_papers("garbage")


def test_openalex_network_error_propagates(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 1, 429))
    fake_openalex(b"", exc=OSError("boom"))
    with pytest.raises(OSError):
        arxiv_client.search_papers("offline")


def test_openalex_null_author_entry(fake_arxiv, fake_openalex):
    """OpenAlex can return `"author": null`; the paper should still be built."""
    fake_arxiv(arxiv.HTTPError("u", 1, 429))
    payload = {"results": [{"id": "https://openalex.org/W5", "title": "T",
                            "publication_year": 2020,
                            "authorships": [{"author": None}]}]}
    fake_openalex(payload)
    (paper,) = arxiv_client.search_papers("null author")
    assert paper.authors == ["Unknown"]


# ---------- helper ----------

def test_reconstruct_abstract_orders_words_by_position():
    index = {"world": [1, 3], "Hello": [0], "again": [2]}
    assert arxiv_client._reconstruct_abstract(index) == "Hello world again world"


@pytest.mark.parametrize("empty", [None, {}])
def test_reconstruct_abstract_empty(empty):
    assert arxiv_client._reconstruct_abstract(empty) == "No abstract available."


# ---------- rate limits: retries, Retry-After, backoff, fallback ----------

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>1</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <updated>2024-01-02T00:00:00Z</updated>
    <published>2024-01-02T00:00:00Z</published>
    <title>Retried Paper</title>
    <summary>Found after a retry.</summary>
    <author><name>Ada Lovelace</name></author>
    <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate" type="text/html"/>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
  </entry>
</feed>"""


def http_response(status, headers=None, body=ATOM_FEED):
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    resp._content = body.encode("utf-8")
    return resp


@pytest.fixture
def http_arxiv(monkeypatch):
    """Mock arXiv at the HTTP layer (requests.Session.request); the real arxiv.Client runs.

    Takes a list of responses (the last one repeats). Returns the list of recorded calls.
    """
    def _set(responses):
        calls = []

        def fake_request(self, method, url, **kwargs):
            calls.append({"url": url, **kwargs})
            return responses[min(len(calls) - 1, len(responses) - 1)]

        monkeypatch.setattr(requests.Session, "request", fake_request)
        return calls
    return _set


@pytest.fixture
def ceiling_jitter(monkeypatch):
    """Make jitter deterministic: always pick the top of the allowed range."""
    seen = []

    def uniform(low, high):
        seen.append((low, high))
        return high

    monkeypatch.setattr(arxiv_client.random, "uniform", uniform)
    return seen


def test_429_then_success_retries_with_backoff(http_arxiv, fake_openalex, sleeps, ceiling_jitter):
    calls = http_arxiv([http_response(429), http_response(429), http_response(200)])
    openalex_calls = fake_openalex(OPENALEX_PAYLOAD)

    papers = arxiv_client.search_papers("retry me", max_results=1)

    assert [p.title for p in papers] == ["Retried Paper"]
    assert papers[0].paper_id == "2401.00001v1"
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]  # exponential: base * 2**attempt
    assert ceiling_jitter == [(0, 1.0), (0, 2.0)]  # jitter drawn from [0, ceiling]
    assert openalex_calls == []  # never fell back


def test_retry_after_header_is_respected(http_arxiv, sleeps, ceiling_jitter):
    http_arxiv([http_response(429, {"Retry-After": "7"}), http_response(200)])

    papers = arxiv_client.search_papers("retry after", max_results=1)

    assert len(papers) == 1
    assert sleeps == [7.0]
    assert ceiling_jitter == []  # no backoff/jitter when the server tells us how long


def test_retry_after_is_capped(http_arxiv, sleeps):
    http_arxiv([http_response(503, {"Retry-After": "86400"}), http_response(200)])
    arxiv_client.search_papers("cap", max_results=1)
    assert sleeps == [arxiv_client.MAX_RETRY_AFTER]


def test_every_arxiv_request_has_a_timeout(http_arxiv):
    calls = http_arxiv([http_response(200)])
    arxiv_client.search_papers("timeout", max_results=1)
    assert calls and all(c["timeout"] == arxiv_client.REQUEST_TIMEOUT for c in calls)


def test_429_every_time_exhausts_retries_then_falls_back(
    http_arxiv, fake_openalex, sleeps, ceiling_jitter, caplog
):
    calls = http_arxiv([http_response(429)])
    openalex_calls = fake_openalex(OPENALEX_PAYLOAD)

    with caplog.at_level(logging.WARNING, logger=arxiv_client.logger.name):
        papers = arxiv_client.search_papers("always limited", max_results=1)

    assert len(calls) == arxiv_client.MAX_RETRIES + 1  # first try + MAX_RETRIES retries
    assert sleeps == [1.0, 2.0, 4.0]
    assert len(openalex_calls) == 1
    assert [p.paper_id for p in papers] == ["W123"]
    fallback_logs = [r for r in caplog.records
                     if r.levelno == logging.WARNING and "falling back to OpenAlex" in r.getMessage()]
    assert len(fallback_logs) == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_temporary_5xx_also_retries_then_falls_back(status, http_arxiv, fake_openalex, sleeps):
    calls = http_arxiv([http_response(status)])
    fake_openalex(OPENALEX_PAYLOAD)
    papers = arxiv_client.search_papers("server trouble", max_results=1)
    assert len(calls) == arxiv_client.MAX_RETRIES + 1
    assert papers[0].paper_id == "W123"


def test_arxiv_404_is_not_retried(http_arxiv, fake_openalex, sleeps):
    calls = http_arxiv([http_response(404)])
    openalex_calls = fake_openalex(OPENALEX_PAYLOAD)
    with pytest.raises(arxiv.HTTPError):
        arxiv_client.search_papers("missing")
    assert len(calls) == 1 and openalex_calls == [] and sleeps == []


def test_arxiv_timeout_is_retried_then_falls_back(monkeypatch, fake_openalex, sleeps):
    attempts = []

    def fake_request(self, method, url, **kwargs):
        attempts.append(url)
        raise requests.exceptions.ReadTimeout("slow")

    monkeypatch.setattr(requests.Session, "request", fake_request)
    fake_openalex(OPENALEX_PAYLOAD)
    papers = arxiv_client.search_papers("slow", max_results=1)
    assert len(attempts) == arxiv_client.MAX_RETRIES + 1
    assert papers[0].paper_id == "W123"


def test_openalex_429_then_success_honours_retry_after(fake_arxiv, monkeypatch, sleeps):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    headers = Message()
    headers["Retry-After"] = "3"
    outcomes = [
        urllib.error.HTTPError("https://api.openalex.org", 429, "Too Many", headers, None),
        FakeResponse(json.dumps(OPENALEX_PAYLOAD).encode("utf-8")),
    ]
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(timeout)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(arxiv_client.urllib.request, "urlopen", fake_urlopen)

    papers = arxiv_client.search_papers("two sources", max_results=1)

    arxiv_sleeps = [1.0, 2.0, 4.0]  # arXiv exhausted first (jitter makes these <= the ceilings)
    assert len(sleeps) == arxiv_client.MAX_RETRIES + 1
    assert sleeps[-1] == 3.0  # OpenAlex's Retry-After
    assert all(0 <= s <= c for s, c in zip(sleeps[:-1], arxiv_sleeps))
    assert [p.paper_id for p in papers] == ["W123"]
    assert seen == [arxiv_client.REQUEST_TIMEOUT] * 2


def test_all_sources_exhausted_retries_raises(fake_arxiv, fake_openalex, sleeps):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    calls = fake_openalex(b"", exc=urllib.error.HTTPError("u", 503, "Unavailable", Message(), None))
    with pytest.raises(urllib.error.HTTPError):
        arxiv_client.search_papers("everything down")
    assert len(calls) == 2 * (arxiv_client.MAX_RETRIES + 1)  # OpenAlex, then Semantic Scholar


def test_openalex_request_uses_timeout(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    calls = fake_openalex(OPENALEX_PAYLOAD)
    arxiv_client.search_papers("timeouts")
    assert calls[0].timeout_used == arxiv_client.REQUEST_TIMEOUT


# ---------- retry helpers ----------

def test_parse_retry_after_seconds_and_dates():
    assert arxiv_client._parse_retry_after("5") == 5.0
    assert arxiv_client._parse_retry_after(" 2.5 ") == 2.5
    assert arxiv_client._parse_retry_after(None) is None
    assert arxiv_client._parse_retry_after("garbage") is None
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 25 <= arxiv_client._parse_retry_after(future) <= 30
    past = format_datetime(datetime.now(timezone.utc) - timedelta(seconds=30), usegmt=True)
    assert arxiv_client._parse_retry_after(past) == 0.0


def test_backoff_without_retry_after_is_capped_and_jittered(ceiling_jitter):
    assert arxiv_client._compute_delay(0, None) == 1.0
    assert arxiv_client._compute_delay(20, None) == arxiv_client.BACKOFF_CAP
    assert all(low == 0 for low, _ in ceiling_jitter)


# ---------- filters: year_from / year_to / required_keywords ----------

def papers_by_year(*years, abstract="Graph neural networks."):
    return [make_arxiv_result(short_id=f"2000.{i:05d}v1", title=f"Paper {y}", summary=abstract, year=y)
            for i, y in enumerate(years)]


# no filters: behaviour unchanged

def test_no_filters_arxiv_query_and_results_unchanged(fake_arxiv):
    fake_arxiv(papers_by_year(1999, 2010, 2024))
    papers = arxiv_client.search_papers("graph learning", max_results=3)
    assert FakeClient.last_search.query == "graph learning"  # query is sent untouched
    assert FakeClient.last_search.max_results == 3  # no over-fetching
    assert [p.year for p in papers] == [1999, 2010, 2024]  # nothing filtered out


def test_no_filters_openalex_url_has_no_filter_and_keeps_unknown_year(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    payload = {"results": [{"id": "https://openalex.org/W1", "title": "No year", "publication_year": None}]}
    calls = fake_openalex(payload)
    papers = arxiv_client.search_papers("anything", max_results=4)
    assert "filter=" not in calls[0].full_url
    assert "per_page=4" in calls[0].full_url
    assert [p.year for p in papers] == [0]


# arXiv

def test_arxiv_year_range_goes_into_query(fake_arxiv):
    fake_arxiv(papers_by_year(2021))
    arxiv_client.search_papers("graph learning", year_from=2020, year_to=2022)
    assert FakeClient.last_search.query == (
        "(graph learning) AND submittedDate:[202001010000 TO 202212312359]"
    )


def test_arxiv_open_ended_ranges(fake_arxiv):
    fake_arxiv([])
    arxiv_client.search_papers("t", year_from=2020)
    assert FakeClient.last_search.query == (
        f"(t) AND submittedDate:[202001010000 TO {arxiv_client.ARXIV_LAST_YEAR}12312359]"
    )
    arxiv_client.search_papers("t", year_to=2005)
    assert FakeClient.last_search.query == (
        f"(t) AND submittedDate:[{arxiv_client.ARXIV_FIRST_YEAR}01010000 TO 200512312359]"
    )


def test_arxiv_date_range_reaches_the_http_request(http_arxiv):
    calls = http_arxiv([http_response(200)])
    arxiv_client.search_papers("graphs", max_results=1, year_from=2020, year_to=2022)
    assert "submittedDate" in calls[0]["url"] or "submittedDate" in str(calls[0].get("params"))


def test_arxiv_results_outside_years_are_dropped_as_safety_net(fake_arxiv):
    fake_arxiv(papers_by_year(2019, 2020, 2021, 2022, 2024))
    papers = arxiv_client.search_papers("graphs", max_results=5, year_from=2020, year_to=2022)
    assert [p.year for p in papers] == [2020, 2021, 2022]  # bounds are inclusive


def test_arxiv_required_keywords_all_must_match_case_insensitively(fake_arxiv):
    fake_arxiv([
        make_arxiv_result(short_id="1.1v1", title="Transformers for Graphs", summary="We study attention."),
        make_arxiv_result(short_id="1.2v1", title="Other", summary="GRAPH attention networks."),
        make_arxiv_result(short_id="1.3v1", title="Graphs only", summary="Nothing else."),
    ])
    papers = arxiv_client.search_papers("x", max_results=5, required_keywords=["graph", "ATTENTION"])
    assert [p.paper_id for p in papers] == ["1.1v1", "1.2v1"]


def test_arxiv_keywords_overfetch_then_truncate(fake_arxiv):
    fake_arxiv(papers_by_year(*[2020] * 6, abstract="contains needle"))
    papers = arxiv_client.search_papers("x", max_results=2, required_keywords=["needle"])
    assert FakeClient.last_search.max_results == 2 * arxiv_client.KEYWORD_OVERFETCH_FACTOR
    assert len(papers) == 2


def test_blank_keywords_and_single_string_keyword(fake_arxiv):
    fake_arxiv(papers_by_year(2020, 2021, abstract="about quantum things"))
    assert len(arxiv_client.search_papers("x", required_keywords=["", "  "])) == 2  # ignored
    assert len(arxiv_client.search_papers("x", required_keywords="quantum")) == 2
    assert arxiv_client.search_papers("x", required_keywords="absent") == []


def test_year_from_after_year_to_raises(fake_arxiv):
    fake_arxiv([])
    with pytest.raises(ValueError):
        arxiv_client.search_papers("x", year_from=2024, year_to=2020)


# OpenAlex

def openalex_item(work_id, year, title="Graph paper", abstract_words=("graph",)):
    return {
        "id": f"https://openalex.org/{work_id}",
        "title": title,
        "publication_year": year,
        "authorships": [],
        "abstract_inverted_index": {w: [i] for i, w in enumerate(abstract_words)},
    }


def test_openalex_year_filter_in_url_and_safety_net(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    payload = {"results": [
        openalex_item("W1", 2019), openalex_item("W2", 2021), openalex_item("W3", 2023),
        openalex_item("W4", None),  # unknown year cannot satisfy a year bound
    ]}
    calls = fake_openalex(payload)

    papers = arxiv_client.search_papers("graphs", max_results=5, year_from=2020, year_to=2022)

    assert "filter=from_publication_date:2020-01-01,to_publication_date:2022-12-31" in calls[0].full_url
    assert [p.paper_id for p in papers] == ["W2"]


def test_openalex_single_sided_year_filter(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    calls = fake_openalex({"results": []})
    arxiv_client.search_papers("graphs", year_from=2020)
    assert "filter=from_publication_date:2020-01-01" in calls[0].full_url
    assert "to_publication_date" not in calls[0].full_url


def test_openalex_required_keywords_filter_and_overfetch(fake_arxiv, fake_openalex):
    fake_arxiv(arxiv.HTTPError("u", 0, 429))
    payload = {"results": [
        openalex_item("W1", 2021, title="Quantum graphs"),
        openalex_item("W2", 2021, title="Classical", abstract_words=("quantum", "walks")),
        openalex_item("W3", 2021, title="Unrelated", abstract_words=("none",)),
    ]}
    calls = fake_openalex(payload)

    papers = arxiv_client.search_papers("x", max_results=2, required_keywords=["quantum"])

    assert f"per_page={2 * arxiv_client.KEYWORD_OVERFETCH_FACTOR}" in calls[0].full_url
    assert [p.paper_id for p in papers] == ["W1", "W2"]
