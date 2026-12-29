import json
import logging
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, TypeVar

import arxiv
import requests

from src.research_assistant.schemas import Paper
from src.research_assistant.search.dedup import NO_ABSTRACT, deduplicate_papers

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Per-request timeout (seconds), applied to every arXiv and OpenAlex request.
REQUEST_TIMEOUT = 15.0
# Retries after the first attempt, per source (so up to MAX_RETRIES + 1 attempts).
MAX_RETRIES = 3
# Exponential backoff: random delay in [0, min(BACKOFF_CAP, BACKOFF_BASE * 2**attempt)].
BACKOFF_BASE = 1.0
BACKOFF_CAP = 30.0
# Upper bound on how long we honour a server's Retry-After, so one response cannot stall us.
MAX_RETRY_AFTER = 60.0
# Minimum spacing between arXiv requests (arXiv API terms of use).
ARXIV_DELAY_SECONDS = 5.0
# arXiv date-range queries need both bounds; these stand in for an open-ended side.
ARXIV_FIRST_YEAR = 1991
ARXIV_LAST_YEAR = 2100
# With required_keywords the filter runs after fetching, so fetch extra to still fill max_results.
KEYWORD_OVERFETCH_FACTOR = 3
# Status codes treated as temporary: rate limiting and transient server errors.
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


# ---------- retry helpers ----------

def _parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into seconds, or None."""
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, seconds)


def _compute_delay(attempt: int, retry_after: float | None) -> float:
    """Seconds to wait before retry number `attempt` (0-based)."""
    if retry_after is not None:
        return min(retry_after, MAX_RETRY_AFTER)
    ceiling = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
    return random.uniform(0, ceiling)  # full jitter


def _is_retryable(exc: BaseException) -> bool:
    """True for 429/5xx responses, timeouts, connection failures and empty arXiv pages."""
    if isinstance(exc, arxiv.HTTPError):
        return exc.status in RETRYABLE_STATUSES
    if isinstance(exc, urllib.error.HTTPError):  # must precede URLError (its base class)
        return exc.code in RETRYABLE_STATUSES
    return isinstance(
        exc,
        (
            arxiv.UnexpectedEmptyPageError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            urllib.error.URLError,
            TimeoutError,
        ),
    )


def _call_with_retries(
    func: Callable[[], T],
    source: str,
    get_retry_after: Callable[[BaseException], float | None] = lambda exc: None,
) -> T:
    """Run `func`, retrying temporary failures; re-raises the last error once retries run out."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return func()
        except Exception as exc:
            if not _is_retryable(exc) or attempt == MAX_RETRIES:
                raise
            delay = _compute_delay(attempt, get_retry_after(exc))
            logger.warning(
                "%s request failed (%s); retry %d/%d in %.1fs",
                source, exc, attempt + 1, MAX_RETRIES, delay,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


class _TimeoutSession(requests.Session):
    """Session that applies a default timeout and remembers the last response (for Retry-After)."""

    last_response: requests.Response | None = None

    def request(self, *args, **kwargs):
        kwargs.setdefault("timeout", REQUEST_TIMEOUT)
        response = super().request(*args, **kwargs)
        self.last_response = response
        return response


# ---------- filters ----------

def _normalize_keywords(required_keywords: list[str] | str | None) -> list[str]:
    if required_keywords is None:
        return []
    if isinstance(required_keywords, str):
        required_keywords = [required_keywords]
    return [kw.strip().lower() for kw in required_keywords if kw and kw.strip()]


def _build_arxiv_query(
    topic: str,
    year_from: int | None,
    year_to: int | None,
    required_keywords: list[str] | str | None = None,
) -> str:
    """Topic query, restricted to required keywords and an original-submission date range if given."""
    for keyword in _normalize_keywords(required_keywords):
        phrase = keyword.replace('"', " ")
        topic = f'({topic}) AND (ti:"{phrase}" OR abs:"{phrase}")'
    if year_from is None and year_to is None:
        return topic
    start = f"{(year_from if year_from is not None else ARXIV_FIRST_YEAR):04d}01010000"
    end = f"{(year_to if year_to is not None else ARXIV_LAST_YEAR):04d}12312359"
    return f"({topic}) AND submittedDate:[{start} TO {end}]"


def _filter_papers(
    papers: list[Paper],
    year_from: int | None,
    year_to: int | None,
    required_keywords: list[str] | str | None,
) -> list[Paper]:
    """Safety-net filter: year bounds (inclusive) and all keywords in title or abstract."""
    keywords = _normalize_keywords(required_keywords)
    kept = []
    for paper in papers:
        if year_from is not None or year_to is not None:
            if paper.year == 0:  # unknown year (OpenAlex default) cannot satisfy a year bound
                continue
            if year_from is not None and paper.year < year_from:
                continue
            if year_to is not None and paper.year > year_to:
                continue
        text = f"{paper.title} {paper.abstract}".lower()
        if all(kw in text for kw in keywords):
            kept.append(paper)
    return kept


# ---------- OpenAlex ----------

def _reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return NO_ABSTRACT
    words: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def _http_error_retry_after(exc: BaseException) -> float | None:
    if isinstance(exc, urllib.error.HTTPError):
        return _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
    return None


def _search_openalex_fallback(
    topic: str,
    max_results: int,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[Paper]:
    query = urllib.parse.quote(topic)
    url = f"https://api.openalex.org/works?search={query}&per_page={max_results}"
    date_filters = []
    if year_from is not None:
        date_filters.append(f"from_publication_date:{year_from:04d}-01-01")
    if year_to is not None:
        date_filters.append(f"to_publication_date:{year_to:04d}-12-31")
    if date_filters:
        url += "&filter=" + ",".join(date_filters)
    req =urllib.request.Request(
        url,
        headers={"User-Agent": "ReportAssistant/1.0 (mailto:student@example.edu)"},
    )

    def fetch() -> dict:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    data = _call_with_retries(fetch, "OpenAlex", _http_error_retry_after)

    papers: list[Paper] = []
    for item in data.get("results", []):
        authors = [
            (auth.get("author") or {}).get("display_name") or "Unknown"
            for auth in item.get("authorships") or []
        ]
        paper_id = str(item.get("id", "")).rsplit("/", 1)[-1] or item.get("title", "paper")
        abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))
        url_out = item.get("doi") or item.get("id") or ""
        papers.append(
            Paper(
                paper_id=paper_id,
                title=(item.get("title") or "Untitled").strip(),
                authors=authors,
                year=int(item.get("publication_year") or 0),
                abstract=abstract,
                url=url_out,
            )
        )
    return papers


# ---------- Semantic Scholar ----------

SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_FIELDS = "title,authors,year,abstract,url,externalIds"
SEMANTIC_SCHOLAR_MAX_LIMIT = 100  # the API rejects larger values


def _search_semantic_scholar(
    topic: str,
    max_results: int,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[Paper]:
    params = {
        # The API finds no matches for hyphenated terms, so search them as separate words.
        "query": topic.replace("-", " "),
        "limit": min(max_results, SEMANTIC_SCHOLAR_MAX_LIMIT),
        "fields": SEMANTIC_SCHOLAR_FIELDS,
    }
    if year_from is not None or year_to is not None:
        start = "" if year_from is None else year_from
        end = "" if year_to is None else year_to
        params["year"] = f"{start}-{end}"
    headers = {"User-Agent": "ReportAssistant/1.0"}
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    if api_key:
        headers["x-api-key"] = api_key
    req = urllib.request.Request(
        f"{SEMANTIC_SCHOLAR_URL}?{urllib.parse.urlencode(params)}", headers=headers
    )

    def fetch() -> dict:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    data = _call_with_retries(fetch, "Semantic Scholar", _http_error_retry_after)

    papers: list[Paper] = []
    for item in data.get("data") or []:  # "data" is absent when nothing matches
        ids = item.get("externalIds") or {}
        # Prefer a DOI link, as for OpenAlex, so de-duplication can match on it.
        if ids.get("DOI"):
            url_out = f"https://doi.org/{ids['DOI']}"
        elif ids.get("ArXiv"):
            url_out = f"https://arxiv.org/abs/{ids['ArXiv']}"
        else:
            url_out = item.get("url") or ""
        papers.append(
            Paper(
                paper_id=item.get("paperId") or item.get("title") or "paper",
                title=(item.get("title") or "Untitled").strip(),
                authors=[a.get("name") or "Unknown" for a in item.get("authors") or []],
                year=int(item.get("year") or 0),
                abstract=item.get("abstract") or NO_ABSTRACT,
                url=url_out,
            )
        )
    return papers


# ---------- arXiv (public entry point) ----------

def search_papers(
    topic: str,
    max_results: int = 5,
    year_from: int | None = None,
    year_to: int | None = None,
    required_keywords: list[str] | None = None,
) -> list[Paper]:
    """Fetch relevant papers from arXiv, falling back to OpenAlex, then Semantic Scholar.

    Optional filters (all default to None = no filtering):
    - year_from / year_to: inclusive publication-year bounds. Sent to the source (arXiv
      submittedDate range, OpenAlex from/to_publication_date, Semantic Scholar year) and
      re-checked afterwards.
    - required_keywords: every keyword must appear (case-insensitive) in the title or
      abstract. Part of the arXiv query; for the other sources only applied after fetching, so up to KEYWORD_OVERFETCH_FACTOR * max_results
      papers are requested to still fill max_results.

    Temporary failures (HTTP 429, 500/502/503/504, timeouts, connection errors) are retried
    with the server's Retry-After delay if given, else exponential backoff with jitter. Once
    retries are exhausted a warning is logged and the next source is used: OpenAlex, then
    Semantic Scholar. If the last one fails too, its error is raised. Other errors
    (e.g. HTTP 400/404) are raised unchanged.

    If arXiv delivered some results before failing, they are kept, combined with the
    fallback source's results and de-duplicated.
    """
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ValueError(f"year_from ({year_from}) must not be after year_to ({year_to})")
    fetch_count = max_results
    if _normalize_keywords(required_keywords):
        fetch_count = max_results * KEYWORD_OVERFETCH_FACTOR

    session = _TimeoutSession()
    # num_retries=0: retrying (with Retry-After / backoff) is handled here, not by the library.
    client = arxiv.Client(
        page_size=max(1, min(fetch_count, 10)),
        delay_seconds=ARXIV_DELAY_SECONDS,
        num_retries=0,
    )
    client._session = session  # the library exposes no timeout option; swap in our session
    search = arxiv.Search(
        query=_build_arxiv_query(topic, year_from, year_to, required_keywords),
        max_results=fetch_count,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    partial: list[Paper] = []  # most arXiv results any single attempt got before failing

    def fetch() -> list[Paper]:
        papers: list[Paper] = []
        for result in client.results(search):
            papers.append(
                Paper(
                    paper_id=result.get_short_id(),
                    title=result.title.strip().replace("\n", " "),
                    authors=[author.name for author in result.authors],
                    year=result.published.year,
                    abstract=result.summary.strip().replace("\n", " "),
                    url=result.entry_id,
                )
            )
            if len(papers) > len(partial):
                partial[:] = papers
        return papers

    def retry_after(exc: BaseException) -> float | None:
        resp = session.last_response
        if isinstance(exc, arxiv.HTTPError) and resp is not None and resp.status_code == exc.status:
            return _parse_retry_after(resp.headers.get("Retry-After"))
        return None

    try:
        papers = _call_with_retries(fetch, "arXiv", retry_after)
    except Exception as exc:
        if not _is_retryable(exc):
            raise
        logger.warning(
            "arXiv unavailable after %d retries (%s); falling back to OpenAlex",
            MAX_RETRIES, exc,
        )
        try:
            fallback = _search_openalex_fallback(
                topic=topic, max_results=fetch_count, year_from=year_from, year_to=year_to
            )
        except Exception as openalex_exc:
            if not _is_retryable(openalex_exc):
                raise
            logger.warning(
                "OpenAlex unavailable after %d retries (%s); falling back to Semantic Scholar",
                MAX_RETRIES, openalex_exc,
            )
            fallback = _search_semantic_scholar(
                topic=topic, max_results=fetch_count, year_from=year_from, year_to=year_to
            )
        # Filter before merging, so a duplicate that fails the filters cannot drop one that passes.
        papers = _filter_papers(partial + fallback, year_from, year_to, required_keywords)
        if partial and fallback:
            papers = deduplicate_papers(papers)
        return papers[:max_results]
    return _filter_papers(papers, year_from, year_to, required_keywords)[:max_results]
