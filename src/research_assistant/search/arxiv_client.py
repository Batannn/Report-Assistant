import time
import urllib.parse
import urllib.request
import json
import arxiv
from src.research_assistant.schemas import Paper


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return "No abstract available."
    words: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def _search_openalex_fallback(topic: str, max_results: int) -> list[Paper]:
    query = urllib.parse.quote(topic)
    url = f"https://api.openalex.org/works?search={query}&per_page={max_results}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ReportAssistant/1.0 (mailto:student@example.edu)"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    papers: list[Paper] = []
    for item in data.get("results", []):
        authors = [
            auth.get("author", {}).get("display_name", "Unknown")
            for auth in item.get("authorships", [])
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


def search_papers(topic: str, max_results: int = 5) -> list[Paper]:
    """Fetch relevant papers from arXiv, falling back to OpenAlex on rate limit (429)."""
    client = arxiv.Client(
        page_size=max(1, min(max_results, 10)),
        delay_seconds=5.0,
        num_retries=2,
    )
    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    try:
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
        return papers
    except arxiv.HTTPError as exc:
        if exc.status == 429:
            time.sleep(2)
            return _search_openalex_fallback(topic=topic, max_results=max_results)
        raise