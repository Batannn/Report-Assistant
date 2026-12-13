"""Remove duplicate papers returned by different search sources.

`Paper` has no DOI or arXiv ID field, so both are derived from `url` and `paper_id`.
"""
import re
import unicodedata
import urllib.parse

from src.research_assistant.schemas import Paper

# Placeholders the search clients use for missing values.
NO_ABSTRACT = "No abstract available."
_UNKNOWN_AUTHOR = "unknown"
_UNTITLED = "untitled"

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.|www\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
# New style (2401.00001) or old style (cs/0112017, math.GT/0309136), with optional version.
_ARXIV_ID = r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?"
_ARXIV_BARE = re.compile(rf"^(?:arxiv:)?{_ARXIV_ID}$", re.IGNORECASE)
_ARXIV_URL = re.compile(
    rf"arxiv\.org/(?:abs|pdf)/{_ARXIV_ID}(?:\.pdf)?/?(?:[?#].*)?$", re.IGNORECASE
)
# DOIs that arXiv itself registers: they carry the arXiv ID.
_ARXIV_DOI = re.compile(rf"^10\.48550/arxiv\.{_ARXIV_ID}$", re.IGNORECASE)


def normalize_doi(value: str) -> str | None:
    """Bare lowercase DOI from a DOI, `doi:` string or doi.org URL; None if it is not one."""
    value = value.strip()
    prefix = _DOI_PREFIX.match(value)
    if prefix:
        value = urllib.parse.unquote(value[prefix.end():])
    value = value.rstrip("/.").lower()
    return value if _DOI.match(value) else None


def extract_arxiv_id(paper: Paper) -> str | None:
    """Version-less arXiv ID from the paper's ID, arXiv URL or arXiv DOI."""
    doi = normalize_doi(paper.url)
    match = (
        _ARXIV_BARE.match(paper.paper_id.strip())
        or _ARXIV_URL.search(paper.url.strip())
        or (_ARXIV_DOI.match(doi) if doi else None)
    )
    return match.group(1).lower() if match else None


def _normalize_text(text: str) -> str:
    """Lowercase, drop accents and punctuation, collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[\W_]+", " ", without_accents).split())


def _has_abstract(paper: Paper) -> bool:
    return paper.abstract.strip() not in ("", NO_ABSTRACT)


def _has_authors(paper: Paper) -> bool:
    return any(a.strip().lower() not in ("", _UNKNOWN_AUTHOR) for a in paper.authors)


def _match_keys(paper: Paper) -> list[tuple[str, ...]]:
    """Keys identifying the work; two papers sharing any key are duplicates."""
    keys: list[tuple[str, ...]] = []
    doi = normalize_doi(paper.url)
    if doi:
        keys.append(("doi", doi))
    arxiv_id = extract_arxiv_id(paper)
    if arxiv_id:
        keys.append(("arxiv", arxiv_id))
    title = _normalize_text(paper.title)
    author = _normalize_text(paper.authors[0]) if paper.authors else ""
    if title not in ("", _UNTITLED) and author not in ("", _UNKNOWN_AUTHOR):
        keys.append(("title", title, author))
    return keys


def _completeness(paper: Paper) -> int:
    return sum((
        _has_abstract(paper),
        normalize_doi(paper.url) is not None,
        bool(paper.url.strip()),
        paper.year > 0,
        _has_authors(paper),
    ))


def _merge(group: list[Paper]) -> Paper:
    """The most complete record (earliest on a tie), with its gaps filled from the others."""
    best = max(group, key=_completeness)
    updates: dict = {}
    if not _has_abstract(best):
        updates["abstract"] = next((p.abstract for p in group if _has_abstract(p)), best.abstract)
    if not _has_authors(best):
        updates["authors"] = next((p.authors for p in group if _has_authors(p)), best.authors)
    if best.year <= 0:
        updates["year"] = next((p.year for p in group if p.year > 0), best.year)
    # `url` is the only place a DOI can be stored, so a DOI link wins over a non-DOI one.
    if normalize_doi(best.url) is None:
        doi_url = next((p.url for p in group if normalize_doi(p.url)), None)
        url = doi_url or best.url.strip() or next((p.url for p in group if p.url.strip()), "")
        updates["url"] = url
    return best.model_copy(update=updates)


def deduplicate_papers(papers: list[Paper]) -> list[Paper]:
    """Merge duplicates by DOI, arXiv ID, or title plus first author.

    Matching is transitive: a record sharing one key with A and another with B joins all three.
    Each merged record takes the position of its first occurrence. Inputs are not modified.
    """
    groups: dict[int, list[int]] = {}  # group number -> indices into `papers`
    owner: dict[tuple[str, ...], int] = {}  # match key -> group number
    for index, paper in enumerate(papers):
        keys = _match_keys(paper)
        matched = sorted({owner[key] for key in keys if key in owner})
        target = matched[0] if matched else index
        members = groups.setdefault(target, [])
        for other in matched[1:]:  # this paper links previously separate groups
            members.extend(groups.pop(other))
            owner.update({k: target for k, g in owner.items() if g == other})
        members.append(index)
        owner.update({key: target for key in keys})
    return [_merge([papers[i] for i in sorted(groups[g])]) for g in sorted(groups)]
