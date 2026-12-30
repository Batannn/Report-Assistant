"""Everything about [n] citations: linking them, and checking them against the sources."""
from dataclasses import dataclass
import re

from src.research_assistant.schemas import PaperSummary, ResearchReport

# [1], [1, 2], [1-3]
CITATION = r"\[(?P<numbers>\d+(?:\s*[,;–-]\s*\d+)*)\]"
# Math and code are matched first so that brackets inside them are left alone.
_SKIP_OR_CITATION = re.compile(
    rf"(?P<skip>```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$)|(?<!\\){CITATION}(?!\()", re.DOTALL
)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?P<percent>\s?\\?%)?")


def cited_numbers(text: str) -> list[int]:
    """'1, 3-5' -> [1, 3, 4, 5]"""
    numbers: list[int] = []
    for part in re.split(r"[,;]", text):
        bounds = [int(number) for number in re.findall(r"\d+", part)]
        # An implausible range like [2020-1] or [1-2020] is kept as its two ends.
        numbers += range(bounds[0], bounds[-1] + 1) if 0 <= bounds[-1] - bounds[0] < 50 else bounds
    return numbers


def link_citations(markdown: str, sources: list[PaperSummary]) -> str:
    """Link every [n] (also [1, 2] and [1-3]) to source n. Unknown numbers stay text."""

    def replace(match: re.Match) -> str:
        if match["skip"]:
            return match["skip"]
        numbers = cited_numbers(match["numbers"])
        if not all(1 <= number <= len(sources) and sources[number - 1].url for number in numbers):
            return match[0]
        return "".join(f"[\\[{number}\\]](<{sources[number - 1].url}>)" for number in numbers)

    return _SKIP_OR_CITATION.sub(replace, markdown)


def is_reference_heading(title: str) -> bool:
    title = re.sub(r"^\d+(\.\d+)*[.)]?\s+", "", title.strip().strip("*"))
    return title.strip(" :*").lower() in ("references", "reference list", "bibliography")


def strip_references(markdown: str) -> str:
    """Remove reference sections, so that the list built from the sources is the only one."""
    kept = []
    skipped_level = 0
    for line in markdown.split("\n"):
        heading = _HEADING.match(line)
        if heading and (not skipped_level or len(heading[1]) <= skipped_level):
            skipped_level = len(heading[1]) if is_reference_heading(heading[2]) else 0
        if not skipped_level:
            kept.append(line)
    return "\n".join(kept).rstrip()


def format_references(sources: list[PaperSummary]) -> str:
    return "\n".join(
        f"- **[{number}]** {', '.join(source.authors[:3])}{' et al.' if len(source.authors) > 3 else ''} "
        f"({source.year}). *{source.title}*." + (f" [{source.url}](<{source.url}>)" if source.url else "")
        for number, source in enumerate(sources, start=1)
    )


def _values(text: str) -> dict[float, str]:
    """Specific values in the text (decimals, percentages, 100 and up, but not years)."""
    values = {}
    for match in _NUMBER.finditer(text):
        digits = re.match(r"[\d,.]+", match[0])[0]
        value = float(digits.replace(",", ""))
        is_year = "." not in digits and "," not in digits and 1900 <= value <= 2100
        if "." in digits or match["percent"] or (value >= 100 and not is_year):
            values[value] = match[0]
    return values


@dataclass(frozen=True)
class CitationAudit:
    """Structured citation accuracy and coverage report for a generated ResearchReport."""

    total_sources: int
    cited_sources: list[int]
    uncited_sources: list[int]
    unknown_citations: list[int]
    unsupported_values: list[str]
    inline_citation_count: int

    @property
    def citation_coverage(self) -> float:
        """Fraction of retrieved sources cited at least once (0.0 to 1.0)."""
        return len(self.cited_sources) / self.total_sources if self.total_sources else 1.0

    @property
    def problems(self) -> list[str]:
        """Human-readable list of citation issues for the UI and CLI."""
        return (
            [f"[{number}] does not match any paper" for number in self.unknown_citations]
            + list(self.unsupported_values)
            + [f"[{number}] is never cited" for number in self.uncited_sources]
        )


def audit_citations(
    report: ResearchReport,
    abstracts: dict[str, str] | None = None,
) -> CitationAudit:
    """Audit inline citations against paper summaries and optional retrieved abstracts.

    `abstracts` maps `paper_id -> abstract` so numeric claims that appeared in the original
    retrieved abstract (even if omitted from a short summary) are verified accurately.
    """
    body = strip_references(report.markdown_content)
    lab_start = re.search(r"^#+.*Experimental Data\s*$", body, re.MULTILINE)
    lab_values = _source_numbers(body[lab_start.start():]) if lab_start else set()

    cited: set[int] = set()
    unknown: set[int] = set()
    unsupported: list[str] = []
    inline_count = 0

    for sentence in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z*])", body):
        matches = [match for match in _SKIP_OR_CITATION.finditer(sentence) if match["numbers"]]
        inline_count += len(matches)
        numbers = {
            number
            for match in matches
            for number in cited_numbers(match["numbers"])
        }
        known = {number for number in numbers if 1 <= number <= len(report.sources)}
        unknown |= numbers - known
        cited |= known
        if not known:
            continue
        sources = [report.sources[number - 1] for number in sorted(known)]
        source_text = " ".join(
            f"{s.title} {s.objective} {s.methodology} {s.key_findings} {s.limitations} "
            f"{(abstracts or {}).get(s.paper_id, '')}"
            for s in sources
        )
        supported = _source_numbers(source_text) | lab_values
        for value, text in _values(_SKIP_OR_CITATION.sub("", sentence)).items():
            if value not in supported:
                labels = "".join(f"[{number}]" for number in sorted(known))
                unsupported.append(f"{text} is not in the summary of {labels}")

    return CitationAudit(
        total_sources=len(report.sources),
        cited_sources=sorted(cited),
        uncited_sources=[n for n in range(1, len(report.sources) + 1) if n not in cited],
        unknown_citations=sorted(unknown),
        unsupported_values=list(dict.fromkeys(unsupported)),
        inline_citation_count=inline_count,
    )


def check_citations(
    report: ResearchReport,
    abstracts: dict[str, str] | None = None,
) -> list[str]:
    """Problems a reader should look at. An empty list does not prove that the report is right.

    Values are compared with the paper summaries (and optional retrieved abstracts) the report was written from.
    """
    return audit_citations(report, abstracts=abstracts).problems


def _source_numbers(text: str) -> set[float]:
    return {float(match.replace(",", "")) for match in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}
