"""Quality evaluation and university-topic benchmarking for generated research reports.

Run directly to benchmark the live pipeline on sample university topics:
    python -m src.research_assistant.report.evaluation --topics 3 --depth Standard
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable

from dotenv import load_dotenv

from src.research_assistant.report.citations import CitationAudit, audit_citations, strip_references
from src.research_assistant.schemas import ResearchReport

# Target body word-count ranges (excluding references and appendix) per report depth.
DEPTH_WORD_RANGES: dict[str, tuple[int, int]] = {
    "Brief": (300, 750),
    "Standard": (750, 1500),
    "Detailed": (1400, 2600),
}

# Required section patterns matched against Markdown headings (case-insensitive).
_REQUIRED_SECTIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Executive Summary", re.compile(r"\bexecutive\s+summary\b", re.IGNORECASE)),
    ("Themes & Methodologies", re.compile(r"\b(?:themes|methodolog)", re.IGNORECASE)),
    ("Comparative Findings", re.compile(r"\b(?:comparative|findings)\b", re.IGNORECASE)),
    ("Research Gaps", re.compile(r"\b(?:gaps|future\s+directions?)\b", re.IGNORECASE)),
    ("References", re.compile(r"\b(?:references|bibliography)\b", re.IGNORECASE)),
)

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*$", re.MULTILINE)
_CODE_OR_MATH_RE = re.compile(r"```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$", re.DOTALL)
_APPENDIX_RE = re.compile(r"^#+.*Experimental Data\s*$", re.MULTILINE)

_TONE_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "conversational filler",
        re.compile(
            r"\b(?:as an ai|i hope this helps|here is (?:your|the) (?:report|summary)|"
            r"certainly[,!]|sure[,!] here|feel free to ask|let me know if)\b",
            re.IGNORECASE,
        ),
    ),
    ("informal contraction", re.compile(r"\b(?:i'm|i'll|i've|don't|can't|won't|isn't|aren't)\b", re.IGNORECASE)),
    ("exclamation mark in prose", re.compile(r"!")),
)


@dataclass(frozen=True)
class BenchmarkCase:
    """A sample university topic used to benchmark report generation quality."""

    id: str
    discipline: str
    topic: str
    depth: str = "Standard"
    max_papers: int = 4


BENCHMARK_TOPICS: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        id="cs-rag",
        discipline="Computer Science",
        topic="Retrieval-augmented generation for scientific literature reviews",
        depth="Standard",
        max_papers=4,
    ),
    BenchmarkCase(
        id="mat-perovskite",
        discipline="Materials Science",
        topic="Perovskite solar cell stability under humidity and thermal stress",
        depth="Standard",
        max_papers=4,
    ),
    BenchmarkCase(
        id="se-llm-tests",
        discipline="Software Engineering",
        topic="Large language models for automated unit test generation",
        depth="Brief",
        max_papers=4,
    ),
    BenchmarkCase(
        id="med-sepsis",
        discipline="Biomedical Data Science",
        topic="Machine learning models for early sepsis prediction in ICU patients",
        depth="Standard",
        max_papers=4,
    ),
    BenchmarkCase(
        id="env-microplastics",
        discipline="Environmental Engineering",
        topic="Microplastic removal efficiency in wastewater treatment plants",
        depth="Detailed",
        max_papers=5,
    ),
)


@dataclass(frozen=True)
class ReportEvaluation:
    """Deterministic quality scores for a single ResearchReport."""

    topic: str
    depth: str
    word_count: int
    present_sections: list[str]
    missing_sections: list[str]
    citation_audit: CitationAudit
    tone_issues: list[str]
    structure_score: float
    citation_score: float
    tone_score: float
    depth_score: float
    overall_score: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Outcome of running one BenchmarkCase."""

    case: BenchmarkCase
    evaluation: ReportEvaluation | None
    error: str | None = None


def _prose_body(markdown: str) -> str:
    """Report body without reference list, experimental data appendix, code blocks, or math."""
    body = strip_references(markdown)
    appendix = _APPENDIX_RE.search(body)
    if appendix:
        body = body[: appendix.start()]
    return _CODE_OR_MATH_RE.sub(" ", body)


def _score_depth(word_count: int, depth: str) -> float:
    low, high = DEPTH_WORD_RANGES.get(depth, DEPTH_WORD_RANGES["Standard"])
    if low <= word_count <= high:
        return 1.0
    if word_count < low:
        return max(0.0, word_count / low) if low else 1.0
    overflow = (word_count - high) / high
    return max(0.0, 1.0 - overflow)


def evaluate_report(
    report: ResearchReport,
    depth: str = "Standard",
    abstracts: dict[str, str] | None = None,
) -> ReportEvaluation:
    """Evaluate structure, citation accuracy, academic tone, and depth compliance."""
    headings = [match.group(1) for match in _HEADING_RE.finditer(report.markdown_content)]
    present_sections: list[str] = []
    missing_sections: list[str] = []
    for label, pattern in _REQUIRED_SECTIONS:
        if any(pattern.search(heading) for heading in headings):
            present_sections.append(label)
        else:
            missing_sections.append(label)
    structure_score = len(present_sections) / len(_REQUIRED_SECTIONS)

    audit = audit_citations(report, abstracts=abstracts)
    citation_penalty = 0.25 * len(audit.unknown_citations) + 0.15 * len(audit.unsupported_values)
    citation_score = max(0.0, min(1.0, audit.citation_coverage - citation_penalty))

    prose = _prose_body(report.markdown_content)
    tone_issues = [label for label, pattern in _TONE_CHECKS if pattern.search(prose)]
    tone_score = max(0.0, 1.0 - 0.25 * len(tone_issues))

    word_count = len(re.findall(r"\b\w+\b", prose))
    depth_score = _score_depth(word_count, depth)

    overall_score = round(
        100.0 * (0.25 * structure_score + 0.45 * citation_score + 0.15 * tone_score + 0.15 * depth_score),
        1,
    )
    return ReportEvaluation(
        topic=report.topic,
        depth=depth,
        word_count=word_count,
        present_sections=present_sections,
        missing_sections=missing_sections,
        citation_audit=audit,
        tone_issues=tone_issues,
        structure_score=round(structure_score, 3),
        citation_score=round(citation_score, 3),
        tone_score=round(tone_score, 3),
        depth_score=round(depth_score, 3),
        overall_score=overall_score,
    )


def run_benchmark(
    cases: tuple[BenchmarkCase, ...] | list[BenchmarkCase] = BENCHMARK_TOPICS,
    runner: Callable[..., ResearchReport] | None = None,
    depth_override: str | None = None,
    full_text: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> list[BenchmarkResult]:
    """Run report generation and quality evaluation across a set of university topics."""
    if runner is None:
        from src.research_assistant.pipeline import run_research_pipeline

        runner = run_research_pipeline

    results: list[BenchmarkResult] = []
    for idx, case in enumerate(cases, start=1):
        depth = depth_override or case.depth
        if on_progress:
            on_progress(f"[{idx}/{len(cases)}] Benchmarking ({case.discipline}): {case.topic}")
        try:
            report = runner(
                topic=case.topic,
                max_papers=case.max_papers,
                depth=depth,
                full_text=full_text,
            )
            evaluation = evaluate_report(report, depth=depth)
            results.append(BenchmarkResult(case=case, evaluation=evaluation))
        except Exception as exc:
            results.append(BenchmarkResult(case=case, evaluation=None, error=str(exc)))
    return results


def format_benchmark_report(results: list[BenchmarkResult]) -> str:
    """Format benchmark results as a Markdown summary table."""
    lines = [
        "# Report Quality Benchmark",
        "",
        "| Case | Discipline | Depth | Words | Structure | Citations | Tone | Depth Fit | Overall | Issues |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    scored: list[ReportEvaluation] = []
    for result in results:
        if result.evaluation is None:
            lines.append(
                f"| {result.case.id} | {result.case.discipline} | {result.case.depth} | "
                f"- | - | - | - | - | ERROR | {result.error or 'Unknown error'} |"
            )
            continue
        ev = result.evaluation
        scored.append(ev)
        issues = ev.missing_sections + ev.citation_audit.problems + ev.tone_issues
        issue_text = "; ".join(issues[:3]) + (f" (+{len(issues) - 3} more)" if len(issues) > 3 else "")
        lines.append(
            f"| {result.case.id} | {result.case.discipline} | {ev.depth} | {ev.word_count} | "
            f"{ev.structure_score:.0%} | {ev.citation_score:.0%} | {ev.tone_score:.0%} | "
            f"{ev.depth_score:.0%} | {ev.overall_score:.1f} | {issue_text or 'None'} |"
        )

    if scored:
        avg = lambda attr: sum(getattr(ev, attr) for ev in scored) / len(scored)  # noqa: E731
        lines += [
            "",
            f"**Summary ({len(scored)}/{len(results)} succeeded):** "
            f"Average overall score **{avg('overall_score'):.1f}/100** "
            f"(Structure {avg('structure_score'):.0%}, Citations {avg('citation_score'):.0%}, "
            f"Tone {avg('tone_score'):.0%}, Depth Fit {avg('depth_score'):.0%}).",
        ]
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Benchmark Research Assistant report quality on university topics")
    parser.add_argument(
        "--topics",
        type=int,
        default=len(BENCHMARK_TOPICS),
        help=f"Number of sample university topics to run (1-{len(BENCHMARK_TOPICS)})",
    )
    parser.add_argument("--depth", type=str, choices=["Brief", "Standard", "Detailed"], help="Override depth for all cases")
    parser.add_argument("--full-text", action="store_true", help="Also parse arXiv PDFs during benchmark")
    parser.add_argument("--out", type=Path, help="Optional path to save the Markdown benchmark report")
    args = parser.parse_args()

    selected = BENCHMARK_TOPICS[: max(1, min(args.topics, len(BENCHMARK_TOPICS)))]
    results = run_benchmark(
        cases=selected,
        depth_override=args.depth,
        full_text=args.full_text,
        on_progress=lambda msg: print(f"[BENCH] {msg}"),
    )
    summary = format_benchmark_report(results)
    if args.out:
        args.out.write_text(summary, encoding="utf-8")
        print(f"\nBenchmark report saved to {args.out.resolve()}")
    else:
        print("\n" + summary)


if __name__ == "__main__":
    main()
