"""Tests for report quality evaluation and university-topic benchmarking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.report.evaluation import (  # noqa: E402
    BENCHMARK_TOPICS,
    BenchmarkCase,
    evaluate_report,
    format_benchmark_report,
    run_benchmark,
)
from src.research_assistant.schemas import PaperSummary, ResearchReport  # noqa: E402


def _make_sources() -> list[PaperSummary]:
    return [
        PaperSummary(
            paper_id="p1",
            title="Study One",
            authors=["A. Author"],
            year=2023,
            url="https://arxiv.org/abs/2301.00001",
            objective="Evaluate RAG retrieval.",
            methodology="Dense retrieval benchmark.",
            key_findings="Improved recall to 84.5% across 400 queries.",
            limitations="English abstracts only.",
        ),
        PaperSummary(
            paper_id="p2",
            title="Study Two",
            authors=["B. Author"],
            year=2024,
            url="https://arxiv.org/abs/2401.00002",
            objective="Reduce citation hallucination.",
            methodology="Post-hoc verification.",
            key_findings="Cut unsupported claims by 37.2%.",
            limitations="Higher inference latency.",
        ),
    ]


def _clean_brief_report() -> ResearchReport:
    filler = " ".join(["academic synthesis evidence methodology comparison"] * 65)
    markdown = (
        "# Research Report: RAG for Literature Reviews\n\n"
        "## 1. Executive Summary\n\n"
        f"Recent studies show dense retrieval improves recall to 84.5% across 400 queries [1]. {filler}\n\n"
        "## 2. Key Themes & Methodologies Across Studies\n\n"
        "Dense retrieval [1] and post-hoc verification [2] represent complementary stages.\n\n"
        "## 3. Comparative Findings\n\n"
        "Verification cut unsupported claims by 37.2% [2] while retrieval increased recall to 84.5% [1].\n\n"
        "## 4. Research Gaps & Future Directions\n\n"
        "Multilingual corpora [1] and lower latency [2] remain open challenges.\n\n"
        "## 5. References\n\n"
        "- **[1]** A. Author (2023). *Study One*.\n"
        "- **[2]** B. Author (2024). *Study Two*.\n"
    )
    return ResearchReport(topic="RAG for Literature Reviews", markdown_content=markdown, sources=_make_sources())


def test_clean_academic_report_scores_100():
    ev = evaluate_report(_clean_brief_report(), depth="Brief")
    assert ev.missing_sections == []
    assert ev.tone_issues == []
    assert ev.citation_audit.problems == []
    assert ev.structure_score == 1.0
    assert ev.citation_score == 1.0
    assert ev.tone_score == 1.0
    assert ev.depth_score == 1.0
    assert ev.overall_score == 100.0


def test_missing_sections_bad_citations_and_casual_tone_reduce_scores():
    markdown = (
        "# Report\n\n"
        "Certainly! Here is your report! It reached 99.9% accuracy [1] and [9].\n"
        "I'm confident this helps.\n"
    )
    report = ResearchReport(topic="T", markdown_content=markdown, sources=_make_sources())
    ev = evaluate_report(report, depth="Standard")
    assert len(ev.missing_sections) == 5
    assert ev.structure_score == 0.0
    assert ev.citation_audit.unknown_citations == [9]
    assert ev.citation_audit.uncited_sources == [2]
    assert any("99.9%" in item for item in ev.citation_audit.unsupported_values)
    assert ev.citation_score < 0.2
    assert "conversational filler" in ev.tone_issues
    assert "informal contraction" in ev.tone_issues
    assert "exclamation mark in prose" in ev.tone_issues
    assert ev.tone_score == 0.25
    assert ev.overall_score < 20.0


def test_benchmark_runner_and_markdown_formatter():
    cases = [
        BenchmarkCase(id="ok-case", discipline="CS", topic="RAG", depth="Brief", max_papers=2),
        BenchmarkCase(id="fail-case", discipline="Physics", topic="Bad", depth="Brief", max_papers=2),
    ]

    def fake_runner(topic, max_papers, depth, full_text):
        if topic == "Bad":
            raise RuntimeError("No papers found")
        return _clean_brief_report()

    results = run_benchmark(cases=cases, runner=fake_runner)
    assert len(results) == 2
    assert results[0].evaluation is not None and results[0].evaluation.overall_score == 100.0
    assert results[1].evaluation is None and results[1].error == "No papers found"

    table = format_benchmark_report(results)
    assert "| ok-case | CS | Brief |" in table
    assert "| fail-case | Physics | Brief | - | - | - | - | - | ERROR | No papers found |" in table
    assert "Summary (1/2 succeeded)" in table


def test_default_benchmark_topics_cover_multiple_disciplines():
    assert len(BENCHMARK_TOPICS) >= 5
    assert len({case.discipline for case in BENCHMARK_TOPICS}) >= 4
