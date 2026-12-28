from typing import Callable
from src.research_assistant.schemas import ResearchReport
from src.research_assistant.search.arxiv_client import search_papers
from src.research_assistant.summarize.summarizer import summarize_paper
from src.research_assistant.report.generator import generate_report


def run_research_pipeline(
    topic: str,
    max_papers: int = 5,
    depth: str = "Standard",
    on_progress: Callable[[str], None] | None = None,
    lab_data: str | None = None,
) -> ResearchReport:
    """Search, summarize and report. `lab_data` is the output of `summarize_lab_data`."""
    if on_progress:
        on_progress(f"Searching scientific publications for '{topic}'...")
    papers = search_papers(topic=topic, max_results=max_papers)

    summaries = []
    for idx, paper in enumerate(papers, start=1):
        if on_progress:
            on_progress(f"Summarizing paper {idx}/{len(papers)}: {paper.title[:60]}...")
        summaries.append(summarize_paper(paper))

    if on_progress:
        on_progress("Synthesizing final research report...")
    return generate_report(topic=topic, summaries=summaries, depth=depth, lab_data=lab_data)