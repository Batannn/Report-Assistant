from typing import Callable

import openai

from src.research_assistant.errors import ReportError
from src.research_assistant.schemas import ResearchReport
from src.research_assistant.search.arxiv_client import search_papers
from src.research_assistant.summarize.summarizer import summarize_from_abstract, summarize_paper
from src.research_assistant.report.generator import generate_report


# Failures that can hit a single paper. A rejected key or an unknown model would hit all of them.
_PAPER_ERRORS = (
    openai.APIConnectionError,
    openai.BadRequestError,
    openai.InternalServerError,
    openai.RateLimitError,
    ValueError,  # the answer was not the requested JSON
)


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
    if not papers:  # an LLM asked to write without sources would invent them
        raise ReportError(f"No papers found for '{topic}'. Try a broader topic or English keywords.")

    summaries = []
    for idx, paper in enumerate(papers, start=1):
        if on_progress:
            on_progress(f"Summarizing paper {idx}/{len(papers)}: {paper.title[:60]}...")
        try:
            summaries.append(summarize_paper(paper))
        except _PAPER_ERRORS as exc:
            if on_progress:
                on_progress(f"Could not summarize paper {idx} ({type(exc).__name__}), using its abstract")
            summaries.append(summarize_from_abstract(paper))

    if on_progress:
        on_progress("Synthesizing final research report...")
    return generate_report(topic=topic, summaries=summaries, depth=depth, lab_data=lab_data)