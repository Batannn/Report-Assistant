from typing import Callable

import openai

from src.research_assistant.errors import ReportError
from src.research_assistant.llm import get_client
from src.research_assistant.schemas import ResearchReport
from src.research_assistant.search.arxiv_client import search_papers
from src.research_assistant.summarize.summarizer import summarize_from_abstract, summarize_paper
from src.research_assistant.report.generator import generate_report
from src.research_assistant.summarize.full_text import fetch_excerpts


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
    full_text: bool = False,
    year_from: int | None = None,
    year_to: int | None = None,
    required_keywords: list[str] | None = None,
) -> ResearchReport:
    """Search, summarize and report. `lab_data` is the output of `summarize_lab_data`.

    With `full_text`, summaries also use excerpts from the PDFs of arXiv papers. That needs an API key.
    The year bounds are inclusive, and every required keyword must appear in the title or abstract.
    """
    full_text = full_text and get_client() is not None
    if on_progress:
        on_progress(f"Searching scientific publications for '{topic}'...")
    papers = search_papers(
        topic=topic,
        max_results=max_papers,
        year_from=year_from,
        year_to=year_to,
        required_keywords=required_keywords,
    )
    if not papers:  # an LLM asked to write without sources would invent them
        raise ReportError(f"No papers found for '{topic}'. Try a broader topic, English words or fewer filters.")

    summaries = []
    for idx, paper in enumerate(papers, start=1):
        if on_progress:
            on_progress(f"Summarizing paper {idx}/{len(papers)}: {paper.title[:60]}...")
        excerpts = fetch_excerpts(paper) if full_text else None
        if full_text and not excerpts and on_progress:
            on_progress(f"No full text for paper {idx}, using its abstract")
        try:
            summaries.append(summarize_paper(paper, excerpts=excerpts))
        except _PAPER_ERRORS as exc:
            if on_progress:
                on_progress(f"Could not summarize paper {idx} ({type(exc).__name__}), using its abstract")
            summaries.append(summarize_from_abstract(paper))

    if on_progress:
        on_progress("Synthesizing final research report...")
    return generate_report(topic=topic, summaries=summaries, depth=depth, lab_data=lab_data)