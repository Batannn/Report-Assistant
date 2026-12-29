"""Tests for how the pipeline behaves when something fails. Search and LLM are faked."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant import pipeline  # noqa: E402
from src.research_assistant.errors import ReportError, describe_error  # noqa: E402
from src.research_assistant.report import generator  # noqa: E402
from src.research_assistant.schemas import Paper  # noqa: E402
from src.research_assistant.search import arxiv_client  # noqa: E402
from src.research_assistant.summarize.summarizer import summarize_from_abstract  # noqa: E402

PAPERS = [
    Paper(paper_id=str(n), title=f"P{n}", authors=["A"], year=2024, abstract=f"Abstract {n}", url=f"https://a.org/{n}")
    for n in (1, 2)
]


def api_error(cls, status):
    return cls("failed", response=MagicMock(status_code=status), body=None)


@pytest.fixture
def run(monkeypatch):
    """Run the pipeline without an API key, with the given papers and summarizer."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def run(papers=PAPERS, summarize=lambda paper, **kwargs: summarize_from_abstract(paper)):
        messages = []
        monkeypatch.setattr(pipeline, "search_papers", lambda **kwargs: papers)
        monkeypatch.setattr(pipeline, "summarize_paper", summarize)
        return pipeline.run_research_pipeline("T", on_progress=messages.append), messages

    return run


def test_no_papers_stops_before_the_llm_can_invent_a_report(run):
    with pytest.raises(ReportError, match="No papers found for 'T'"):
        run(papers=[])


@pytest.mark.parametrize("error", [api_error(openai.RateLimitError, 429), ValueError("bad JSON")])
def test_one_failed_paper_falls_back_to_its_abstract(run, error):
    def summarize(paper, **kwargs):
        if paper.paper_id == "1":
            raise error
        return summarize_from_abstract(paper)

    report, messages = run(summarize=summarize)
    assert [source.key_findings for source in report.sources] == ["Abstract 1", "Abstract 2"]
    assert any("Could not summarize paper 1" in message for message in messages)


def test_rejected_key_is_not_hidden(run):
    def summarize(paper, **kwargs):
        raise api_error(openai.AuthenticationError, 401)

    with pytest.raises(openai.AuthenticationError) as info:
        run(summarize=summarize)
    assert "API key was rejected" in describe_error(info.value)


def test_filters_reach_the_search(monkeypatch):
    seen = {}
    monkeypatch.setattr(pipeline, "search_papers", lambda **kwargs: seen.update(kwargs) or [])
    with pytest.raises(ReportError, match="fewer filters"):
        pipeline.run_research_pipeline("T", max_papers=3, year_from=2020, year_to=2024, required_keywords=["x"])
    assert seen == {
        "topic": "T", "max_results": 3, "year_from": 2020, "year_to": 2024, "required_keywords": ["x"]
    }


def test_bugs_have_no_friendly_message():
    assert describe_error(KeyError("x")) is None


def generate(monkeypatch, answer):
    message = SimpleNamespace(message=SimpleNamespace(content=answer))
    completions = SimpleNamespace(create=lambda **kwargs: SimpleNamespace(choices=[message]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(generator, "get_client", lambda: client)
    return generator.generate_report("T", [summarize_from_abstract(paper) for paper in PAPERS]).markdown_content


def test_llm_reference_list_is_replaced(monkeypatch):
    markdown = generate(monkeypatch, "Text [1]\n\n## References\n\n- [1] Invented paper")
    assert "Invented" not in markdown
    assert markdown.endswith("- **[2]** A (2024). *P2*. [https://a.org/2](<https://a.org/2>)")


def test_llm_math_delimiters_are_converted_but_citations_are_not(monkeypatch):
    markdown = generate(monkeypatch, r"\(a+b\) and \[c = d\] by \[1, 2\]")
    assert markdown.startswith("$a+b$ and $$\nc = d\n$$ by [1, 2]")


def test_empty_llm_answer_is_an_error(monkeypatch):
    with pytest.raises(ReportError, match="empty report"):
        generate(monkeypatch, "  ")


def test_required_keywords_are_part_of_the_arxiv_query():
    query = arxiv_client._build_arxiv_query("solar cell", 2019, None, ["Stability", " ", 'p-i-n "x"'])
    assert '(ti:"stability" OR abs:"stability")' in query
    assert '(ti:"p-i-n  x " OR abs:"p-i-n  x ")' in query
    assert query.endswith("AND submittedDate:[201901010000 TO 210012312359]")
