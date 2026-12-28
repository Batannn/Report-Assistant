"""Tests for per-paper summarization. The LLM client is faked: no network, no API key."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.schemas import Paper  # noqa: E402
from src.research_assistant.summarize import summarizer  # noqa: E402

PAPER = Paper(
    paper_id="2401.00001",
    title="A Paper",
    authors=["Ada Lovelace"],
    year=2024,
    abstract="An abstract.",
    url="https://arxiv.org/abs/2401.00001",
)
ANSWER = {"objective": "o", "methodology": "m", "key_findings": "k", "limitations": "l"}


@pytest.fixture
def summarize_with(monkeypatch):
    """Summarize PAPER with an LLM that replies with the given content."""

    def run(content):
        message = SimpleNamespace(message=SimpleNamespace(content=content))
        create = lambda **kwargs: SimpleNamespace(choices=[message])  # noqa: E731
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(summarizer, "_get_client", lambda: client)
        return summarizer.summarize_paper(PAPER, pause_seconds=0)

    return run


def test_accepts_exactly_the_four_fields_the_prompt_asks_for(summarize_with):
    summary = summarize_with(json.dumps(ANSWER))
    assert summary.model_dump() == {**PAPER.model_dump(exclude={"abstract"}), **ANSWER}


def test_metadata_invented_by_the_llm_is_ignored(summarize_with):
    summary = summarize_with(json.dumps({**ANSWER, "title": "Wrong", "year": "unknown"}))
    assert (summary.title, summary.year) == ("A Paper", 2024)


@pytest.mark.parametrize("value", [None, "", "  ", []])
def test_empty_field_gets_a_placeholder(summarize_with, value):
    summary = summarize_with(json.dumps({**ANSWER, "limitations": value}))
    assert summary.limitations == summarizer.NOT_REPORTED
    assert summary.objective == "o"


def test_missing_field_gets_a_placeholder(summarize_with):
    summary = summarize_with(json.dumps({"objective": "o"}))
    assert summary.key_findings == summarizer.NOT_REPORTED


def test_list_of_points_is_joined(summarize_with):
    summary = summarize_with(json.dumps({**ANSWER, "key_findings": ["first", "second"]}))
    assert summary.key_findings == "first; second"


def test_without_api_key_uses_the_abstract(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert summarizer.summarize_paper(PAPER).key_findings == "An abstract."
