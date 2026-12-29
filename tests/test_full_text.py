"""Tests for the excerpts taken from paper PDFs. No network."""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant import pipeline  # noqa: E402
from src.research_assistant.schemas import Paper  # noqa: E402
from src.research_assistant.summarize import full_text  # noqa: E402
from src.research_assistant.summarize.summarizer import summarize_from_abstract  # noqa: E402

FILLER = "Filler sentence about the topic.\n" * 300


def paper(url="http://arxiv.org/abs/2302.03192v2"):
    return Paper(paper_id="1", title="T", authors=[], year=2024, abstract="A", url=url)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(full_text.time, "sleep", lambda seconds: None)


@pytest.mark.parametrize(
    "methods, conclusions, end",
    [
        ("2 Methods", "6 Conclusion", "References"),
        ("III. MATERIALS AND METHODS", "V. DISCUSSION AND OUTLOOK", "ACKNOWLEDGMENTS"),
        ("3.1 Experimental setup", "Limitations", "Bibliography"),
    ],
)
def test_sections_are_found(methods, conclusions, end):
    text = f"Intro\n{FILLER}{methods}\nWe mea-\nsured it.\n{FILLER}{conclusions}\nIt works.\n{end}\n[1] Someone"
    first, second = full_text.extract_excerpts(text).split("\n[...]\n")
    assert first.startswith(f"{methods} We measured it.")
    assert second == f"{conclusions} It works."


def test_without_headings_uses_the_start_and_the_end():
    first, second = full_text.extract_excerpts(f"Start\n{FILLER}{FILLER}The end").split("\n[...]\n")
    assert first.startswith("Start")
    assert second.endswith("The end")


def test_short_body_is_not_repeated():
    text = "Methods\n" + "word " * 200 + "\nConclusion\nDone"
    assert full_text.extract_excerpts(text).count("Done") == 1


def test_scan_without_text_gives_nothing():
    assert full_text.extract_excerpts("1\n2\n3") is None


def test_only_arxiv_papers_are_downloaded(monkeypatch):
    monkeypatch.setattr(full_text, "_download", lambda url: pytest.fail("downloaded"))
    assert full_text.fetch_excerpts(paper("https://doi.org/10.1/x")) is None


@pytest.mark.parametrize("answer", [requests.ConnectionError("down"), b"<html>not a pdf</html>"])
def test_unreadable_pdf_gives_nothing(monkeypatch, answer):
    def download(url):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(full_text, "_download", download)
    assert full_text.fetch_excerpts(paper()) is None


@pytest.mark.parametrize("has_key, expected", [(True, "EXCERPTS"), (False, None)])
def test_pipeline_reads_full_text_only_with_a_key(monkeypatch, has_key, expected):
    seen = []

    def summarize(item, excerpts=None):
        seen.append(excerpts)
        return summarize_from_abstract(item)

    monkeypatch.setattr(pipeline, "get_client", lambda: object() if has_key else None)
    monkeypatch.setattr(pipeline, "fetch_excerpts", lambda item: "EXCERPTS")
    monkeypatch.setattr(pipeline, "search_papers", lambda topic, max_results: [paper()])
    monkeypatch.setattr(pipeline, "summarize_paper", summarize)
    monkeypatch.setattr(pipeline, "generate_report", lambda **kwargs: None)
    pipeline.run_research_pipeline("T", full_text=True)
    assert seen == [expected]
