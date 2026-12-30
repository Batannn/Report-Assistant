"""Tests for academic synthesis and follow-up Q&A prompts."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.report.prompts import (  # noqa: E402
    DEPTH_GUIDANCE,
    REPORT_SYSTEM_PROMPT,
    build_qa_system_prompt,
    build_report_messages,
)
from src.research_assistant.schemas import PaperSummary  # noqa: E402

SUMMARY = PaperSummary(
    paper_id="2401.00001",
    title="Perovskite Stability",
    authors=["Ada Lovelace"],
    year=2024,
    url="https://arxiv.org/abs/2401.00001",
    objective="Measure humidity degradation.",
    methodology="Accelerated aging at 85% RH.",
    key_findings="Retained 92.4% efficiency after 500 hours.",
    limitations="Single encapsulation material tested.",
)


@pytest.mark.parametrize("depth", ["Brief", "Standard", "Detailed"])
def test_report_messages_include_depth_guidance_and_required_sections(depth):
    messages = build_report_messages("Perovskite cells", [SUMMARY], depth=depth)
    assert len(messages) == 2
    assert messages[0] == {"role": "system", "content": REPORT_SYSTEM_PROMPT}
    user_prompt = messages[1]["content"]
    assert DEPTH_GUIDANCE[depth] in user_prompt
    for heading in (
        "## 1. Executive Summary",
        "## 2. Key Themes & Methodologies Across Studies",
        "## 3. Comparative Findings",
        "## 4. Research Gaps & Future Directions",
    ):
        assert heading in user_prompt
    assert "[1] Title: Perovskite Stability (2024)" in user_prompt


def test_unknown_depth_falls_back_to_standard():
    messages = build_report_messages("Topic", [SUMMARY], depth="Ultra")
    assert DEPTH_GUIDANCE["Standard"] in messages[1]["content"]


def test_lab_data_instructions_are_added_only_when_provided():
    without_lab = build_report_messages("Topic", [SUMMARY])
    with_lab = build_report_messages("Topic", [SUMMARY], lab_data="| U | 1.67 |")
    assert "EXPERIMENTAL DATA:" not in without_lab[1]["content"]
    assert "EXPERIMENTAL DATA:\n| U | 1.67 |" in with_lab[1]["content"]
    assert "do not compute new statistics" in with_lab[1]["content"]


def test_qa_system_prompt_grounds_answers_in_report():
    prompt = build_qa_system_prompt("# Research Report\n\nEfficiency was 92.4% [1].")
    assert "Efficiency was 92.4% [1]." in prompt
    assert "strictly on the report" in prompt
