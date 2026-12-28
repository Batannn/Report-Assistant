"""Tests for lab data summaries and how they reach the report. No network, no API key."""
import io
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.report import generator  # noqa: E402
from src.research_assistant.summarize.lab_data import summarize_lab_data  # noqa: E402


def csv_summary(text, encoding="utf-8"):
    return summarize_lab_data(text.encode(encoding), "lab.csv")


def xlsx(**sheets):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, columns in sheets.items():
            pd.DataFrame(columns).to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "text",
    [
        "t,U\n1,2.5\n2,3.5\n3,6.0\n",
        "t;U\n1;2,5\n2;3,5\n3;6,0\n",
        "t\tU\n1\t2,5\n2\t3,5\n3\t6,0\n",
        "\ufefft;U\r\n1;2.5;\r\n\r\n2;3.5;\r\n3;6.0;\r\n",
    ],
    ids=["comma", "semicolon-decimal-comma", "tab-decimal-comma", "bom-blank-line-trailing-delimiter"],
)
def test_csv_dialects_give_the_same_statistics(text):
    summary = csv_summary(text)
    assert "**lab.csv**: 3 rows, 2 columns" in summary
    assert "| t | 3 | 2 | 1 | 1 | 2 | 3 |" in summary
    # mean 4, sample std sqrt((2.25 + 0.25 + 4) / 2) = 1.80278
    assert "| U | 3 | 4 | 1.80278 | 2.5 | 3.5 | 6 |" in summary


def test_single_column_with_decimal_commas():
    assert "| U | 2 | 2 | 0.707107 | 1.5 | 2 | 2.5 |" in csv_summary("U\n1,5\n2,5\n")


def test_decimal_commas_in_a_comma_separated_file_are_rejected():
    with pytest.raises(ValueError, match="Line 2 has 4 values but there are 2 columns"):
        csv_summary("t,U\n1,0,2,5\n")


def test_polish_windows_encoding():
    assert "| Napięcie |" in csv_summary("Napięcie;Prąd\n1;2\n", encoding="cp1250")


def test_left_out_values_are_reported():
    summary = csv_summary("sample,U\n1_1,1\n1_2,error\n1_3,\n1_4,inf\n1_5,3\n")
    assert "| U | 2 | 2 | 1.41421 | 1 | 2 | 3 |" in summary
    assert "- U: skipped 2 non-numeric value(s), e.g. 'error'" in summary
    assert "- U: 1 empty value(s)" in summary
    assert "- sample: no numeric values, not summarized" in summary


def test_single_measurement_has_no_std():
    assert "| U | 1 | 5 | n/a | 5 | 5 | 5 |" in csv_summary("U\n5\n")


def test_pipe_in_column_name_does_not_break_the_table():
    assert "| \\|U\\| | 1 |" in csv_summary("|U|\n5\n")


def test_xlsx_sheets():
    content = xlsx(
        Run1={"day": [date(2026, 1, 1), date(2026, 1, 2)], "U": [1, 3], "ok": [True, False]},
        Notes={"note": ["calibrated", "cold"]},
    )
    summary = summarize_lab_data(content, "lab.XLSX")
    assert "| U | 2 | 2 | 1.41421 | 1 | 2 | 3 |" in summary
    assert "- day: no numeric values" in summary
    assert "- ok: no numeric values" in summary
    assert "**lab.XLSX, sheet Notes**: no numeric columns, not summarized" in summary


@pytest.mark.parametrize(
    "content, filename, message",
    [
        (b"", "lab.csv", "No measurements"),
        (b"t,U\n", "lab.csv", "No measurements"),
        (b"a,b\nx,y\n", "lab.csv", "No numeric columns"),
        (b"not a zip", "lab.xlsx", "Could not read the Excel file"),
        (b"1", "lab.pdf", "Unsupported file type"),
    ],
)
def test_unusable_files_raise_value_error(content, filename, message):
    with pytest.raises(ValueError, match=message):
        summarize_lab_data(content, filename)


# ---------- report ----------

def test_report_without_api_key_includes_lab_data(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    markdown = generator.generate_report("T", [], lab_data="LAB TABLE").markdown_content
    assert "## 3. Experimental Data\n\nLAB TABLE" in markdown
    assert "## 4. References" in markdown
    assert "## 3. References" in generator.generate_report("T", []).markdown_content


@pytest.mark.parametrize("lab_data", ["LAB TABLE", None])
def test_llm_report_gets_lab_data_and_appends_it_verbatim(monkeypatch, lab_data):
    prompts = []

    def create(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="REPORT"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generator, "OpenAI", lambda **kwargs: client)

    markdown = generator.generate_report("T", [], lab_data=lab_data).markdown_content
    if lab_data:
        assert "EXPERIMENTAL DATA:\nLAB TABLE" in prompts[0]
        assert markdown == "REPORT\n\n## Appendix: Experimental Data\n\nLAB TABLE\n"
    else:
        assert "EXPERIMENTAL DATA" not in prompts[0]
        assert markdown == "REPORT"
