"""Tests for the .docx, .pdf and .tex exporters."""
import io
import sys
from pathlib import Path

import docx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.research_assistant.report.export import FORMATS, _math_to_text, to_docx, to_pdf, to_tex  # noqa: E402
from src.research_assistant.schemas import PaperSummary, ResearchReport  # noqa: E402


def make_report(markdown, topic="Topic"):
    sources = [
        PaperSummary(
            paper_id=str(n), title=f"Paper & {n}", authors=["Žofka Veselý"], year=2020, url=f"https://a.org/{n}#x",
            objective="", methodology="", key_findings="", limitations="",
        )
        for n in (1, 2)
    ]
    return ResearchReport(topic=topic, markdown_content=markdown, sources=sources)


def tex_body(markdown):
    return to_tex(make_report(markdown)).split("\\maketitle\n")[1].split("\\begin{thebibliography}")[0].strip()


FULL = """# Tytuł: ładowanie

## 1. Summary

Zażółć **gęślą** *jaźń* [1], `code`, $\\alpha^2$ and <b>html</b>.

$$
x = 1
$$

1. one
2. two
   - nested

   continued

> quote

| A | B |
| --- | ---: |
| [1] | 5% |

```
x = {1}
```

---

## 5. References

- **[1]** Old entry
"""


@pytest.mark.parametrize("suffix", list(FORMATS))
@pytest.mark.parametrize("markdown", [FULL, "", "Only text", "- list\n- only"])
def test_every_format_exports(suffix, markdown):
    data = FORMATS[suffix].export(make_report(markdown))
    assert isinstance(data, bytes)


# ---------- math ----------

@pytest.mark.parametrize(
    "latex, text",
    [
        (r"\alpha", "α"),
        (r"\frac{1}{2}", "1/2"),
        (r"\frac{a+b}{2}", "(a+b)/2"),
        (r"e^{-t/\tau}", "e^(-t/τ)"),
        (r"x^{\frac{1}{2}}", "x^(1/2)"),
        ("U_0", "U_0"),
    ],
)
def test_math_keeps_its_meaning_as_text(latex, text):
    assert _math_to_text(latex) == text


# ---------- docx ----------

def test_docx_content():
    document = docx.Document(io.BytesIO(to_docx(make_report(FULL))))
    paragraphs = [(p.style.name, p.text) for p in document.paragraphs]
    assert ("Heading 1", "Tytuł: ładowanie") in paragraphs
    assert ("List Number", "one") in paragraphs
    assert ("List Bullet 2", "nested") in paragraphs
    assert ("List Continue", "continued") in paragraphs
    assert [[cell.text for cell in row.cells] for row in document.tables[0].rows] == [["A", "B"], ["[1]", "5%"]]
    links = [rel.target_ref for rel in document.part.rels.values() if rel.is_external]
    assert "https://a.org/1#x" in links


def test_docx_numbered_lists_restart():
    document = docx.Document(io.BytesIO(to_docx(make_report("1. a\n2. b\n\ntext\n\n1. c"))))
    ids = {p.text: p._p.pPr.numPr.numId.val for p in document.paragraphs if p.style.name == "List Number"}
    assert ids["a"] == ids["b"] != ids["c"]


# ---------- pdf ----------

def test_pdf_handles_long_tables_and_special_characters():
    rows = "\n".join(f"| {i} | {'long & <text> ' * 60} |" for i in range(40))
    data = to_pdf(make_report(f"| A | B |\n| --- | --- |\n{rows}\n"))
    assert data.startswith(b"%PDF")


# ---------- latex ----------

def test_tex_citations():
    assert tex_body("A [1], [1, 2] and [9]") == r"A \cite{ref1}, \cite{ref1,ref2} and {[}9]"


def test_tex_escapes_text_but_not_math():
    assert tex_body(r"5% of a_b & $a_b$") == r"5\% of a\_b \& $a_b$"


def test_tex_dollar_amounts_are_not_math():
    assert tex_body("Costs $5 and $10") == r"Costs \$5 and \$10"


def test_tex_headings_lose_manual_numbers_and_references_are_replaced():
    tex = to_tex(make_report(FULL + "\n## Appendix\n\nData"))
    assert "\\title{Tytu{\\l}: {\\l}adowanie}" in tex
    assert "\\section{Summary}" in tex
    assert "Old entry" not in tex
    assert "\\section{Appendix}\n\nData" in tex
    assert "\\bibitem{ref2}" in tex and "\\url{https://a.org/2#x}" in tex


def test_tex_line_break_does_not_end_a_table_row():
    assert "a\\newline b & 1 \\\\" in tex_body("| A | B |\n| --- | --- |\n| a<br>b | 1 |")
