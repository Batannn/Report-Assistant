"""Export a report as .docx, .pdf or .tex.

The Markdown is parsed once with markdown-it. Each exporter walks the same block tree and
formats the same inline `Span`s, so all formats support the same Markdown.
"""
import io
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pylatexenc.latex2text import LatexNodes2Text
from pylatexenc.latexencode import UnicodeToLatexEncoder
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Indenter, ListFlowable, ListItem, Paragraph
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

from src.research_assistant.report.citations import link_citations
from src.research_assistant.schemas import PaperSummary, ResearchReport

FONT_DIR = Path(__file__).parent / "fonts"
LINK_COLOR = "1F5C4A"


# ---------- Markdown ----------

@dataclass(frozen=True)
class Span:
    """A run of text with one formatting. For math, `text` is the LaTeX source."""

    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    math: bool = False
    url: str = ""


def _parse(markdown: str) -> list[SyntaxTreeNode]:
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    parser.use(dollarmath_plugin, allow_space=False, allow_digits=False, double_inline=True)
    return SyntaxTreeNode(parser.parse(markdown)).children


def _spans(node: SyntaxTreeNode, style: Span = Span("")) -> Iterator[Span]:
    if node.type == "text":  # LLMs use <br> for line breaks in table cells
        yield replace(style, text=re.sub(r"<br\s*/?>", "\n", node.content))
    elif node.type in ("code_inline", "image"):
        yield replace(style, text=node.content, code=node.type == "code_inline")
    elif node.type.startswith("math_"):
        yield replace(style, text=node.content.strip(), math=True)
    elif node.type == "softbreak":
        yield replace(style, text=" ")
    elif node.type == "hardbreak":
        yield replace(style, text="\n")
    else:
        if node.type == "strong":
            style = replace(style, bold=True)
        elif node.type == "em":
            style = replace(style, italic=True)
        elif node.type == "link":
            style = replace(style, url=str(node.attrs.get("href", "")))
        for child in node.children:
            yield from _spans(child, style)


def _plain(node: SyntaxTreeNode) -> str:
    return "".join(_math_to_text(span.text) if span.math else span.text for span in _spans(node))


def _math_to_text(latex: str) -> str:
    """Readable Unicode for formats without LaTeX math, like 'α = (a+b)/2'.

    Fractions and exponents get parentheses first, because dropping their braces
    would change the meaning: e^{-t/2} is not e^-t/2.
    """

    def group(text: str) -> str:
        return text if re.fullmatch(r"\\?\w+|\(.*\)", text.strip()) else f"({text})"

    previous = None
    while previous != latex:  # innermost braces first
        previous = latex
        latex = re.sub(
            r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", lambda m: f"{group(m[1])}/{group(m[2])}", latex
        )
        latex = re.sub(r"([\^_])\{([^{}]*)\}", lambda m: f"{m[1]}{group(m[2])} ", latex)
    return LatexNodes2Text(math_mode="text").latex_to_text(latex).strip()


def _table_cells(table: SyntaxTreeNode) -> tuple[list[list[SyntaxTreeNode]], list[bool]]:
    """Rows of cells (the header first) and, per column, whether it is right-aligned."""
    rows = [row.children for section in table.children for row in section.children]
    return rows, ["right" in str(cell.attrs.get("style", "")) for cell in rows[0]]


# ---------- Word ----------

def to_docx(report: ResearchReport) -> bytes:
    document = docx.Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Cm(2.5)
    for style in document.styles:
        if style.name == "Normal" or style.name.startswith("Heading"):
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            fonts.attrib.clear()  # drop theme fonts, which would win over the name set below
            style.font.name = "Cambria"
            if style.name != "Normal":
                style.font.color.rgb = RGBColor(0, 0, 0)
    document.styles["Normal"].font.size = Pt(11)
    document.core_properties.title = report.topic
    document.core_properties.author = ""
    _docx_page_number(section.footer.paragraphs[0])

    for node in _parse(link_citations(report.markdown_content, report.sources)):
        _docx_block(document, node)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _docx_block(document, node: SyntaxTreeNode, style: str | None = None, depth: int = 0) -> None:
    if node.type == "heading":
        _docx_inline(document.add_heading(level=int(node.tag[1])), node)
    elif node.type in ("paragraph", "math_block"):
        _docx_inline(document.add_paragraph(style=style), node)
    elif node.type in ("bullet_list", "ordered_list"):
        ordered = node.type == "ordered_list"
        level = min(depth + 1, 3)  # Word's template has three list levels
        name = ("List Number" if ordered else "List Bullet") + (f" {level}" if level > 1 else "")
        numbering = _docx_restart_numbering(document, name, int(node.attrs.get("start", 1))) if ordered else None
        for item in node.children:
            for position, child in enumerate(item.children):
                is_list = child.type.endswith("_list")
                item_style = name if position == 0 else f"List Continue{f' {level}' if level > 1 else ''}"
                _docx_block(document, child, item_style, depth + 1 if is_list else depth)
                if position == 0 and numbering is not None and not is_list:
                    properties = document.paragraphs[-1]._p.get_or_add_pPr().get_or_add_numPr()
                    properties.get_or_add_ilvl().val = 0
                    properties.get_or_add_numId().val = numbering
    elif node.type == "blockquote":
        for child in node.children:
            _docx_block(document, child, "Quote", depth)
    elif node.type == "table":
        rows, right = _table_cells(node)
        table = document.add_table(rows=len(rows), cols=len(right), style="Table Grid")
        for row_index, row in enumerate(rows):
            for column, cell in enumerate(row):
                paragraph = table.cell(row_index, column).paragraphs[0]
                _docx_inline(paragraph, cell, bold=row_index == 0)
                if right[column]:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        document.add_paragraph()
    elif node.type in ("fence", "code_block"):
        run = document.add_paragraph().add_run(node.content.rstrip("\n"))
        run.font.name = "Consolas"
    elif node.type != "hr":
        document.add_paragraph(node.content)


def _docx_inline(paragraph, node: SyntaxTreeNode, bold: bool = False) -> None:
    for span in _spans(node, Span("", bold=bold)):
        run = paragraph.add_run(_math_to_text(span.text) if span.math else span.text)
        run.bold = span.bold or None
        run.italic = span.italic or span.math or None
        if span.code:
            run.font.name = "Consolas"
        if span.url:
            run.font.color.rgb = RGBColor.from_string(LINK_COLOR)
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), paragraph.part.relate_to(span.url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
            run._r.addprevious(link)
            link.append(run._r)


def _docx_restart_numbering(document, style: str, start: int) -> int:
    """A new numbering instance, because Word otherwise continues the previous list."""
    numbering = document.part.numbering_part.element
    style_num = document.styles[style].element.pPr.numPr.numId.val
    abstract = numbering.num_having_numId(style_num).abstractNumId.val
    num = numbering.add_num(abstract)
    num.add_lvlOverride(ilvl=0).add_startOverride(start)
    return num.numId


def _docx_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


# ---------- PDF ----------

def _pdf_styles() -> dict[str, ParagraphStyle]:
    if "ReportSerif" not in pdfmetrics.getRegisteredFontNames():
        for suffix in ("", "-Bold", "-Italic", "-BoldItalic"):
            pdfmetrics.registerFont(TTFont(f"ReportSerif{suffix}", FONT_DIR / f"DejaVuSerif{suffix}.ttf"))
        pdfmetrics.registerFontFamily(
            "ReportSerif", "ReportSerif", "ReportSerif-Bold", "ReportSerif-Italic", "ReportSerif-BoldItalic"
        )
    body = ParagraphStyle("body", fontName="ReportSerif", fontSize=9.5, leading=14.5, spaceAfter=6)
    styles = {"body": body, "cell": ParagraphStyle("cell", body, fontSize=8, leading=11, spaceAfter=0)}
    styles["cell_right"] = ParagraphStyle("cell_right", styles["cell"], alignment=2)
    for level, size in enumerate((18, 13, 11, 10, 9.5, 9.5), start=1):
        styles[f"h{level}"] = ParagraphStyle(
            f"h{level}", body, fontSize=size, leading=size * 1.3, spaceBefore=size * 0.8, spaceAfter=6, keepWithNext=1
        )
    return styles


def to_pdf(report: ResearchReport) -> bytes:
    buffer = io.BytesIO()
    margin = 2.5 * cm
    template = SimpleDocTemplate(
        buffer, pagesize=A4, title=report.topic, author="",
        leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin,
    )
    styles = _pdf_styles()
    nodes = _parse(link_citations(report.markdown_content, report.sources))
    story = [flowable for node in nodes for flowable in _pdf_block(node, styles, template.width)]

    def page_number(canvas, _) -> None:
        canvas.setFont("ReportSerif", 8)
        canvas.drawCentredString(A4[0] / 2, 1.3 * cm, str(canvas.getPageNumber()))

    template.build(story or [Paragraph("", styles["body"])], onFirstPage=page_number, onLaterPages=page_number)
    return buffer.getvalue()


def _pdf_block(node: SyntaxTreeNode, styles: dict[str, ParagraphStyle], width: float) -> list:
    if node.type == "heading":
        return [Paragraph(_pdf_inline(node), styles[node.tag])]
    if node.type in ("paragraph", "math_block"):
        return [Paragraph(_pdf_inline(node), styles["body"])]
    if node.type in ("bullet_list", "ordered_list"):
        ordered = node.type == "ordered_list"
        items = [
            ListItem([flowable for child in item.children for flowable in _pdf_block(child, styles, width - 18)])
            for item in node.children
        ]
        return [
            ListFlowable(
                items,
                bulletType="1" if ordered else "bullet",
                start=int(node.attrs.get("start", 1)) if ordered else "•",
                bulletFormat="%s." if ordered else None,
                bulletFontName="ReportSerif",
                bulletFontSize=9.5,
                leftIndent=18,
            )
        ]
    if node.type == "blockquote":
        inner = [flowable for child in node.children for flowable in _pdf_block(child, styles, width - 18)]
        return [Indenter(left=18), *inner, Indenter(left=-18)]
    if node.type == "table":
        rows, right = _table_cells(node)
        weights = [min(max(max(len(_plain(row[i])) for row in rows), 6), 40) for i in range(len(right))]
        cells = [
            [
                Paragraph(_pdf_inline(cell, bold=index == 0), styles["cell_right" if right[column] else "cell"])
                for column, cell in enumerate(row)
            ]
            for index, row in enumerate(rows)
        ]
        table = Table(
            cells, colWidths=[width * weight / sum(weights) for weight in weights],
            repeatRows=1, splitInRow=1, spaceBefore=4, spaceAfter=10,
        )
        rule = colors.HexColor("#c8c8ca")
        table.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, rule), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return [table]
    if node.type == "hr":
        return [HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#c8c8ca"), spaceAfter=6)]
    text = escape(node.content.rstrip("\n")).replace(" ", "\u00a0").replace("\n", "<br/>")
    return [Paragraph(text, styles["body"])]


def _pdf_inline(node: SyntaxTreeNode, bold: bool = False) -> str:
    parts = []
    for span in _spans(node, Span("", bold=bold)):
        text = escape(_math_to_text(span.text) if span.math else span.text).replace("\n", "<br/>")
        if span.code:
            text = f'<font backColor="#f0f0f1">{text}</font>'
        if span.italic or span.math:
            text = f"<i>{text}</i>"
        if span.bold:
            text = f"<b>{text}</b>"
        if span.url:
            text = f'<a href={quoteattr(span.url)} color="#{LINK_COLOR}">{text}</a>'
        parts.append(text)
    return "".join(parts)


# ---------- LaTeX ----------

_TEX_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,textcomp}
\usepackage[margin=2.5cm]{geometry}
\usepackage{booktabs,tabularx}
\usepackage[hidelinks]{hyperref}
"""
_TEX_SECTIONS = ("section", "subsection", "subsubsection", "paragraph")
_tex_encoder = UnicodeToLatexEncoder(unknown_char_policy="keep", unknown_char_warning=False)


def to_tex(report: ResearchReport) -> str:
    r"""LaTeX source with \cite commands and a thebibliography built from the sources."""
    nodes = _parse(report.markdown_content)
    title = _tex_text(f"Research Report: {report.topic}")
    top_headings = [node for node in nodes if node.type == "heading" and node.tag == "h1"]
    if nodes and top_headings == nodes[:1]:
        title = _tex_inline(nodes.pop(0), 0)

    levels = [int(node.tag[1]) for node in nodes if node.type == "heading"]
    top = min(levels, default=1)
    body: list[str] = []
    skipped_level = 0  # inside the Markdown reference list, which thebibliography replaces
    for node in nodes:
        if node.type == "heading":
            level = int(node.tag[1])
            text = re.sub(r"^\d+(\.\d+)*[.)]\s+", "", _plain(node))
            if skipped_level and level > skipped_level:
                continue
            skipped_level = level if text.strip(" :").lower() in ("references", "bibliography") else 0
            if skipped_level:
                continue
            command = _TEX_SECTIONS[min(level - top, len(_TEX_SECTIONS) - 1)]
            heading = re.sub(r"^\d+(\.\d+)*[.)]\s+", "", _tex_inline(node, 0))
            body.append(f"\\{command}{{{heading}}}")
        elif not skipped_level:
            body.append(_tex_block(node, len(report.sources)))

    parts = [_TEX_PREAMBLE, f"\\title{{{title}}}\n\\author{{}}\n\\date{{\\today}}\n", "\\begin{document}\n\\maketitle\n"]
    parts.append("\n\n".join(body) + "\n")
    if report.sources:
        parts.append(_tex_bibliography(report.sources))
    parts.append("\\end{document}\n")
    return "\n".join(parts)


def _tex_bibliography(sources: list[PaperSummary]) -> str:
    items = []
    for number, source in enumerate(sources, start=1):
        link = f" \\url{{{_tex_url(source.url, escaped=False)}}}" if source.url else ""
        items.append(
            f"\\bibitem{{ref{number}}} {_tex_text(', '.join(source.authors))} ({source.year}). "
            f"\\emph{{{_tex_text(source.title)}}}.{link}"
        )
    return "\\begin{thebibliography}{99}\n" + "\n".join(items) + "\n\\end{thebibliography}\n"


def _tex_block(node: SyntaxTreeNode, source_count: int) -> str:
    if node.type == "heading":
        return f"\\paragraph{{{_tex_inline(node, 0)}}}"
    if node.type == "paragraph":
        return _tex_inline(node, source_count)
    if node.type == "math_block":
        return f"\\[\n{node.content.strip()}\n\\]"
    if node.type in ("bullet_list", "ordered_list"):
        name = "enumerate" if node.type == "ordered_list" else "itemize"
        items = "\n".join(
            "\\item " + "\n\n".join(_tex_block(child, source_count) for child in item.children)
            for item in node.children
        )
        return f"\\begin{{{name}}}\n{items}\n\\end{{{name}}}"
    if node.type == "blockquote":
        inner = "\n\n".join(_tex_block(child, source_count) for child in node.children)
        return f"\\begin{{quote}}\n{inner}\n\\end{{quote}}"
    if node.type == "table":
        rows, right = _table_cells(node)
        lines = [" & ".join(_tex_inline(cell, source_count) for cell in row) + r" \\" for row in rows]
        columns = "".join("r" if is_right else ">{\\raggedright\\arraybackslash}X" for is_right in right)
        if all(right):
            columns = "X" + columns[1:]
        return "\n".join(
            [f"\\noindent\\begin{{tabularx}}{{\\linewidth}}{{{columns}}}", "\\toprule", lines[0], "\\midrule"]
            + lines[1:] + ["\\bottomrule", "\\end{tabularx}"]
        )
    if node.type == "hr":
        return "\\medskip\\hrule\\medskip"
    lines = [_tex_text(line).replace(" ", "~") for line in node.content.rstrip("\n").split("\n")]
    return "\\noindent\\texttt{" + "\\\\\n".join(lines) + "}"


def _tex_inline(node: SyntaxTreeNode, source_count: int) -> str:
    parts = []
    for span in _spans(node):
        if span.math:
            text = f"${span.text}$"
        elif span.code or span.url:
            text = _tex_text(span.text)
        else:
            text = _tex_citations(span.text, source_count)
        if span.code:
            text = f"\\texttt{{{text}}}"
        if span.italic:
            text = f"\\emph{{{text}}}"
        if span.bold:
            text = f"\\textbf{{{text}}}"
        if span.url:
            text = f"\\href{{{_tex_url(span.url)}}}{{{text}}}"
        parts.append(text)
    return "".join(parts)


def _tex_citations(text: str, source_count: int) -> str:
    """Escape `text`, turning [n] and [1, 2] into \\cite when all numbers are known sources."""
    parts = []
    position = 0
    for match in re.finditer(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", text):
        numbers = [int(number) for number in re.findall(r"\d+", match[1])]
        if all(1 <= number <= source_count for number in numbers):
            parts.append(_tex_text(text[position:match.start()]))
            parts.append("\\cite{" + ",".join(f"ref{number}" for number in numbers) + "}")
            position = match.end()
    parts.append(_tex_text(text[position:]))
    return "".join(parts)


def _tex_text(text: str) -> str:
    encoded = "\\newline ".join(_tex_encoder.unicode_to_latex(line) for line in text.split("\n"))
    return encoded.replace("[", "{[}")  # a bare [ after \item or \\ would start an option


def _tex_url(url: str, escaped: bool = True) -> str:
    """URL for \\href, or for \\url with escaped=False, which takes special characters as they are."""
    url = url.replace("\\", "%5C").replace("{", "%7B").replace("}", "%7D")
    return re.sub(r"([%#&])", r"\\\1", url) if escaped else url


# ---------- public ----------

@dataclass(frozen=True)
class Format:
    label: str
    mime: str
    export: Callable[[ResearchReport], bytes]


FORMATS = {
    ".pdf": Format("PDF", "application/pdf", to_pdf),
    ".docx": Format(
        "Word", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", to_docx
    ),
    ".tex": Format("LaTeX", "application/x-tex", lambda report: to_tex(report).encode("utf-8")),
    ".md": Format("Markdown", "text/markdown", lambda report: report.markdown_content.encode("utf-8")),
}
