import re
from src.research_assistant.errors import ReportError
from src.research_assistant.llm import get_client, get_model
from src.research_assistant.report.citations import format_references, strip_references
from src.research_assistant.schemas import PaperSummary, ResearchReport


def generate_report(
    topic: str,
    summaries: list[PaperSummary],
    depth: str = "Standard",
    lab_data: str | None = None,
) -> ResearchReport:
    """Synthesize structured paper summaries into a cohesive Markdown research report.

    `lab_data` (Markdown from `summarize_lab_data`) is always included verbatim, so the
    measured values in the report never depend on the LLM copying them correctly. The
    reference list is built from the sources for the same reason.
    """
    client = get_client()

    references_block = format_references(summaries)

    if client is None:
        sections = [
            f"# Research Report: {topic}\n",
            "## 1. Executive Summary\n",
            f"This report synthesizes **{len(summaries)}** retrieved scientific publications on **{topic}**.\n",
            "## 2. Paper-by-Paper Breakdown\n",
        ]
        for idx, s in enumerate(summaries, start=1):
            sections.append(
                f"### [{idx}] {s.title} ({s.year})\n"
                f"- **Objective:** {s.objective}\n"
                f"- **Methodology:** {s.methodology}\n"
                f"- **Key Findings:** {s.key_findings}\n"
                f"- **Limitations:** {s.limitations}\n"
            )
        if lab_data:
            sections.append(f"## 3. Experimental Data\n\n{lab_data}\n")
        sections.append(f"## {4 if lab_data else 3}. References\n" + references_block)
        return ResearchReport(
            topic=topic,
            markdown_content="\n".join(sections),
            sources=summaries,
        )

    sources_context = "\n\n".join(
        f"[{idx}] Title: {s.title} ({s.year})\n"
        f"Objective: {s.objective}\n"
        f"Methodology: {s.methodology}\n"
        f"Findings: {s.key_findings}\n"
        f"Limitations: {s.limitations}"
        for idx, s in enumerate(summaries, start=1)
    )

    prompt = (
        f"Write a {depth.lower()} scientific literature report on the topic: '{topic}'.\n"
        "Use ONLY the provided sources and cite claims inline using [1], [2], etc.\n"
        "Structure the report in clean Markdown with these sections:\n"
        "1. Executive Summary\n"
        "2. Key Themes & Methodologies Across Studies\n"
        "3. Comparative Findings\n"
        "4. Research Gaps & Future Directions\n"
        "Do not write a reference list, it is appended to the report automatically.\n"
        "Write math as LaTeX between dollar signs.\n\n"
        f"SOURCES:\n{sources_context}"
    )
    if lab_data:
        prompt += (
            "\n\nThe user also measured the experimental data summarized below. In Comparative Findings, "
            "add a subsection relating it to the sources. Quote its values exactly, do not compute new "
            "statistics, do not cite it with a source number, and say so if the sources are not comparable. "
            "The full table is appended to the report automatically, so do not repeat it.\n\n"
            f"EXPERIMENTAL DATA:\n{lab_data}"
        )

    completion = client.chat.completions.create(
        model=get_model(),
        messages=[
            {"role": "system", "content": "You are an academic research synthesis assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    markdown = (completion.choices[0].message.content or "").strip()
    if not markdown:
        raise ReportError("The language model returned an empty report. Try again or use fewer papers.")
    # Many models delimit math with \( \) and \[ \], which Markdown does not support. \[1\] is a citation.
    markdown = re.sub(r"\\\[([\d\s,;–-]+)\\\]", r"[\1]", markdown)
    markdown = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m[1].strip()}$", markdown)
    markdown = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$$\n{m[1].strip()}\n$$", markdown, flags=re.DOTALL)
    markdown = strip_references(markdown) + f"\n\n## 5. References\n\n{references_block}"
    if lab_data:
        markdown += f"\n\n## Appendix: Experimental Data\n\n{lab_data}\n"

    return ResearchReport(
        topic=topic,
        markdown_content=markdown,
        sources=summaries,
    )