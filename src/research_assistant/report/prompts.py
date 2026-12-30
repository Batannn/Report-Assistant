"""System and synthesis prompts for academic report generation and follow-up Q&A."""
from src.research_assistant.schemas import PaperSummary

DEPTH_GUIDANCE: dict[str, str] = {
    "Brief": (
        "Target length: ~400-600 words (excluding references). "
        "Keep each section to one concise paragraph focused on core consensus, key numbers, and top gaps."
    ),
    "Standard": (
        "Target length: ~900-1,300 words (excluding references). "
        "Write 2-3 cohesive paragraphs per section comparing methodologies, quantitative outcomes, and limitations."
    ),
    "Detailed": (
        "Target length: ~1,600-2,200 words (excluding references). "
        "Provide an in-depth synthesis contrasting experimental setups, datasets, metrics, conflicting results, "
        "and open research problems across all sources."
    ),
}

REPORT_SYSTEM_PROMPT = (
    "You are an academic research synthesis assistant writing university-ready literature reviews.\n"
    "Style and grounding rules:\n"
    "- Write in formal, objective, third-person academic prose. Avoid conversational filler, "
    "self-references, promotional adjectives, and exclamation marks.\n"
    "- Use ONLY facts, methods, and numbers present in the provided sources (and experimental data, if given). "
    "Never invent statistics, sample sizes, metrics, or citations.\n"
    "- Cite every factual or quantitative claim inline using [1], [2], etc. matching the numbered sources.\n"
    "- Synthesize across papers rather than listing them one by one; explicitly note disagreements, "
    "methodological trade-offs, and evidence gaps."
)


def format_sources_context(summaries: list[PaperSummary]) -> str:
    """Format paper summaries into a numbered context block for the synthesis prompt."""
    return "\n\n".join(
        f"[{idx}] Title: {s.title} ({s.year})\n"
        f"Objective: {s.objective}\n"
        f"Methodology: {s.methodology}\n"
        f"Findings: {s.key_findings}\n"
        f"Limitations: {s.limitations}"
        for idx, s in enumerate(summaries, start=1)
    )


def build_report_messages(
    topic: str,
    summaries: list[PaperSummary],
    depth: str = "Standard",
    lab_data: str | None = None,
) -> list[dict[str, str]]:
    """Build [system, user] chat messages for synthesizing a structured academic report."""
    depth_key = depth if depth in DEPTH_GUIDANCE else "Standard"
    sources_context = format_sources_context(summaries)

    prompt = (
        f"Write a {depth_key.lower()} scientific literature report on the topic: '{topic}'.\n"
        f"{DEPTH_GUIDANCE[depth_key]}\n"
        "Use ONLY the provided sources and cite claims inline using [1], [2], etc. "
        "Ensure every relevant source is integrated into the discussion.\n"
        "Structure the report in clean Markdown starting with a level-1 title (# Research Report: ...) "
        "followed by these exact level-2 sections:\n"
        "## 1. Executive Summary\n"
        "## 2. Key Themes & Methodologies Across Studies\n"
        "## 3. Comparative Findings\n"
        "## 4. Research Gaps & Future Directions\n"
        "Do not write a reference list, it is appended to the report automatically.\n"
        "Write math as LaTeX between dollar signs ($...$ or $$...$$).\n\n"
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

    return [
        {"role": "system", "content": REPORT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def build_qa_system_prompt(report_markdown: str) -> str:
    """System prompt for follow-up Q&A grounded strictly in the generated report."""
    return (
        "You are an academic research assistant answering follow-up questions about the report below.\n"
        "Rules:\n"
        "- Answer concisely in a formal, objective academic tone.\n"
        "- Base your answer strictly on the report; cite the relevant inline source numbers ([1], [2], etc.).\n"
        "- If the report does not contain enough information to answer, state that explicitly instead of guessing.\n\n"
        f"REPORT:\n{report_markdown}"
    )
