import os
from openai import OpenAI
from src.research_assistant.schemas import Paper, PaperSummary


def _get_client() -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("OPENAI_BASE_URL")  # Optional: works with OpenRouter, Ollama, Gemini OpenAI-compat, etc.
    return OpenAI(api_key=api_key, base_url=base_url)


def summarize_paper(paper: Paper) -> PaperSummary:
    """Summarize a single paper into structured fields."""
    client = _get_client()

    # Fallback when no API key is configured yet so teammates can still test the app
    if client is None:
        return PaperSummary(
            paper_id=paper.paper_id,
            title=paper.title,
            authors=paper.authors,
            year=paper.year,
            url=paper.url,
            objective=f"Investigates topics related to: {paper.title}.",
            methodology="Extracted from abstract (connect LLM API key for deep extraction).",
            key_findings=paper.abstract[:280] + ("..." if len(paper.abstract) > 280 else ""),
            limitations="Full-text limitations not parsed in abstract-only fallback mode.",
        )

    prompt = (
        "Analyze the following scientific paper abstract and extract four concise fields:\n"
        "1. Objective\n2. Methodology\n3. Key Findings\n4. Limitations\n"
        "Stay strictly grounded in the provided text. Do not invent facts.\n\n"
        f"Title: {paper.title} ({paper.year})\n"
        f"Abstract: {paper.abstract}"
    )

    response = client.beta.chat.completions.parse(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": "You are a precise scientific literature analyst."},
            {"role": "user", "content": prompt},
        ],
        response_format=PaperSummary,
    )
    parsed = response.choices[0].message.parsed
    parsed.paper_id = paper.paper_id
    parsed.title = paper.title
    parsed.authors = paper.authors
    parsed.year = paper.year
    parsed.url = paper.url
    return parsed