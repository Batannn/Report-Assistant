import os
import time
from openai import OpenAI
from pydantic import BaseModel, field_validator
from src.research_assistant.schemas import Paper, PaperSummary

NOT_REPORTED = "Not reported in the abstract."


class _Extraction(BaseModel):
    """The four fields the LLM is asked for; metadata always comes from the retrieved Paper."""

    objective: str = NOT_REPORTED
    methodology: str = NOT_REPORTED
    key_findings: str = NOT_REPORTED
    limitations: str = NOT_REPORTED

    @field_validator("*", mode="before")
    @classmethod
    def _to_text(cls, value: object) -> object:
        """Models sometimes answer null, "" or a list of points instead of a string."""
        if isinstance(value, list):
            value = "; ".join(str(item).strip() for item in value if item)
        if value is None or (isinstance(value, str) and not value.strip()):
            return NOT_REPORTED
        return value


def _get_client() -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def summarize_paper(paper: Paper, pause_seconds: float = 1.5) -> PaperSummary:
    """Summarize a single paper into structured fields using Groq / OpenAI-compatible API."""
    client = _get_client()

    if client is None:
        return PaperSummary(
            paper_id=paper.paper_id,
            title=paper.title,
            authors=paper.authors,
            year=paper.year,
            url=paper.url,
            objective=f"Investigates topics related to: {paper.title}.",
            methodology="Extracted from abstract (set OPENAI_API_KEY in .env for LLM extraction).",
            key_findings=paper.abstract[:280] + ("..." if len(paper.abstract) > 280 else ""),
            limitations="Full-text limitations not parsed in fallback mode.",
        )

    model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
    prompt = (
        "Analyze the scientific paper abstract below and return ONLY a valid JSON object "
        "with exact string keys: \"objective\", \"methodology\", \"key_findings\", \"limitations\".\n"
        "Stay strictly grounded in the abstract; do not invent facts.\n\n"
        f"Title: {paper.title} ({paper.year})\n"
        f"Abstract: {paper.abstract}"
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a precise scientific literature analyst. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    raw_json = completion.choices[0].message.content or "{}"
    data = _Extraction.model_validate_json(raw_json)

    if pause_seconds > 0:
        time.sleep(pause_seconds)

    return PaperSummary(
        paper_id=paper.paper_id,
        title=paper.title,
        authors=paper.authors,
        year=paper.year,
        url=paper.url,
        objective=data.objective,
        methodology=data.methodology,
        key_findings=data.key_findings,
        limitations=data.limitations,
    )