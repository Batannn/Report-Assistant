from pydantic import BaseModel, Field


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    year: int
    abstract: str
    url: str


class PaperSummary(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    year: int
    url: str
    objective: str = Field(description="Main problem or goal of the paper")
    methodology: str = Field(description="Methods, models, or experiments used")
    key_findings: str = Field(description="Main quantitative or qualitative results")
    limitations: str = Field(description="Notable limitations or open questions")


class ResearchReport(BaseModel):
    topic: str
    markdown_content: str
    sources: list[PaperSummary]