# Report-Assistant
# Research Assistant – Scientific Helper

An AI-assisted research tool that searches scientific publications on a given topic, summarizes relevant papers, and generates a structured research report with source references. **Primary focus:** producing clear, well-structured reports grounded in retrieved literature.

## Features

- **Literature Search:** Queries scientific publication sources by topic and filters.
- **Paper Summarization:** Extracts core contributions, methods, and key findings per paper.
- **Report Generation:** Synthesizes findings across sources into a structured report (overview, themes/methods, findings, gaps, references) and exports it.
- **Interactive Interface:** Allows users to enter a topic, inspect sources, and view or download generated reports.

## Team & Responsibilities

- **Project Lead: Natan Brzezinka** Report generation engine, pipeline integration, and export formatting.
- **Member 1:** Publication search & retrieval integration.
- **Member 2:** Document/abstract processing & per-paper summarization.
- **Member 3:** Prompt design, cross-paper synthesis & quality evaluation.
- **Member 4:** User interface, demo workflow & end-to-end testing.

## Project Structure

```text
src/
├── search/   # Publication search & metadata normalization
├── ingest/   # Text processing & paper-level summaries
├── report/   # Report structure, synthesis & formatting
└── ui/       # User interface
tests/        # Sample topics & checks
