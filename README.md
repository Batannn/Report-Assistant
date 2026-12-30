# Research Assistant – Scientific & Lab Report Helper

An AI-powered research and academic writing assistant that searches scientific literature, extracts structured insights from papers, optionally integrates user-uploaded laboratory measurements, and generates structured university-ready reports (Markdown, Word `.docx`, PDF, and LaTeX `.tex`) grounded in real references.

---

## Project Vision & Core Idea

Writing scientific literature reviews and university laboratory reports requires finding credible papers, comparing methodologies, connecting experimental measurements to existing theory, and formatting citations cleanly. 

**Research Assistant** automates the heavy lifting while keeping outputs grounded in retrieved sources:
1. **Literature Retrieval:** Searches open academic repositories (arXiv with automatic OpenAlex, then Semantic Scholar, fallback) for relevant publications on a user-defined topic.
2. **Structured Paper Analysis:** Extracts each paper's objective, methodology, key findings, and limitations into a strict Pydantic schema.
3. **Lab Data Integration:** Parses uploaded experimental data (`.csv`, `.xlsx`) deterministically in Python to compute statistics before passing verified summaries to the LLM. The computed table is added to the report unchanged.
4. **Report Synthesis & Export:** Combines literature insights and experimental results into a structured academic report with inline citations (`[1]`, `[2]`, ...) and downloadable formats (`.md`, `.docx`, `.pdf`, `.tex`), plus a follow-up Q&A interface.

---

## Architecture & Project Structure

The codebase separates core pipeline logic (`src/research_assistant/`) from entry points (`main.py` for CLI testing and `app.py` for the Streamlit web studio), allowing every team member to develop and test independently.

```text
Report-Assistant/
├── README.md                        # Project overview, setup guide, and team workflow
├── requirements.txt                 # Python dependencies
├── .env.example                     # Template for API keys and model configuration
├── .gitignore                       # Ignores .venv/, .env, __pycache__/, generated outputs
├── main.py                          # CLI entry point for headless runs & testing
├── .streamlit/config.toml           # Colors and fonts of the web app (light and dark)
├── app.py                           # Streamlit web frontend (Report Studio + Follow-up Q&A)
└── src/
    └── research_assistant/
        ├── __init__.py
        ├── schemas.py               # Shared Pydantic contracts (Paper, PaperSummary, ResearchReport)
        ├── llm.py                   # Language model client and model name, used by every step
        ├── errors.py                # Messages for failures the user can fix
        ├── pipeline.py              # End-to-end orchestrator (Search -> Summarize -> Report)
        ├── search/
        │   ├── __init__.py
        │   └── arxiv_client.py      # Academic search connectors (arXiv + OpenAlex + Semantic Scholar fallbacks)
        ├── summarize/
        │   ├── __init__.py
        │   ├── summarizer.py        # Per-paper structured summarization
        │   ├── full_text.py         # Methods and conclusions from arXiv PDFs
        │   └── lab_data.py          # Statistics from uploaded .csv/.xlsx measurements
        └── report/
            ├── __init__.py
            ├── prompts.py           # Academic system, synthesis, and Q&A prompts
            ├── generator.py         # Cross-paper synthesis, citations, and file exporters
            ├── export.py            # .docx, .pdf and .tex export (fonts/ holds the PDF font)
            ├── citations.py         # Reference list, citation links and citation audit
            └── evaluation.py        # Report quality rubric and university-topic benchmark
```

---

## Team Roles & Responsibilities (5 Members)

| Role | Module / Files | Key Responsibilities |
| :--- | :--- | :--- |
| **1. Project Lead (Report Engine & Integration)** | `src/research_assistant/pipeline.py`<br>`src/research_assistant/report/generator.py` | Orchestrates the end-to-end pipeline, builds the report synthesis engine, implements university export formats (`.docx`, `.pdf`, `.tex`), and reviews Pull Requests. |
| **2. Literature Search Engineer** | `src/research_assistant/search/` | Maintains and expands publication search connectors (arXiv, OpenAlex, Semantic Scholar), handles rate limits (HTTP 429), deduplicates results, and adds year/keyword filters. |
| **3. Ingestion & Lab Data Engineer** | `src/research_assistant/summarize/` | Improves per-paper structured extraction, handles PDF/full-text parsing, and builds deterministic `pandas` summaries for uploaded `.csv`/`.xlsx` lab measurements. |
| **4. Prompt & Evaluation Specialist** | `src/research_assistant/report/`<br>`tests/` | Designs system/synthesis prompts for academic tone, verifies inline citation accuracy against retrieved abstracts, and benchmarks output quality on sample university topics. |
| **5. Frontend & UX Developer** | `app.py`<br>`main.py` | Builds and refines the Streamlit Report Studio UI (sidebar settings, file uploaders, progress indicators, download buttons, and follow-up Q&A chat) and prepares the final demo. |

---

## Prerequisites

* **Python 3.10+** (tested with Python 3.11–3.13)
* **Git**
* **Free LLM API Key (Recommended: Groq):**
  * Create a free account at [console.groq.com](https://console.groq.com) and generate an API key (`gsk_...`).
  * *(Note: The app also runs in an abstract-only fallback mode without an API key so you can test search and UI plumbing offline.)*

---

## Setup Guide (VS Code & PyCharm)

### Step 1: Clone the Repository

Open a terminal (PowerShell on Windows, Terminal on macOS/Linux) and run:

```bash
git clone https://github.com/Batannn/Report-Assistant
cd Report-Assistant
```

---

### Option A: Setup in VS Code

1. **Open the folder:** Launch VS Code -> **File > Open Folder...** -> select `Report-Assistant`.
2. **Install recommended extensions:** Install the official **Python** extension (`ms-python.python`) if prompted.
3. **Open the integrated terminal:** Press `` Ctrl + ` `` (or **Terminal > New Terminal**).
4. **Create and activate a virtual environment:**

   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
     *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, then re-run the activate command.)*

   * **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

5. **Select the interpreter in VS Code:** Press `Ctrl + Shift + P` (or `Cmd + Shift + P` on Mac) -> type **Python: Select Interpreter** -> choose `./.venv/Scripts/python.exe` (or `./.venv/bin/python`).
6. **Install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install streamlit arxiv openai pydantic python-dotenv
   ```
   *(Or `pip install -r requirements.txt` once `requirements.txt` is populated.)*

---

### Option B: Setup in PyCharm

1. **Open the project:** Launch PyCharm -> **Open** -> select the `Report-Assistant` folder.
2. **Configure the Python Interpreter:**
   * PyCharm usually detects the project and prompts to create a virtual environment automatically.
   * If not, go to **Settings / Preferences (`Ctrl + Alt + S`) > Project: Report-Assistant > Python Interpreter > Add Interpreter > Add Local Interpreter...**
   * Choose **Virtualenv Environment > New**, set the location to `<project-path>\.venv`, and click **OK**.
3. **Install dependencies:**
   * Open the **Terminal** tab at the bottom of PyCharm (verify `(.venv)` is shown in the prompt) and run:
     ```bash
     python -m pip install --upgrade pip
     pip install streamlit arxiv openai pydantic python-dotenv
     ```

---

### Step 2: Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` in the root `Report-Assistant/` directory and fill in your key (never commit this file to GitHub):

```env
# Using Groq Free Tier (OpenAI-compatible endpoint)
OPENAI_API_KEY=gsk_your_groq_api_key_here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b
```

*(You can also point `OPENAI_BASE_URL` to OpenAI, OpenRouter, or a local Ollama instance without changing any Python code.)*

---

## Running the Application

Ensure your `(.venv)` virtual environment is active before running either mode.

### 1. Web Application (Streamlit Report Studio)
```bash
streamlit run app.py
```
Open the local URL shown in the terminal (typically `http://localhost:8501`).

### 2. Command-Line Interface (CLI)
```bash
python main.py --topic "Large Language Models in Software Engineering" --papers 4 --depth Standard --out report.md
```
The extension of `--out` sets the format: `.md`, `.docx`, `.pdf` or `.tex`.

Add `--full-text` to summarize arXiv papers from their methods and conclusions too, not only the abstract.
It is slower and needs an API key.

Narrow the search with `--from-year 2020 --to-year 2024` and `--keyword stability` (repeat `--keyword` for more words).

Add `--lab-data measurements.csv` to include your own measurements (`.csv` or `.xlsx`, column names in the first row).
CSV columns may be separated by `,`, `;` or tabs; files with decimal commas must use `;` or tabs.

### 3. Quality Benchmark (Sample University Topics)
```bash
python -m src.research_assistant.report.evaluation --topics 3 --depth Standard --out benchmark.md
```

---

## Team Git Workflow

To avoid merge conflicts while working in parallel:

1. **Never push directly to `main`.** Always pull the latest `main` first:
   ```bash
   git checkout main
   git pull origin main
   ```
2. **Create a feature branch** named after your area (e.g., `feature/search-openalex`, `feature/lab-csv-upload`, `feature/docx-export`):
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Commit small, tested changes** and push your branch:
   ```bash
   git add .
   git commit -m "Add OpenAlex fallback and year filter to search"
   git push -u origin feature/your-feature-name
   ```
4. **Open a Pull Request** on GitHub and request a quick review from the Project Lead before merging into `main`.
5. **Respect `schemas.py`:** If you need to add fields to `Paper`, `PaperSummary`, or `ResearchReport`, announce it in the team chat first so everyone updates their module cleanly.

---