import os
from datetime import date
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv
from src.research_assistant.errors import describe_error
from src.research_assistant.llm import get_client, get_model
from src.research_assistant.pipeline import run_research_pipeline
from src.research_assistant.report.citations import check_citations, link_citations
from src.research_assistant.report.export import FORMATS
from src.research_assistant.report.prompts import build_qa_system_prompt
from src.research_assistant.summarize.lab_data import summarize_lab_data

load_dotenv()

# Colors, fonts and radii live in .streamlit/config.toml; this only covers what the theme cannot.
STYLE = """
<style>
.stMainBlockContainer { max-width: 1120px; padding: 64px 32px 80px; }
.stSidebar h2 { padding-bottom: 16px; }
.stForm { margin-bottom: 16px; }
/* The accent is too dark for small text on the dark theme */
[role="tab"][aria-selected="true"], [data-testid="stSliderThumbValue"] { color: inherit; }

/* The report, set like a journal page */
.st-key-sheet {
    background: light-dark(#ffffff, #19191b);
    border: 1px solid color-mix(in srgb, currentColor 10%, transparent);
    border-radius: 12px;
    padding: 48px 56px;
}
.st-key-sheet p, .st-key-sheet li {
    font-family: "Source Serif", serif;
    font-size: 16px;
    line-height: 26px;
}
.st-key-sheet strong { font-weight: 600; }
.st-key-sheet table { font-size: 14px; font-variant-numeric: tabular-nums; }
@media (max-width: 640px) {
    .stMainBlockContainer { padding: 56px 16px 64px; }
    .st-key-sheet { padding: 24px 20px; }
}
</style>
"""


AVATARS = {"user": ":material/person:", "assistant": ":material/menu_book:"}


def outline(has_key: bool, has_lab_data: bool, max_papers: int) -> list[tuple[str, str]]:
    """Sections of the report that will be generated, as (title, what it holds)."""
    if has_key:
        sections = [
            ("Executive summary", "The state of the topic in a few paragraphs"),
            ("Key themes and methodologies", f"How up to {max_papers} studies approach the problem"),
            ("Comparative findings", "Where the results agree and where they differ"),
            ("Research gaps", "Open questions named by the papers"),
            ("References", "Every cited paper with a link"),
        ]
        lab = ("Appendix: experimental data", "Your measurements, computed locally")
        return sections + [lab] if has_lab_data else sections
    sections = [
        ("Executive summary", "What was searched and how many papers were found"),
        ("Paper-by-paper breakdown", f"Up to {max_papers} papers, each with an excerpt from its abstract"),
        ("References", "Every listed paper with a link"),
    ]
    if has_lab_data:
        sections.insert(2, ("Experimental data", "Your measurements, computed locally"))
    return sections


def show_error(exc: Exception) -> None:
    """Show an expected failure as a message; let bugs surface with their traceback."""
    message = describe_error(exc)
    if message is None:
        raise exc
    st.error(message)


st.set_page_config(page_title="Research Assistant", page_icon=":material/menu_book:", layout="wide")
st.html(STYLE)
st.session_state.setdefault("report", None)
st.session_state.setdefault("chat_history", [])

api_key = os.getenv("OPENAI_API_KEY")

with st.sidebar:
    st.header("Research Assistant")
    max_papers = st.slider("Number of papers", min_value=2, max_value=10, value=5)
    depth = st.selectbox("Report depth", ["Brief", "Standard", "Detailed"], index=1)
    with st.expander("Filters"):
        this_year = date.today().year
        from_column, to_column = st.columns(2)
        year_from = from_column.number_input("From year", 1900, this_year, value=None, placeholder="Any")
        year_to = to_column.number_input("To year", 1900, this_year, value=None, placeholder="Any")
        keywords = st.text_input(
            "Required words",
            placeholder="perovskite, stability",
            help="Separated by commas. Each one must appear in the title or abstract.",
        )
    full_text = st.toggle(
        "Read full papers",
        disabled=not api_key,
        help="Uses methods and conclusions from arXiv PDFs, not only abstracts. Slower, needs an API key.",
    )
    lab_file = st.file_uploader(
        "Lab measurements (optional)",
        type=["csv", "xlsx"],
        help="First row: column names. Statistics are computed locally and added to the report.",
    )
    lab_data = None
    if lab_file is not None:
        try:
            lab_data = summarize_lab_data(lab_file.getvalue(), lab_file.name)
        except ValueError as exc:
            st.error(f"Lab data not used: {exc}")
        else:
            with st.expander("Lab data summary"):
                st.markdown(lab_data)
    if api_key:
        st.markdown(":small[:green[●] API key found]")
    else:
        st.markdown(
            ":small[:orange[●] No API key]  \n:small[:gray[Reports list abstracts without a synthesis. "
            "Set OPENAI_API_KEY in .env to change that.]]"
        )

report = st.session_state.report

if report is None:
    st.title("Turn a topic into a report with cited papers")
    st.markdown(":gray[Searches open scientific repositories, summarizes each paper and links citations to their sources]")

with st.form("topic_form", border=False):
    topic_column, button_column = st.columns([5, 1], vertical_alignment="bottom")
    topic = topic_column.text_input(
        "Research topic", placeholder="Retrieval-augmented generation for literature reviews"
    ).strip()
    submitted = button_column.form_submit_button("Generate report", type="primary", width="stretch")

if submitted and not topic:
    st.warning("Enter a research topic first")
elif submitted and year_from and year_to and year_from > year_to:
    st.warning("The first year must not be after the last one")
elif submitted:
    try:
        with st.status("Generating the report", expanded=True):
            new_report = run_research_pipeline(
                topic=topic,
                max_papers=max_papers,
                depth=depth,
                on_progress=st.write,
                lab_data=lab_data,
                full_text=full_text,
                year_from=year_from,
                year_to=year_to,
                required_keywords=keywords.split(","),
            )
    except Exception as exc:
        show_error(exc)
    else:
        st.session_state.report = new_report
        st.session_state.chat_history = []
        st.rerun()

if report is None:
    sheet_column, rail_column = st.columns([3, 1], gap="large")
    with sheet_column.container(key="sheet"):
        st.subheader("What the report will contain")
        sections = outline(bool(api_key), lab_data is not None, max_papers)
        for number, (title, description) in enumerate(sections, start=1):
            st.markdown(f"{number}. **{title}**  \n:gray[{description}]")
    with rail_column:
        st.markdown(
            "**Where it searches**  \n"
            ":small[:gray[arXiv first, then other open repositories if it is unavailable]]"
        )
        st.markdown(
            "**Your measurements**  \n"
            ":small[:gray[CSV or Excel with column names in the first row. "
            "With decimal commas, separate CSV columns with semicolons.]]"
        )
else:
    tab_report, tab_sources, tab_chat = st.tabs(["Report", f"Papers ({len(report.sources)})", "Questions"])

    with tab_report:
        sheet_column, rail_column = st.columns([3, 1], gap="large")
        with sheet_column.container(key="sheet"):
            st.markdown(link_citations(report.markdown_content, report.sources))
        with rail_column:
            suffix = st.selectbox("Format", list(FORMATS), format_func=lambda key: FORMATS[key].label)
            st.download_button(
                "Download",
                data=lambda: FORMATS[suffix].export(report),  # built on click
                file_name=f"research_report{suffix}",
                mime=FORMATS[suffix].mime,
                icon=":material/download:",
                width="stretch",
            )
            for number, source in enumerate(report.sources, start=1):
                citation = link_citations(f"[{number}]", report.sources)
                st.markdown(f"{citation} :small[{source.title}, {source.year}]")
            problems = check_citations(report)
            if problems:
                with st.expander(f"Citations to check ({len(problems)})"):
                    for problem in problems:
                        st.markdown(f":small[{problem}]")

    with tab_sources:
        for number, source in enumerate(report.sources, start=1):
            with st.expander(f"[{number}] {source.title} ({source.year})"):
                st.markdown(f":gray[{', '.join(source.authors)}]")
                st.markdown(f"**Objective**  \n{source.objective}")
                st.markdown(f"**Methodology**  \n{source.methodology}")
                st.markdown(f"**Key findings**  \n{source.key_findings}")
                st.markdown(f"**Limitations**  \n{source.limitations}")
                if source.url:
                    st.markdown(f"[Open on {urlparse(source.url).netloc}](<{source.url}>)")

    with tab_chat:
        if not api_key:
            st.markdown(":gray[Set `OPENAI_API_KEY` in `.env` to ask questions about this report]")
        elif not st.session_state.chat_history:
            st.markdown(":gray[Answers are based on this report only]")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
                st.markdown(link_citations(msg["content"], report.sources))

        follow_up = st.chat_input("Ask about this report", disabled=not api_key)
        if follow_up:
            st.session_state.chat_history.append({"role": "user", "content": follow_up})
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.markdown(follow_up)

            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                try:
                    completion = get_client().chat.completions.create(
                        model=get_model(),
                        messages=[
                            {
                                "role": "system",
                                "content": build_qa_system_prompt(report.markdown_content),
                            },
                            *st.session_state.chat_history,
                        ],
                    )
                except Exception as exc:
                    st.session_state.chat_history.pop()  # so that the question can be asked again
                    show_error(exc)
                else:
                    reply = completion.choices[0].message.content or ""
                    st.markdown(link_citations(reply, report.sources))
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
