import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from src.research_assistant.pipeline import run_research_pipeline
from src.research_assistant.summarize.lab_data import summarize_lab_data

load_dotenv()

st.set_page_config(page_title="Research Assistant", page_icon="📚", layout="wide")
st.title("📚 Research Assistant – Scientific Helper")
st.caption("Search scientific literature, summarize papers, and generate grounded reports.")

# Sidebar controls
with st.sidebar:
    st.header("Report Settings")
    max_papers = st.slider("Number of papers", min_value=2, max_value=10, value=5)
    depth = st.selectbox("Report depth", ["Brief", "Standard", "Detailed"], index=1)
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
    st.divider()
    st.markdown("**Pipeline Status**")
    if os.getenv("OPENAI_API_KEY"):
        st.success("LLM API Key detected")
    else:
        st.warning("No OPENAI_API_KEY set — running in abstract-fallback mode")

# Topic input bar
topic = st.text_input(
    "Research Topic",
    placeholder="e.g., Retrieval-Augmented Generation for scientific literature synthesis",
)
generate_clicked = st.button("Generate Report", type="primary", disabled=not topic.strip())

if "report" not in st.session_state:
    st.session_state.report = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if generate_clicked and topic.strip():
    st.session_state.chat_history = []
    with st.status("Running research pipeline...", expanded=True) as status:
        report = run_research_pipeline(
            topic=topic.strip(),
            max_papers=max_papers,
            depth=depth,
            on_progress=lambda msg: st.write(msg),
            lab_data=lab_data,
        )
        st.session_state.report = report
        status.update(label="Report generated!", state="complete", expanded=False)

# Main workspace tabs
if st.session_state.report is not None:
    report = st.session_state.report
    tab_report, tab_sources, tab_chat = st.tabs(
        ["📄 Generated Report", f"🔬 Retrieved Papers ({len(report.sources)})", "💬 Follow-up Q&A"]
    )

    with tab_report:
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=report.markdown_content,
            file_name="research_report.md",
            mime="text/markdown",
        )
        st.markdown(report.markdown_content)

    with tab_sources:
        for idx, src in enumerate(report.sources, start=1):
            with st.expander(f"[{idx}] {src.title} ({src.year})"):
                st.markdown(f"**Authors:** {', '.join(src.authors)}")
                st.markdown(f"**Link:** [{src.url}]({src.url})")
                st.markdown(f"**Objective:** {src.objective}")
                st.markdown(f"**Methodology:** {src.methodology}")
                st.markdown(f"**Key Findings:** {src.key_findings}")
                st.markdown(f"**Limitations:** {src.limitations}")

    with tab_chat:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        follow_up = st.chat_input("Ask a follow-up question about this report or its sources...")
        if follow_up:
            st.session_state.chat_history.append({"role": "user", "content": follow_up})
            with st.chat_message("user"):
                st.markdown(follow_up)

            with st.chat_message("assistant"):
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    reply = "Connect an `OPENAI_API_KEY` in `.env` to enable interactive follow-up Q&A over the report."
                else:
                    client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))
                    completion = client.chat.completions.create(
                        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                        messages=[
                            {
                                "role": "system",
                                "content": f"Answer questions grounded in this research report:\n\n{report.markdown_content}",
                            },
                            *st.session_state.chat_history,
                        ],
                    )
                    reply = completion.choices[0].message.content or ""
                st.markdown(reply)
                st.session_state.chat_history.append({"role": "assistant", "content": reply})