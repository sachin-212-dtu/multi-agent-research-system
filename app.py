import streamlit as st

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔎",
    layout="wide",
)

# ---------------------------------------------------------------- pipeline
# Same 4 steps as pipeline.py, but each step reports progress to the UI.
# pipeline.py itself stays untouched and still works in the terminal.


def run_pipeline_with_ui(topic: str) -> dict:
    state = {}

    # Step 1 - search agent
    with st.status("Step 1 - Search agent is working ...", expanded=True) as status:
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [(
                "user",
                f"Find recent,reliable and detailed information about:{topic}",
            )]
        })
        state["search_results"] = search_result["messages"][-1].content
        st.write(state["search_results"])
        status.update(label="Step 1 - Search complete", state="complete", expanded=False)

    # Step 2 - reader agent
    with st.status("Step 2 - Reader agent is scraping top resources ...", expanded=True) as status:
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke({
            "messages": [(
                "user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:800]}",
            )]
        })
        state["scraped_content"] = reader_result["messages"][-1].content
        st.write(state["scraped_content"])
        status.update(label="Step 2 - Scraping complete", state="complete", expanded=False)

    # Step 3 - writer chain
    with st.status("Step 3 - Writer is drafting the report ...", expanded=True) as status:
        research_combined = (
            f"SEARCH RESULTS : \n {state['search_results']} \n\n"
            f"DETAILED SCRAPPED CONTENT: \n {state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke({
            "topic": topic,
            "research": research_combined,
        })
        status.update(label="Step 3 - Report drafted", state="complete", expanded=False)

    # Step 4 - critic chain
    with st.status("Step 4 - Critic is reviewing the report ...", expanded=True) as status:
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        status.update(label="Step 4 - Review complete", state="complete", expanded=False)

    return state


# ---------------------------------------------------------------- helpers


def as_text(value) -> str:
    """Chains may return a str or a message object; always give back text."""
    return value if isinstance(value, str) else getattr(value, "content", str(value))


# ---------------------------------------------------------------- UI

st.title("🔎 Multi-Agent Research System")
st.caption("Search agent → Reader agent → Writer → Critic")

with st.sidebar:
    st.header("About")
    st.markdown(
        "1. **Search agent** finds recent sources\n"
        "2. **Reader agent** scrapes the best one\n"
        "3. **Writer** drafts the report\n"
        "4. **Critic** reviews it"
    )
    if st.button("Clear results", use_container_width=True):
        st.session_state.pop("result", None)
        st.session_state.pop("topic", None)
        st.rerun()

topic = st.text_input(
    "Research topic",
    placeholder="e.g. Latest advances in solid-state batteries",
)
run = st.button("Run research", type="primary", disabled=not topic.strip())

if run:
    st.session_state.pop("result", None)
    try:
        st.session_state["result"] = run_pipeline_with_ui(topic.strip())
        st.session_state["topic"] = topic.strip()
    except Exception as e:
        st.error(f"Pipeline failed: {e}")

# Results are kept in session_state so they survive reruns (e.g. download click)
result = st.session_state.get("result")
if result:
    st.success("Done!")
    report = as_text(result["report"])
    feedback = as_text(result["feedback"])

    tab_report, tab_feedback, tab_search, tab_scrape = st.tabs(
        ["📄 Report", "🧐 Critic feedback", "🔍 Search results", "🌐 Scraped content"]
    )

    with tab_report:
        st.markdown(report)
        st.download_button(
            "Download report (.md)",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
        )
    with tab_feedback:
        st.markdown(feedback)
    with tab_search:
        st.markdown(as_text(result["search_results"]))
    with tab_scrape:
        st.markdown(as_text(result["scraped_content"]))
