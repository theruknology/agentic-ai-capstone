"""Where recruiters read the results. Run: streamlit run src/ui/recruiter_dash.py"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config, reports
from src.infra import queue
from src.infra.db import get_redis_client, is_online

st.set_page_config(page_title="CV Screener", page_icon="📄", layout="wide")
client = get_redis_client()
online = is_online(client)

with st.sidebar:
    st.header("Add CVs")
    with st.form("batch", clear_on_submit=True):
        uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
        if st.form_submit_button("Add to queue") and uploads:
            if not online:
                st.error("Redis is offline.")
            else:
                for upload in uploads:
                    try:
                        name = Path(upload.name).stem.replace("_", " ")
                        queue.submit(client, name, "", upload.getvalue())
                    except ValueError as exc:
                        st.error(f"{upload.name}: {exc}")
                st.success("Added.")
    st.header("Status")
    st.write("Redis:", "online" if online else "offline")
    if online:
        st.metric("Waiting", client.llen(queue.QUEUE))
        st.metric("Being screened", client.llen(queue.ACTIVE))
    st.button("Refresh")

st.title("CV Screener")
st.caption("Scores are a starting point for reading CVs, not a decision.")
results, job_tab = st.tabs(["Results", "Job description"])

with results:
    rows = reports.load_all()
    if not rows:
        st.info("Nothing screened yet. Add CVs on the left and start the worker.")
    else:
        table = pd.DataFrame(
            {
                "Name": [r["name"] for r in rows],
                "Score": [r["match_score"] for r in rows],
                "Checked by critic": ["No, read it yourself" if r["needs_review"] else "Yes" for r in rows],
                "Missing skills": [len(r["screening"]["missing_skills"]) for r in rows],
                "Attempts": [r["attempts"] for r in rows],
            }
        )
        a, b, c = st.columns(3)
        a.metric("Screened", len(table))
        b.metric("Average score", f"{table['Score'].mean():.0f}")
        c.metric("Need a person", sum(r["needs_review"] for r in rows))
        st.plotly_chart(px.histogram(table, x="Score", nbins=10, color="Checked by critic", range_x=[0, 100]))
        st.dataframe(table, hide_index=True)

        pick = st.selectbox("Read a report", range(len(rows)), format_func=lambda i: rows[i]["name"])
        report = rows[pick]
        if report["needs_review"]:
            st.warning("The critic did not approve this one. Its concerns: " + "; ".join(report["critique"]["issues"]))
        st.metric("Score", f"{report['match_score']:.0f}/100")
        st.write(report["screening"]["reasoning"])
        left, right = st.columns(2)
        left.subheader("Shown in the CV")
        left.write(report["screening"]["matching_skills"] or "None found")
        right.subheader("Not found")
        right.write(report["screening"]["missing_skills"] or "Nothing missing")
        st.subheader("Interview questions")
        for question in report["questions"]["questions"]:
            st.write("-", question)
        st.subheader("Practical task")
        for task in report["assessment"]["tasks"]:
            st.write("-", task)

with job_tab:
    current = config.JOB_FILE.read_text(encoding="utf-8") if config.JOB_FILE.exists() else ""
    updated = st.text_area("Used for every new application", value=current, height=400)
    if st.button("Save"):
        config.JOB_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.JOB_FILE.write_text(updated, encoding="utf-8")
        st.success("Saved.")
