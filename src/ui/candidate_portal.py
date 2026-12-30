"""Where candidates apply. Run: streamlit run src/ui/candidate_portal.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config
from src.infra import queue
from src.infra.db import get_redis_client, is_online

st.set_page_config(page_title="Apply", page_icon="📄")
client = get_redis_client()

st.title("Apply for this role")

if config.JOB_FILE.exists():
    with st.expander("Job description", expanded=True):
        st.text(config.JOB_FILE.read_text(encoding="utf-8"))

with st.form("application", clear_on_submit=True):
    name = st.text_input("Full name")
    email = st.text_input("Email")
    upload = st.file_uploader("CV (PDF)", type="pdf")
    st.caption(
        "An AI system reads your CV to help the hiring team, and a person makes the decision. "
        "Email addresses, phone numbers and links are removed before the AI sees it."
    )
    sent = st.form_submit_button("Send application", type="primary")

if sent:
    if not (name.strip() and email.strip() and upload):
        st.warning("Please add your name, email and CV.")
    elif not is_online(client):
        st.error("Applications are offline right now. Please try again later.")
    else:
        try:
            queue.submit(client, name.strip(), email.strip(), upload.getvalue())
            st.success("Thank you. Your application has been received.")
        except ValueError as exc:
            st.error(str(exc))
