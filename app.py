"""
Data Science Job Market Dashboard — Streamlit app.

Run locally with:
    streamlit run app.py
"""
import os
import sys

import streamlit as st

sys.path.insert(0, "src")
from dashboard import charts, pages

st.set_page_config(page_title="Data Job Market Dashboard",
                   page_icon="📊", layout="wide")


def ensure_data():
    """Build the processed dataset on first run if it's missing."""
    if not os.path.exists(charts.DATA_PATH):
        import cleaning, skills
        cleaning.clean()
        skills.run()


@st.cache_data
def get_data():
    ensure_data()
    return charts.load_data()


def main():
    df = get_data()

    st.sidebar.title("📊 Job Market Dashboard")
    st.sidebar.caption("US Data Science postings (Glassdoor, 2020)")
    page = st.sidebar.radio(
        "Navigate",
        ["Executive Summary", "Skills Analysis", "Salary Analysis",
         "Job Roles", "Skill Recommendation"])
    st.sidebar.divider()
    st.sidebar.caption("Built with Python, pandas, scikit-learn, Plotly & Streamlit.")

    if page == "Executive Summary":
        pages.executive_summary(df)
    elif page == "Skills Analysis":
        pages.skills_analysis(df)
    elif page == "Salary Analysis":
        pages.salary_analysis(df)
    elif page == "Job Roles":
        pages.job_roles(df)
    else:
        pages.recommendations(df)


if __name__ == "__main__":
    main()
