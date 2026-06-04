"""
Streamlit page renderers. Each function draws one page of the dashboard.
Kept separate from app.py so the navigation/layout stays clean.
"""
import sys
sys.path.insert(0, "src")

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import charts
import recommender


# ---------------------------- A. Executive Summary -------------------------
def executive_summary(df):
    st.title("📊 Data Science Job Market — Executive Summary")
    st.caption("US Data Scientist postings (Glassdoor, 2020 snapshot)")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Job postings", f"{len(df):,}")
    c2.metric("Companies", f"{df['company_name'].nunique():,}")
    c3.metric("Locations (states)", f"{df['job_state'].nunique():,}")
    c4.metric("Avg salary", f"${df['avg_salary'].mean():.0f}K")
    c5.metric("Top role", df["job_role"].value_counts().idxmax().title())

    st.divider()
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.fig_top_skills(df, 12), use_container_width=True)
    with right:
        st.plotly_chart(charts.fig_top_roles(df), use_container_width=True)
    st.info("**Takeaway:** Python, SQL, Statistics and Machine Learning form the "
            "core toolkit across nearly all data roles.")


# ---------------------------- B. Skills Analysis ---------------------------
def skills_analysis(df):
    st.title("🧩 Skills Analysis")

    n = st.slider("How many top skills to show", 5, 26, 15)
    st.plotly_chart(charts.fig_top_skills(df, n), use_container_width=True)

    st.subheader("Skill frequency table")
    table = charts.skill_frequency_table(df)
    picked = st.multiselect("Filter skills", table["Skill"].tolist())
    if picked:
        table = table[table["Skill"].isin(picked)]
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.subheader("Which skills appear together")
    tab1, tab2 = st.tabs(["Heatmap", "Network"])
    tab1.plotly_chart(charts.fig_cooccurrence(df), use_container_width=True)
    tab2.plotly_chart(charts.fig_skill_network(df), use_container_width=True)


# ---------------------------- C. Salary Analysis ---------------------------
def salary_analysis(df):
    st.title("💰 Salary Analysis")

    roles = st.multiselect("Filter by role", sorted(df["job_role"].unique()))
    d = df[df["job_role"].isin(roles)] if roles else df

    c1, c2 = st.columns(2)
    c1.metric("Median salary", f"${d['avg_salary'].median():.0f}K")
    c2.metric("Salary range",
              f"${d['avg_salary'].min():.0f}K – ${d['avg_salary'].max():.0f}K")

    st.plotly_chart(charts.fig_salary_distribution(d), use_container_width=True)
    left, right = st.columns(2)
    left.plotly_chart(charts.fig_salary_by_role(d), use_container_width=True)
    right.plotly_chart(charts.fig_salary_by_location(d), use_container_width=True)
    st.info("**Note:** salaries are Glassdoor *estimates*, useful for comparison "
            "between groups rather than as exact figures.")


# ---------------------------- D. Job Roles ---------------------------------
def job_roles(df):
    st.title("👔 Job Roles")

    st.plotly_chart(charts.fig_top_roles(df), use_container_width=True)

    st.subheader("Explore a role")
    role = st.selectbox("Role", sorted(df["job_role"].unique()))
    sub = df[df["job_role"] == role]
    c1, c2, c3 = st.columns(3)
    c1.metric("Postings", f"{len(sub):,}")
    c2.metric("Median salary", f"${sub['avg_salary'].median():.0f}K")
    c3.metric("Avg skills/posting", f"{sub['num_skills'].mean():.1f}")

    top = charts.skill_frequency_table(sub).head(10)
    fig = px.bar(top, x="% of jobs", y="Skill", orientation="h",
                 color="% of jobs", color_continuous_scale="Blues")
    fig.update_layout(template="plotly_white", coloraxis_showscale=False,
                      title=f"Top skills for {role.title()}",
                      yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------- E. Skill Recommendation ----------------------
def recommendations(df):
    st.title("🎯 Skill Recommendation")
    st.write("Pick a target role to see the most important skills to learn, "
             "why they matter, and a suggested learning path.")

    role = st.selectbox("Desired role", sorted(df["job_role"].unique()),
                        index=sorted(df["job_role"].unique()).index("data scientist")
                        if "data scientist" in df["job_role"].unique() else 0)
    known = st.multiselect(
        "Skills you already have (optional)",
        [recommender.name(s) for s in recommender.SKILL_COLS])

    reco = recommender.recommend_skills(df, role, known_skills=known, top_n=8)

    st.subheader(f"Recommended skills for: {role.title()}")
    for i, row in reco.iterrows():
        st.markdown(f"**{i+1}. {row['skill']}**  ·  _{int(row['demand_pct'])}% "
                    f"of {role.title()} postings_  \n{row['why']}")

    st.subheader("Suggested learning path")
    cols = st.columns(3)
    for col, (stage, skills_list) in zip(cols, recommender.learning_path(df, role)):
        col.markdown(f"**{stage}**")
        for s in skills_list:
            col.markdown(f"- {s}")

    st.subheader("Skills ranking (by importance)")
    imp = recommender.skill_importance(df, role).head(10)
    fig = px.bar(imp, x="importance", y="skill", orientation="h",
                 color="importance", color_continuous_scale="Viridis",
                 hover_data=["demand_pct", "distinctiveness"])
    fig.update_layout(template="plotly_white", coloraxis_showscale=False,
                      yaxis={"categoryorder": "total ascending"}, title="")
    st.plotly_chart(fig, use_container_width=True)
