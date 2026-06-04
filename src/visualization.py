"""
Phase 4 - Visualizations (EDA charts).

Each function makes ONE chart and saves it as a PNG in reports/figures/,
so the images can go straight into the GitHub README.

Input: data/processed/ds_jobs_with_skills.csv
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

IN_PATH = "data/processed/ds_jobs_with_skills.csv"
FIG_DIR = "reports/figures"

# the 25 skill columns we created in Phase 3
SKILL_COLS = ["python","sql","r","java","scala","excel","tableau","power_bi",
              "sas","matlab","spark","hadoop","hive","kafka","aws","azure",
              "gcp","docker","kubernetes","tensorflow","pytorch","scikit_learn",
              "machine_learning","deep_learning","nlp","statistics"]

# one consistent, professional look for every chart
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
PALETTE = "viridis"


def _save(fig, name):
    """Helper: save a figure tidily and close it."""
    path = f"{FIG_DIR}/{name}"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def chart_top_skills(df, top_n=15):
    """How often each skill is asked for, biggest first."""
    counts = df[SKILL_COLS].sum().sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=counts.values, y=counts.index, hue=counts.index,
                palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Most In-Demand Skills in Data Science Jobs")
    ax.set_xlabel("Number of job postings mentioning the skill")
    ax.set_ylabel("")
    _save(fig, "01_top_skills.png")


def chart_top_roles(df):
    """How many postings fall into each job role."""
    counts = df["job_role"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=counts.values, y=counts.index, hue=counts.index,
                palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Most Common Job Roles")
    ax.set_xlabel("Number of postings")
    ax.set_ylabel("")
    _save(fig, "02_top_roles.png")


def chart_salary_by_role(df):
    """Salary spread for each role (box = where most salaries sit)."""
    order = (df.groupby("job_role")["avg_salary"].median()
             .sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.boxplot(data=df, x="avg_salary", y="job_role", order=order,
                hue="job_role", palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Salary by Job Role (in $1,000s)")
    ax.set_xlabel("Average salary estimate ($K)")
    ax.set_ylabel("")
    _save(fig, "03_salary_by_role.png")


def chart_salary_by_seniority(df):
    """Does salary go up with seniority?"""
    order = ["junior", "mid", "senior"]
    order = [s for s in order if s in df["seniority"].unique()]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="seniority", y="avg_salary", order=order,
                hue="seniority", palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Salary by Seniority Level (in $1,000s)")
    ax.set_xlabel("")
    ax.set_ylabel("Average salary estimate ($K)")
    _save(fig, "04_salary_by_seniority.png")


def chart_top_industries(df, top_n=10):
    """Which industries post the most data science jobs."""
    counts = df["industry"].dropna().value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=counts.values, y=counts.index, hue=counts.index,
                palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Top Hiring Industries")
    ax.set_xlabel("Number of postings")
    ax.set_ylabel("")
    _save(fig, "05_top_industries.png")


def chart_top_states(df, top_n=15):
    """Which US states have the most postings (geography)."""
    counts = df["job_state"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=counts.values, y=counts.index, hue=counts.index,
                palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Job Postings by US State")
    ax.set_xlabel("Number of postings")
    ax.set_ylabel("State")
    _save(fig, "06_top_states.png")


def chart_salary_distribution(df):
    """The overall shape of salaries (most common pay ranges)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["avg_salary"], bins=25, kde=True, color="#3b7dba", ax=ax)
    ax.set_title("Distribution of Average Salaries")
    ax.set_xlabel("Average salary estimate ($K)")
    ax.set_ylabel("Number of postings")
    _save(fig, "07_salary_distribution.png")


def run(in_path=IN_PATH):
    df = pd.read_csv(in_path)
    chart_top_skills(df)
    chart_top_roles(df)
    chart_salary_by_role(df)
    chart_salary_by_seniority(df)
    chart_top_industries(df)
    chart_top_states(df)
    chart_salary_distribution(df)
    print("\nAll charts saved to", FIG_DIR)
    return df


if __name__ == "__main__":
    run()
