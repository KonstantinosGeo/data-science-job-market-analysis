"""
Phase 2 - Cleaning & preparation.

Input : data/raw/Uncleaned_DS_jobs.csv  (raw Glassdoor Data Scientist jobs)
Output: data/processed/ds_jobs_clean.csv (analysis-ready)

We clean the RAW file ourselves (instead of using the provided cleaned file)
because the cleaning IS the skill we want to demonstrate. We later validate
our output against Cleaned_DS_Jobs.csv to confirm we matched the reference.

Each function does ONE job and is commented so the logic is easy to follow.
"""

import re
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/Uncleaned_DS_jobs.csv"
OUT_PATH = "data/processed/ds_jobs_clean.csv"
CURRENT_YEAR = 2020  # this Glassdoor snapshot is from 2020


def load_raw(path=RAW_PATH):
    """Load the raw CSV and drop the useless row-index column."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["index"] if c in df.columns])
    return df


def clean_salary(df):
    """
    'Salary Estimate' looks like '$137K-$171K (Glassdoor est.)'.
    Extract the two numbers -> min_salary, max_salary, avg_salary (in $K).
    """
    s = df["Salary Estimate"].astype(str)
    # pull every number that follows a '$' and precedes 'K'
    nums = s.str.findall(r"\$(\d+)K")
    df["min_salary"] = nums.apply(lambda x: int(x[0]) if len(x) >= 1 else np.nan)
    df["max_salary"] = nums.apply(lambda x: int(x[1]) if len(x) >= 2 else np.nan)
    df["avg_salary"] = (df["min_salary"] + df["max_salary"]) / 2
    return df


def clean_company(df):
    """
    'Company Name' has the rating glued on, e.g. 'Healthfirst\\n3.1'.
    Keep only the text before the newline.
    """
    df["company_name"] = (df["Company Name"].astype(str)
                          .str.split("\n").str[0].str.strip())
    return df


def clean_location(df):
    """'Location' is 'City, ST' -> extract the 2-letter state into job_state."""
    df["job_state"] = (df["Location"].astype(str)
                       .str.split(",").str[-1].str.strip())
    # a few rows are 'Remote' or a country -> keep as-is, flag non-2-letter later
    return df


# ---- Title standardization -------------------------------------------------
# Map the 172 messy titles into a small set of canonical roles + seniority.
def _simplify_title(title):
    t = str(title).lower()
    if "data scientist" in t:           return "data scientist"
    if "machine learning" in t or "ml engineer" in t or re.search(r"\bml\b", t):
        return "ml engineer"
    if "data engineer" in t:            return "data engineer"
    if "analyst" in t:                  return "data analyst"
    if "manager" in t:                  return "manager"
    if "director" in t or "head" in t:  return "director"
    return "other"


def _seniority(title):
    t = str(title).lower()
    if any(k in t for k in ["sr", "senior", "lead", "principal", "staff"]):
        return "senior"
    if any(k in t for k in ["jr", "junior", "entry"]):
        return "junior"
    return "mid"   # default when not stated


def standardize_titles(df):
    df["job_role"] = df["Job Title"].apply(_simplify_title)
    df["seniority"] = df["Job Title"].apply(_seniority)
    return df


def handle_missing(df):
    """
    Missing values in this dataset are stored as the string/number -1.
    Replace them with NaN so they behave correctly in analysis, then
    derive company_age from 'Founded'.
    """
    df = df.replace(["-1", -1, "-1.0"], np.nan)

    # Rating sometimes -1 -> already turned to NaN above; ensure numeric
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    # company_age from Founded year
    founded = pd.to_numeric(df.get("Founded"), errors="coerce")
    df["company_age"] = (CURRENT_YEAR - founded).where(founded.notna())
    return df


def clean(path=RAW_PATH, out=OUT_PATH):
    """Run the full cleaning pipeline and save the result."""
    df = load_raw(path)
    df = clean_salary(df)
    df = clean_company(df)
    df = clean_location(df)
    df = standardize_titles(df)
    df = handle_missing(df)

    # tidy final column selection (keep description for the NLP phase)
    keep = ["Job Title", "job_role", "seniority", "company_name", "Rating",
            "job_state", "min_salary", "max_salary", "avg_salary",
            "Industry", "Sector", "Size", "Revenue", "company_age",
            "Job Description"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    # drop exact duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate rows.")

    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows, {df.shape[1]} cols -> {out}")
    return df


if __name__ == "__main__":
    clean()
