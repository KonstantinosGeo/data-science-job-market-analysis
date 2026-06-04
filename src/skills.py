"""
Phase 3 - Skill extraction.

Idea (simple version):
  - A job description is just text.
  - We keep a list of skills we care about (Python, SQL, AWS, ...).
  - For each job, we check if each skill is mentioned -> write 1 (yes) or 0 (no).
  - The result is a table: one row per job, one column per skill.

Input : data/processed/ds_jobs_clean.csv
Output: data/processed/ds_jobs_with_skills.csv
"""

import re
import pandas as pd

IN_PATH = "data/processed/ds_jobs_clean.csv"
OUT_PATH = "data/processed/ds_jobs_with_skills.csv"

# The skills we look for.
# KEY  = the clean name we want in our table.
# VALUE = the different ways it might be written in the text (all lowercase).
# We include variations because job ads are not consistent
# (e.g. "scikit-learn" vs "sklearn", "power bi" vs "powerbi").
SKILLS = {
    "python":        [r"python"],
    "sql":           [r"sql"],
    "r":             [r"\br programming\b", r"\bin r\b", r"\busing r\b"],  # careful: 'r' alone matches too much
    "java":          [r"\bjava\b"],
    "scala":         [r"\bscala\b"],
    "excel":         [r"excel"],
    "tableau":       [r"tableau"],
    "power_bi":      [r"power bi", r"powerbi"],
    "sas":           [r"\bsas\b"],
    "matlab":        [r"matlab"],
    "spark":         [r"spark"],
    "hadoop":        [r"hadoop"],
    "hive":          [r"\bhive\b"],
    "kafka":         [r"kafka"],
    "aws":           [r"\baws\b", r"amazon web services"],
    "azure":         [r"azure"],
    "gcp":           [r"\bgcp\b", r"google cloud"],
    "docker":        [r"docker"],
    "kubernetes":    [r"kubernetes", r"\bk8s\b"],
    "tensorflow":    [r"tensorflow"],
    "pytorch":       [r"pytorch"],
    "scikit_learn":  [r"scikit-learn", r"scikit learn", r"sklearn"],
    "machine_learning": [r"machine learning", r"\bml\b"],
    "deep_learning": [r"deep learning"],
    "nlp":           [r"\bnlp\b", r"natural language processing"],
    "statistics":    [r"statistic"],   # matches statistics / statistical
}


def extract_skills(df, text_col="job_description"):
    """
    For every skill, add a column that is 1 if the skill is found in the
    job description, otherwise 0.
    """
    text = df[text_col].fillna("").str.lower()  # lowercase once, search lowercase

    for skill, patterns in SKILLS.items():
        # combine the variations into one search pattern: (python|...)
        combined = "|".join(patterns)
        # str.contains returns True/False; .astype(int) turns it into 1/0
        df[skill] = text.str.contains(combined, regex=True).astype(int)

    # how many of our listed skills each job mentions (handy feature later)
    skill_cols = list(SKILLS.keys())
    df["num_skills"] = df[skill_cols].sum(axis=1)
    return df


def run(in_path=IN_PATH, out_path=OUT_PATH):
    df = pd.read_csv(in_path)
    df = extract_skills(df)
    df.to_csv(out_path, index=False)

    # quick report: which skills are most common across all jobs
    skill_cols = list(SKILLS.keys())
    top = df[skill_cols].sum().sort_values(ascending=False)
    print(f"Saved {len(df)} rows -> {out_path}\n")
    print("Top skills (how many job ads mention each):")
    print(top.to_string())
    return df


if __name__ == "__main__":
    run()
