"""
Skill recommendation engine (upgraded).

For a target role it ranks skills by an IMPORTANCE score that blends:
  - demand        : % of that role's postings that ask for the skill
  - distinctiveness: how much MORE this role wants it vs the market average
Then it returns a ranked list with a plain-English reason for each skill,
and a foundational -> advanced learning path.

Input: data/processed/ds_jobs_with_skills.csv
"""

import pandas as pd

IN_PATH = "data/processed/ds_jobs_with_skills.csv"

SKILL_COLS = ["python","sql","r","java","scala","excel","tableau","power_bi",
              "sas","matlab","spark","hadoop","hive","kafka","aws","azure",
              "gcp","docker","kubernetes","tensorflow","pytorch","scikit_learn",
              "machine_learning","deep_learning","nlp","statistics"]

# nice display names
PRETTY = {"power_bi":"Power BI","scikit_learn":"Scikit-learn","aws":"AWS",
          "gcp":"GCP","sql":"SQL","nlp":"NLP","sas":"SAS","r":"R",
          "machine_learning":"Machine Learning","deep_learning":"Deep Learning",
          "tensorflow":"TensorFlow","pytorch":"PyTorch","matlab":"MATLAB"}

# learning order: 1 = learn first (foundational), 3 = advanced
SKILL_TIER = {
    "python":1,"sql":1,"excel":1,"statistics":1,
    "pandas":1,"tableau":2,"power_bi":2,"r":2,"sas":2,"matlab":2,
    "scikit_learn":2,"machine_learning":2,"java":2,"hive":2,
    "spark":3,"hadoop":3,"kafka":3,"aws":3,"azure":3,"gcp":3,"scala":3,
    "docker":3,"kubernetes":3,"tensorflow":3,"pytorch":3,"deep_learning":3,"nlp":3,
}

# one-line reason each skill matters (shown in the recommendation)
SKILL_WHY = {
    "python":"The default language for data work — used for analysis, ML and automation.",
    "sql":"Essential for pulling and joining data from databases; asked for in almost every data role.",
    "statistics":"The reasoning foundation behind every model and A/B test.",
    "excel":"Still the universal tool for quick analysis and sharing results with non-technical teams.",
    "machine_learning":"Core to predictive work and a defining skill for DS/ML roles.",
    "tableau":"Industry-standard for dashboards and communicating insights visually.",
    "power_bi":"Microsoft's BI tool, widely used in enterprises for reporting.",
    "scikit_learn":"The go-to Python library for classic machine-learning models.",
    "tensorflow":"Leading deep-learning framework for production neural networks.",
    "pytorch":"Most popular deep-learning framework in research and modern AI.",
    "deep_learning":"Powers modern AI (vision, NLP, generative models).",
    "spark":"The standard for processing very large datasets that don't fit on one machine.",
    "hadoop":"Big-data storage/processing ecosystem, often paired with Spark.",
    "aws":"The most common cloud platform for deploying data and ML systems.",
    "azure":"Microsoft's cloud, common in enterprise data stacks.",
    "gcp":"Google's cloud, strong for data and ML workloads.",
    "docker":"Packages code so it runs anywhere — key for shipping models.",
    "kubernetes":"Runs and scales containerized apps in production.",
    "nlp":"Lets you analyze text data — central to modern AI.",
    "r":"Popular for statistics-heavy analysis and research.",
    "sql":"Essential for querying databases.",
    "kafka":"Handles real-time streaming data pipelines.",
    "java":"Used in large-scale data-engineering systems.",
    "scala":"The native language of Spark for big-data engineering.",
    "hive":"SQL-like querying over big-data stored in Hadoop.",
    "sas":"Legacy analytics tool still used in finance and pharma.",
    "matlab":"Numerical computing tool used in engineering and academia.",
}


def name(skill):
    return PRETTY.get(skill, skill.replace("_", " ").title())


def skill_importance(df, role):
    """Return a ranked table of skills for `role` with demand, distinctiveness, score."""
    sub = df[df["job_role"] == role]
    if sub.empty:
        raise ValueError(f"No postings for '{role}'. "
                         f"Available: {sorted(df['job_role'].unique())}")
    role_freq = sub[SKILL_COLS].mean()                 # demand within the role
    overall_freq = df[SKILL_COLS].mean().replace(0, 1e-6)
    distinct = role_freq / overall_freq                # >1 means role-specific
    # blended importance: demand weighted, nudged by distinctiveness
    score = role_freq * (0.7 + 0.3 * distinct.clip(upper=3) / 3)

    out = pd.DataFrame({
        "skill": [name(s) for s in SKILL_COLS],
        "key": SKILL_COLS,
        "demand_pct": (role_freq.values * 100).round(0),
        "distinctiveness": distinct.values.round(2),
        "importance": score.values.round(3),
        "tier": [SKILL_TIER.get(s, 2) for s in SKILL_COLS],
        "why": [SKILL_WHY.get(s, "") for s in SKILL_COLS],
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return out


def recommend_skills(df, role, known_skills=None, top_n=10):
    """Top skills to learn for a role (drops skills already known)."""
    table = skill_importance(df, role)
    known = {s.lower().replace(" ", "_") for s in (known_skills or [])}
    table = table[~table["key"].isin(known)]
    return table.head(top_n)[["skill", "demand_pct", "why"]].reset_index(drop=True)


def learning_path(df, role, top_n=8):
    """Order recommended skills foundational -> advanced (tier, then importance)."""
    table = skill_importance(df, role).head(top_n)
    table = table.sort_values(["tier", "importance"], ascending=[True, False])
    steps = []
    tier_label = {1: "Foundations", 2: "Core", 3: "Advanced"}
    for tier in [1, 2, 3]:
        group = table[table["tier"] == tier]
        if not group.empty:
            steps.append((tier_label[tier], list(group["skill"])))
    return steps


if __name__ == "__main__":
    df = pd.read_csv(IN_PATH)
    for role in ["data scientist", "data analyst", "ml engineer"]:
        print(f"\n=== {role.upper()} ===")
        print(recommend_skills(df, role, top_n=5).to_string(index=False))
        print("Learning path:")
        for stage, sk in learning_path(df, role):
            print(f"  {stage}: {', '.join(sk)}")
