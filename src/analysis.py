"""
Phase 5 - Advanced analysis. Three pieces:

  1) Skill co-occurrence heatmap  -> which skills are asked for together
  2) Clustering                   -> group jobs into natural "skill profiles"
  3) Salary prediction model      -> estimate salary from role/skills/location

Input: data/processed/ds_jobs_with_skills.csv
Charts saved to reports/figures/
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split

IN_PATH = "data/processed/ds_jobs_with_skills.csv"
FIG_DIR = "reports/figures"

SKILL_COLS = ["python","sql","r","java","scala","excel","tableau","power_bi",
              "sas","matlab","spark","hadoop","hive","kafka","aws","azure",
              "gcp","docker","kubernetes","tensorflow","pytorch","scikit_learn",
              "machine_learning","deep_learning","nlp","statistics"]

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120


# ---------------------------------------------------------------------------
# 1) CO-OCCURRENCE HEATMAP
# ---------------------------------------------------------------------------
def cooccurrence_heatmap(df, top_n=15):
    """
    Correlation between skills. A high value means: when one skill is asked
    for, the other tends to be asked for too. We show the top_n skills.
    """
    top_skills = df[SKILL_COLS].sum().sort_values(ascending=False).head(top_n).index
    corr = df[top_skills].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, cbar_kws={"label": "correlation"},
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Which Skills Are Asked For Together")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/08_skill_cooccurrence.png", bbox_inches="tight")
    plt.close(fig)
    print("saved 08_skill_cooccurrence.png")

    # print the strongest skill pairs (for the written insight)
    pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    print("Strongest skill pairs:")
    print(pairs.sort_values(ascending=False).head(5).to_string())


# ---------------------------------------------------------------------------
# 2) CLUSTERING
# ---------------------------------------------------------------------------
def cluster_jobs(df, k=4):
    """
    Group jobs by their skill mix using K-means. Each job becomes a point
    described by its 0/1 skills; K-means finds k groups of similar jobs.
    """
    X = df[SKILL_COLS].values
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    df["cluster"] = km.fit_predict(X)

    # describe each cluster by its most common skills + size + avg salary
    print("\nCluster profiles:")
    for c in range(k):
        sub = df[df["cluster"] == c]
        top = sub[SKILL_COLS].mean().sort_values(ascending=False).head(5)
        top_skills = ", ".join(top.index)
        print(f"  Cluster {c}: {len(sub):3} jobs | avg salary ${sub['avg_salary'].mean():.0f}K "
              f"| top skills: {top_skills}")

    # 2D picture of the clusters using PCA (squashes 25 skills into 2 axes)
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=df["cluster"],
                         cmap="viridis", alpha=0.6, s=30)
    ax.set_title("Job Clusters by Skill Profile (PCA view)")
    ax.set_xlabel("Skill pattern axis 1")
    ax.set_ylabel("Skill pattern axis 2")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/09_job_clusters.png", bbox_inches="tight")
    plt.close(fig)
    print("saved 09_job_clusters.png")
    return df


# ---------------------------------------------------------------------------
# 3) SALARY PREDICTION MODEL
# ---------------------------------------------------------------------------
def _build_features(df):
    """
    Turn the data into numbers a model can use:
      - role, seniority, state -> one-hot columns (0/1 for each category)
      - skills are already 0/1
      - rating / company_age -> filled with the median where missing
    """
    # keep only the most common states, group the rest as 'Other'
    top_states = df["job_state"].value_counts().head(10).index
    state = df["job_state"].where(df["job_state"].isin(top_states), "Other")

    cats = pd.get_dummies(
        pd.DataFrame({"job_role": df["job_role"],
                      "seniority": df["seniority"],
                      "state": state}),
        drop_first=True)

    extra = df[["rating", "company_age", "num_skills"]].copy()
    extra = extra.fillna(extra.median(numeric_only=True))

    X = pd.concat([df[SKILL_COLS], cats, extra], axis=1)
    y = df["avg_salary"]
    return X, y


def salary_model(df):
    """Train two models and compare how well they predict salary."""
    X, y = _build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    results = {}
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "R2": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
        }

    print("\nSalary prediction results (on unseen test jobs):")
    for name, m in results.items():
        print(f"  {name:18} R2 = {m['R2']:.2f} | average error = ${m['MAE']:.1f}K")

    # which features push salary up the most (from the linear model)?
    lin = models["Linear Regression"]
    coefs = pd.Series(lin.coef_, index=X.columns).sort_values(ascending=False)
    print("\nFeatures that raise salary most:")
    print(coefs.head(6).round(1).to_string())
    print("\nFeatures that lower salary most:")
    print(coefs.tail(4).round(1).to_string())
    return results


# ---------------------------------------------------------------------------
# 4) ROLE CLASSIFIER  (the model that works)
# ---------------------------------------------------------------------------
def role_classifier(df):
    """
    Predict a job's ROLE from the skills it asks for.
    Unlike salary, this works well because different roles really do ask
    for different skills.
    """
    keep = ["data scientist", "data analyst", "data engineer", "ml engineer"]
    d = df[df["job_role"].isin(keep)].copy()

    X, y = d[SKILL_COLS], d["job_role"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    acc = accuracy_score(y_test, pred)
    baseline = y.value_counts(normalize=True).max()
    print(f"\nRole classifier accuracy: {acc:.2f} "
          f"(baseline 'always guess most common' = {baseline:.2f})")

    # confusion matrix: where the model gets confused
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(f"Role Prediction — Confusion Matrix (accuracy {acc:.0%})")
    ax.set_xlabel("Predicted role")
    ax.set_ylabel("Actual role")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/10_role_confusion.png", bbox_inches="tight")
    plt.close(fig)
    print("saved 10_role_confusion.png")

    # which skills matter most for telling roles apart
    imp = pd.Series(clf.feature_importances_, index=SKILL_COLS) \
            .sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=imp.values, y=imp.index, hue=imp.index,
                palette="viridis", legend=False, ax=ax)
    ax.set_title("Which Skills Best Distinguish Job Roles")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/11_skill_importance.png", bbox_inches="tight")
    plt.close(fig)
    print("saved 11_skill_importance.png")
    return clf


def run(in_path=IN_PATH):
    df = pd.read_csv(in_path)
    cooccurrence_heatmap(df)
    df = cluster_jobs(df)
    salary_model(df)        # kept as an honest 'this data can't predict salary'
    role_classifier(df)     # the model that works
    print("\nPhase 5 complete.")
    return df


if __name__ == "__main__":
    run()
