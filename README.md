# 📊 Data Science Job Market Analysis & Interactive Dashboard

> An end-to-end analytics project that turns 670+ real job postings into an
> interactive dashboard, machine-learning insights, and a skill-recommendation
> tool — built to help job seekers and recruiters understand the data science
> hiring market.

**Tech:** Python · pandas · scikit-learn · Plotly · Streamlit · NetworkX
&nbsp;|&nbsp; **Type:** Data Analysis + ML + Dashboard &nbsp;|&nbsp; **Status:** Complete

---

## 🧭 Project Overview
This project analyzes US Data Scientist job postings to answer the questions a
job seeker actually has: *Which skills get me hired? What pays well? What should
I learn next?* It covers the full data lifecycle — cleaning raw text data,
feature engineering, exploratory analysis, machine learning, and an interactive
**Streamlit dashboard** that makes the findings explorable by anyone.

## 💼 Business Problem
Job seekers and career switchers face a noisy market: hundreds of postings, vague
titles, and inconsistent skill requirements. **Which skills are worth learning,
and which roles match them?** Recruiters face the mirror image: understanding
what the market demands. This project converts raw postings into clear,
decision-ready answers.

## 🗃️ Dataset Description
Glassdoor **Data Scientist Jobs** dataset (~670 postings, US, 2020):
job title, salary estimate, full job description, company, location, industry,
sector, company size and rating. We work from the **raw** file and clean it
ourselves, validating the result against a provided reference (our average
salary 123.8K vs reference 123.6K).

> Scope: a 2020 US snapshot, data-scientist-heavy, with estimated salaries —
> presented as a snapshot, not today's live market.

## 🛠️ Technologies Used
| Area | Tools |
|---|---|
| Data wrangling | pandas, numpy |
| Visualization | Plotly (interactive), matplotlib, seaborn |
| Machine learning | scikit-learn (KMeans, RandomForest, regression) |
| Network analysis | NetworkX |
| Dashboard | Streamlit |
| Notebook | Jupyter |

## 🏗️ Architecture
```
Raw CSV --> cleaning.py --> skills.py --> processed dataset
                                              |
        +-------------------+----------------+----------------------+
        v                   v                v                      v
  visualization.py     analysis.py      recommender.py        Streamlit app
   (EDA charts)    (clustering, models) (skill ranking)     (app.py + dashboard/)
```
Logic lives in small, reusable modules under `src/`; the notebook and the
dashboard both import them, so there is a single source of truth.

## 🔬 Methodology
1. **Cleaning** — parse `$137K-$171K` salary text into numbers; standardize 172
   messy titles into 7 roles; extract US state; convert `-1` to missing; derive
   company age; drop duplicates.
2. **Skill extraction** — keyword search across job descriptions for **25 skills**
   into a 0/1 skill matrix.
3. **EDA** — demand by skill, role, salary, industry, geography.
4. **Advanced analytics** — skill **co-occurrence network** + correlation,
   **KMeans clustering** of jobs, a **salary regression**, and a **role
   classifier**.
5. **Recommendation** — rank skills per role by an importance score (demand x
   distinctiveness) with a foundational-to-advanced learning path.
6. **Dashboard** — a 5-page interactive Streamlit app.

## 📈 Results
- **Skill demand:** Python (73%), Statistics, Machine Learning, SQL and Excel
  dominate postings.
- **Salary:** biggest jump is junior (~$90K) to mid (~$114K); California leads
  geographically.
- **Clustering:** four natural job profiles emerge (general DS, analyst/BI,
  big-data engineering, deep-learning).
- **Modeling (honest):** salary is **not** predictable from these estimated
  figures (negative cross-validated R2) — a deliberately reported limitation —
  while **predicting a role from its skills reaches ~88% accuracy** (vs 77%
  baseline).

## 💡 Key Insights
- Learn skills in **families** (Spark+Hadoop, TensorFlow+Deep Learning), not at
  random — co-occurrence is strong within families.
- The fastest salary gain comes from **leaving the junior tier**, not from any
  single tool.
- A small core (Python, SQL, Statistics, ML) unlocks the majority of postings.

## 🖼️ Dashboard Screenshots
*(Charts below are the dashboard's actual visuals. After running the app
locally, you can also drop in full-page screenshots here.)*

**Most in-demand skills**
![Top skills](images/skills_top.png)

**Salary by role**
![Salary by role](images/salary_by_role.png)

**Skill co-occurrence network**
![Skill network](images/skill_network.png)

**Skill co-occurrence heatmap**
![Heatmap](images/skill_cooccurrence.png)

## ▶️ Run it
```bash
pip install -r requirements.txt
# place the dataset CSVs in data/raw/
streamlit run app.py          # launch the interactive dashboard
# or explore the analysis notebook:
jupyter notebook notebooks/job_market_analysis.ipynb
```

## 🚀 Future Improvements
- Add a **multi-year** dataset to analyze hiring **trends over time**.
- Pull **live postings** via an API for a continuously updated dashboard.
- Add **NLP topic modeling** on descriptions and deploy the dashboard publicly
  (Streamlit Community Cloud).

---
*Built as a portfolio project for data analyst / data science / AI internship applications.*
