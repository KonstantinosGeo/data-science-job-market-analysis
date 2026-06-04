"""
Interactive Plotly charts shared by the Streamlit dashboard and the
static-image exporter. Every function returns a Plotly Figure.
"""
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

DATA_PATH = "data/processed/ds_jobs_with_skills.csv"
SKILL_COLS = ["python","sql","r","java","scala","excel","tableau","power_bi",
              "sas","matlab","spark","hadoop","hive","kafka","aws","azure",
              "gcp","docker","kubernetes","tensorflow","pytorch","scikit_learn",
              "machine_learning","deep_learning","nlp","statistics"]
PRETTY = {"power_bi":"Power BI","scikit_learn":"Scikit-learn","aws":"AWS",
          "gcp":"GCP","sql":"SQL","nlp":"NLP","sas":"SAS","r":"R",
          "machine_learning":"Machine Learning","deep_learning":"Deep Learning",
          "tensorflow":"TensorFlow","pytorch":"PyTorch","matlab":"MATLAB"}
TEMPLATE = "plotly_white"
COLOR = "#2563eb"


def nice(s):
    return PRETTY.get(s, s.replace("_", " ").title())


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def fig_top_skills(df, n=15):
    counts = df[SKILL_COLS].sum().sort_values(ascending=False).head(n)
    labels = [nice(s) for s in counts.index]
    fig = px.bar(x=counts.values, y=labels, orientation="h",
                 color=counts.values, color_continuous_scale="Blues",
                 labels={"x": "Postings mentioning skill", "y": ""})
    fig.update_layout(template=TEMPLATE, coloraxis_showscale=False,
                      title="Most In-Demand Skills",
                      yaxis={"categoryorder": "total ascending"})
    return fig


def skill_frequency_table(df):
    counts = df[SKILL_COLS].sum().sort_values(ascending=False)
    return pd.DataFrame({
        "Skill": [nice(s) for s in counts.index],
        "Postings": counts.values.astype(int),
        "% of jobs": (counts.values / len(df) * 100).round(1),
    })


def fig_top_roles(df):
    counts = df["job_role"].value_counts()
    fig = px.bar(x=counts.values, y=counts.index, orientation="h",
                 color=counts.values, color_continuous_scale="Blues",
                 labels={"x": "Postings", "y": ""})
    fig.update_layout(template=TEMPLATE, coloraxis_showscale=False,
                      title="Job Roles by Number of Postings",
                      yaxis={"categoryorder": "total ascending"})
    return fig


def fig_salary_distribution(df):
    fig = px.histogram(df, x="avg_salary", nbins=25,
                       labels={"avg_salary": "Average salary ($K)"})
    fig.update_traces(marker_color=COLOR)
    fig.update_layout(template=TEMPLATE, title="Salary Distribution",
                      yaxis_title="Postings")
    return fig


def fig_salary_by_role(df):
    order = (df.groupby("job_role")["avg_salary"].median()
             .sort_values(ascending=False).index)
    fig = px.box(df, x="job_role", y="avg_salary", color="job_role",
                 category_orders={"job_role": list(order)},
                 labels={"avg_salary": "Average salary ($K)", "job_role": ""})
    fig.update_layout(template=TEMPLATE, showlegend=False,
                      title="Salary by Role")
    return fig


def fig_salary_by_location(df, n=10):
    med = (df.groupby("job_state")["avg_salary"].median()
           .sort_values(ascending=False).head(n))
    fig = px.bar(x=med.index, y=med.values, color=med.values,
                 color_continuous_scale="Blues",
                 labels={"x": "State", "y": "Median salary ($K)"})
    fig.update_layout(template=TEMPLATE, coloraxis_showscale=False,
                      title=f"Median Salary by State (top {n})")
    return fig


def fig_cooccurrence(df, n=15):
    top = df[SKILL_COLS].sum().sort_values(ascending=False).head(n).index
    corr = df[top].corr()
    labels = [nice(s) for s in top]
    fig = px.imshow(corr, x=labels, y=labels, color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto", text_auto=".2f")
    fig.update_layout(template=TEMPLATE, title="Skill Co-occurrence (correlation)")
    return fig


def fig_skill_network(df, n=15, min_corr=0.15):
    """Network where nodes are skills and edges connect skills that co-occur."""
    top = list(df[SKILL_COLS].sum().sort_values(ascending=False).head(n).index)
    corr = df[top].corr()
    freq = df[top].sum()

    G = nx.Graph()
    for s in top:
        G.add_node(s, size=float(freq[s]))
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            c = corr.iloc[i, j]
            if c >= min_corr:
                G.add_edge(top[i], top[j], weight=float(c))

    pos = nx.spring_layout(G, seed=42, k=0.6)

    edge_x, edge_y = [], []
    for a, b in G.edges():
        edge_x += [pos[a][0], pos[b][0], None]
        edge_y += [pos[a][1], pos[b][1], None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines",
                            line=dict(width=1, color="#bbb"), hoverinfo="none")

    node_x = [pos[s][0] for s in G.nodes()]
    node_y = [pos[s][1] for s in G.nodes()]
    sizes = np.array([G.nodes[s]["size"] for s in G.nodes()])
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=[nice(s) for s in G.nodes()], textposition="top center",
        marker=dict(size=10 + 30 * sizes / sizes.max(), color=sizes,
                    colorscale="Blues", line=dict(width=1, color="#333")),
        hovertext=[f"{nice(s)}: {int(G.nodes[s]['size'])} postings" for s in G.nodes()],
        hoverinfo="text")

    fig = go.Figure([edge_trace, node_trace])
    fig.update_layout(template=TEMPLATE, title="Skill Co-occurrence Network",
                      showlegend=False,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig
