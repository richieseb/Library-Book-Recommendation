"""Model comparison: evaluation results, significance checks and live recommendation insights."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_library_data
from src.recommender import HybridBookRecommender

ROOT = Path(__file__).resolve().parents[1]
GOODBOOKS_RESULTS = ROOT / "goodbooks_results.csv"
SYNTHETIC_RESULTS = ROOT / "evaluation_results.csv"
BOOKS_PATH = str(ROOT / "data" / "books_goodbooks.csv")
RATINGS_PATH = str(ROOT / "data" / "ratings_goodbooks.csv")
RANDOM_HITRATE = 0.005  # chance of hitting one of 10 books out of about 2,000

COLORS = {
    "Popularity": "#9E9E9E", "Content": "#4472C4", "Item-kNN": "#ED7D31",
    "SVD-20": "#A5A5A5", "SVD-50": "#7F7F7F", "Hybrid (Content + SVD-50)": "#70AD47",
    "Popularity (cold-start)": "#9E9E9E", "Content-Based": "#4472C4",
    "Collaborative": "#ED7D31", "Hybrid (alpha=0.5)": "#70AD47",
}

st.set_page_config(page_title="Model Comparison", layout="wide")
st.title("Model Comparison")


def parse_pm(value):
    mean, pm = str(value).split("±")
    return float(mean), float(pm)


@st.cache_data
def load_goodbooks():
    raw = pd.read_csv(GOODBOOKS_RESULTS)
    rows = []
    for _, r in raw.iterrows():
        row = {"Model": r["Model"]}
        for m in ["Precision@10", "Recall@10", "NDCG@10", "HitRate@10"]:
            row[m], row[m + " CI"] = parse_pm(r[m])
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data
def load_synthetic():
    return pd.read_csv(SYNTHETIC_RESULTS)


@st.cache_resource
def load_recommender():
    books, ratings = load_library_data(BOOKS_PATH, RATINGS_PATH)
    return HybridBookRecommender(books, ratings), books, ratings


def color_for(model):
    return COLORS.get(model, "#4472C4")


# ============================================================ 1. Key findings
st.header("1. Key findings")

if not GOODBOOKS_RESULTS.exists():
    st.error("goodbooks_results.csv not found. Run scripts/goodbooks_eval.py first.")
    st.stop()

gb = load_goodbooks()
best = gb.loc[gb["HitRate@10"].idxmax()]
pop = gb[gb["Model"] == "Popularity"].iloc[0]
hyb = gb[gb["Model"].str.startswith("Hybrid")].iloc[0]
content = gb[gb["Model"] == "Content"].iloc[0]
knn = gb[gb["Model"] == "Item-kNN"].iloc[0]
overlap_hybrid_content = (hyb["HitRate@10"] - hyb["HitRate@10 CI"]) <= (content["HitRate@10"] + content["HitRate@10 CI"])

c1, c2, c3 = st.columns(3)
c1.metric("Best model (HitRate@10)", best["Model"], f"{best['HitRate@10']:.3f}")
c2.metric("Hybrid vs popularity", f"{hyb['HitRate@10'] / pop['HitRate@10']:.1f}x",
          f"{hyb['HitRate@10'] - pop['HitRate@10']:+.3f} HitRate")
c3.metric("Hybrid vs random guessing", f"{hyb['HitRate@10'] / RANDOM_HITRATE:.0f}x")

st.markdown(
    f"""
- **The hybrid is the most accurate model.** It finds a held-out liked book in the top 10 for
  **{hyb['HitRate@10']:.0%}** of users, against **{pop['HitRate@10']:.0%}** for popularity.
- **The hybrid's lead over content-based filtering is {hyb['HitRate@10'] - content['HitRate@10']:+.3f}.**
  {'The confidence intervals overlap, so the difference may be chance.' if overlap_hybrid_content else 'The confidence intervals do not overlap, so the difference is reliable.'}
  See section 3.
- **Item-based collaborative filtering scores below popularity** ({knn['HitRate@10']:.3f} against {pop['HitRate@10']:.3f}).
  This points to the untuned implementation, not to the method itself. It is the first thing to tune.
- **Precision is low for every model, and that is expected.** Each user has many liked books, but
  only 10 slots are available, so a good model still gets only a few of them right in the list.
"""
)

# ============================================================ 2. Accuracy
st.header("2. Accuracy on Goodbooks-10k")
st.write("Bars show the mean across 5 folds. Error bars are 95% confidence intervals.")

metric = st.selectbox("Metric", ["HitRate@10", "NDCG@10", "Precision@10", "Recall@10"], index=0)
fig = go.Figure(go.Bar(
    x=gb["Model"], y=gb[metric], error_y=dict(type="data", array=gb[metric + " CI"]),
    marker_color=[color_for(m) for m in gb["Model"]],
    text=[f"{v:.3f}" for v in gb[metric]], textposition="outside",
))
fig.update_layout(yaxis_title=metric, height=420, margin=dict(t=30, b=40), showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Precision against recall")
st.write(
    "Models in the top-right find more of the user's liked books and rank them more accurately. "
    "The popularity model sits low because it recommends the same popular books to everyone."
)
fig = go.Figure()
for _, r in gb.iterrows():
    fig.add_trace(go.Scatter(
        x=[r["Recall@10"]], y=[r["Precision@10"]], mode="markers+text", text=[r["Model"]],
        textposition="top center", name=r["Model"],
        marker=dict(size=16, color=color_for(r["Model"])),
        error_x=dict(type="data", array=[r["Recall@10 CI"]]),
        error_y=dict(type="data", array=[r["Precision@10 CI"]]),
    ))
fig.update_layout(xaxis_title="Recall@10", yaxis_title="Precision@10", height=460,
                  showlegend=False, margin=dict(t=30, b=40))
st.plotly_chart(fig, use_container_width=True)

# ============================================================ 3. Significance
st.header("3. Is the hybrid really better?")
st.write(
    "Each bar is a model's HitRate@10 minus the hybrid's. A bar that stays below zero, "
    "with its error bar also below zero, means the hybrid is reliably better."
)
others = gb[~gb["Model"].str.startswith("Hybrid")].copy()
others["Diff"] = others["HitRate@10"] - hyb["HitRate@10"]
others["Diff CI"] = np.sqrt(others["HitRate@10 CI"] ** 2 + hyb["HitRate@10 CI"] ** 2)
others["Significant"] = others["Diff"].abs() > others["Diff CI"]
fig = go.Figure(go.Bar(
    x=others["Model"], y=others["Diff"], error_y=dict(type="data", array=others["Diff CI"]),
    marker_color=["#C00000" if s else "#A5A5A5" for s in others["Significant"]],
    text=[f"{v:+.3f}" for v in others["Diff"]], textposition="outside",
))
fig.add_hline(y=0, line_color="black", line_width=1)
fig.update_layout(yaxis_title="HitRate@10 minus hybrid", height=420, margin=dict(t=30, b=40), showlegend=False)
st.plotly_chart(fig, use_container_width=True)
st.caption("Red bars: the difference is larger than the combined confidence interval. Grey: the difference may be chance.")

# ============================================================ 4. Synthetic catalogue
st.header("4. Accuracy against coverage (synthetic catalogue)")
st.write(
    "The earlier 347-book experiment measured how many different books each model recommends, "
    "not only how accurate it is."
)
if SYNTHETIC_RESULTS.exists():
    syn = load_synthetic()
    summary = syn.groupby("strategy", sort=False).agg(
        HitRate=("HitRate@10", "mean"), HitRate_sd=("HitRate@10", "std"),
        Coverage=("Coverage", "mean"), Coverage_sd=("Coverage", "std"),
    ).reset_index()
    fig = go.Figure()
    for _, r in summary.iterrows():
        fig.add_trace(go.Scatter(
            x=[r["Coverage"]], y=[r["HitRate"]], mode="markers+text", text=[r["strategy"]],
            textposition="top center", name=r["strategy"], marker=dict(size=16, color=color_for(r["strategy"])),
            error_x=dict(type="data", array=[r["Coverage_sd"]]), error_y=dict(type="data", array=[r["HitRate_sd"]]),
        ))
    fig.update_layout(xaxis_title="Catalogue coverage", yaxis_title="HitRate@10", height=460,
                      showlegend=False, margin=dict(t=30, b=40))
    st.plotly_chart(fig, use_container_width=True)
    st.write(
        "The collaborative model covers almost the whole catalogue but is less accurate, "
        "while the hybrid is both accurate and broad. Content-based is accurate but narrower."
    )
else:
    st.info("evaluation_results.csv not found. Run scripts/evaluate.py to show this section.")

# ============================================================ 5. Live insights
st.header("5. Live insights for a user")
st.write("Choose a user to see how their recommendations depend on the content and collaborative scores.")

rec, books, ratings = load_recommender()
user_ids = sorted(ratings["user_id"].unique().tolist())
col1, col2, col3 = st.columns([2, 2, 1])
user_id = col1.selectbox("User", user_ids, index=0)
alpha = col2.slider("Alpha (1 = content only, 0 = collaborative only)", 0.0, 1.0, 0.5, 0.05)
top_n = col3.selectbox("Top N", [5, 10], index=1)

content_raw, collab_raw, fallback, rated_ids = rec._compute_scores(int(user_id))
cold = int(user_id) not in rec._user_vectors
if cold:
    st.info("This user has no ratings, so the popularity fallback is used. Personal scores are not available.")
    norm_c = norm_f = np.zeros(len(books))
else:
    norm_c = rec._min_max_norm(content_raw)
    norm_f = rec._min_max_norm(collab_raw)
rated_set = set(rated_ids)


def top_list(a):
    if cold:
        final = fallback
    else:
        final = a * norm_c + (1 - a) * norm_f
    order = np.argsort(-final)
    picks = [i for i in order if int(books.at[i, "book_id"]) not in rated_set][:top_n]
    return picks, final


picks, final = top_list(alpha)
titles = [books.at[i, "title"][:45] for i in picks]

st.subheader("Score breakdown for the recommended books")
fig = go.Figure()
fig.add_trace(go.Bar(name="Content score", x=titles, y=[norm_c[i] for i in picks], marker_color="#4472C4"))
fig.add_trace(go.Bar(name="Collaborative score", x=titles, y=[norm_f[i] for i in picks], marker_color="#ED7D31"))
fig.add_trace(go.Scatter(name="Hybrid score", x=titles, y=[final[i] for i in picks], mode="markers",
                         marker=dict(size=14, color="#70AD47", symbol="diamond")))
fig.update_layout(barmode="group", height=460, yaxis_title="Normalised score (0 to 1)",
                  margin=dict(t=30, b=160), xaxis_tickangle=-40)
st.plotly_chart(fig, use_container_width=True)

if not cold:
    st.subheader("How alpha changes the list")
    st.write(
        "Each point shows one alpha value. The first line counts how many of the top recommendations "
        "are shared with the list at alpha 0.5. The second counts how many different categories the list covers."
    )
    ref_set = set(top_list(0.5)[0])
    alphas = np.round(np.linspace(0, 1, 11), 2)
    shared, categories = [], []
    for a in alphas:
        picks_a, _ = top_list(a)
        shared.append(len(set(picks_a) & ref_set))
        categories.append(books.iloc[picks_a]["category"].nunique())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=alphas, y=shared, mode="lines+markers", name="Shared with alpha 0.5"))
    fig.add_trace(go.Scatter(x=alphas, y=categories, mode="lines+markers", name="Categories in the list"))
    fig.update_layout(xaxis_title="Alpha", yaxis_title=f"Count (out of {top_n})", height=380,
                      margin=dict(t=30, b=40), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    content_list = set(top_list(1.0)[0])
    collab_list = set(top_list(0.0)[0])
    union = content_list | collab_list
    agreement = len(content_list & collab_list) / len(union) if union else 0
    m1, m2 = st.columns(2)
    m1.metric("Agreement between content-only and collaborative-only lists", f"{agreement:.0%}",
              help="Share of books that appear in both lists. Low agreement means the two signals find different books.")
    m2.metric("Categories in the 50/50 list", categories[5])

st.subheader("Top recommendations")
st.dataframe(pd.DataFrame({
    "Title": [books.at[i, "title"] for i in picks],
    "Author": [books.at[i, "author"] for i in picks],
    "Category": [books.at[i, "category"] for i in picks],
    "Content": [round(float(norm_c[i]), 3) for i in picks],
    "Collaborative": [round(float(norm_f[i]), 3) for i in picks],
    "Hybrid": [round(float(final[i]), 3) for i in picks],
}), use_container_width=True)
