"""Model comparison dashboard: evaluation results and live score breakdowns."""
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

COLORS = {
    "Popularity": "#9E9E9E",
    "Popularity (cold-start)": "#9E9E9E",
    "Content": "#4472C4",
    "Content-Based": "#4472C4",
    "Item-kNN": "#ED7D31",
    "Collaborative": "#ED7D31",
    "SVD-20": "#A5A5A5",
    "SVD-50": "#7F7F7F",
    "Hybrid (Content + SVD-50)": "#70AD47",
    "Hybrid (alpha=0.5)": "#70AD47",
}

st.set_page_config(page_title="Model Comparison", layout="wide")
st.title("Model Comparison")
st.caption("Evaluation results and live score breakdowns for the Smart Library recommenders.")


def parse_pm(value: str) -> tuple[float, float]:
    """Turn '0.082 ± 0.002' into (0.082, 0.002)."""
    mean, pm = str(value).split("±")
    return float(mean), float(pm)


@st.cache_data
def load_goodbooks_results() -> pd.DataFrame:
    raw = pd.read_csv(GOODBOOKS_RESULTS)
    rows = []
    for _, r in raw.iterrows():
        row = {"Model": r["Model"]}
        for metric in ["Precision@10", "Recall@10", "NDCG@10", "HitRate@10"]:
            row[metric], row[metric + " CI"] = parse_pm(r[metric])
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data
def load_synthetic_results() -> pd.DataFrame:
    return pd.read_csv(SYNTHETIC_RESULTS)


@st.cache_resource
def load_recommender():
    books, ratings = load_library_data(BOOKS_PATH, RATINGS_PATH)
    return HybridBookRecommender(books, ratings), books, ratings


def bar_with_error(models, values, errors, colors, title, yaxis_title):
    fig = go.Figure(
        go.Bar(
            x=models,
            y=values,
            error_y=dict(type="data", array=errors, visible=True),
            marker_color=colors,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(title=title, yaxis_title=yaxis_title, height=420,
                      margin=dict(t=60, b=40), showlegend=False)
    return fig


# ---------------------------------------------------------------- 1. Goodbooks evaluation
st.header("1. Offline evaluation on Goodbooks-10k")
st.write(
    "Each model was tested with 5-fold cross-validation over users. "
    "Bars show the mean across folds; error bars show the 95% confidence interval."
)

if not GOODBOOKS_RESULTS.exists():
    st.error("goodbooks_results.csv not found. Run scripts/goodbooks_eval.py first.")
else:
    gb = load_goodbooks_results()
    metric = st.selectbox("Metric", ["HitRate@10", "NDCG@10", "Precision@10", "Recall@10"], index=0)
    st.plotly_chart(
        bar_with_error(
            gb["Model"], gb[metric], gb[metric + " CI"],
            [COLORS.get(m, "#4472C4") for m in gb["Model"]],
            f"{metric} by model", metric,
        ),
        use_container_width=True,
    )

    st.subheader("All metrics side by side")
    fig = go.Figure()
    for m in ["Precision@10", "Recall@10", "NDCG@10", "HitRate@10"]:
        fig.add_trace(go.Bar(name=m, x=gb["Model"], y=gb[m],
                             error_y=dict(type="data", array=gb[m + " CI"])))
    fig.update_layout(barmode="group", height=480, yaxis_title="Score",
                      margin=dict(t=30, b=40))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Table")
    st.dataframe(gb.set_index("Model").round(3), use_container_width=True)

    st.subheader("How much better than random?")
    random_rate = 0.005
    lift = gb.assign(Lift=gb["HitRate@10"] / random_rate)
    st.plotly_chart(
        bar_with_error(lift["Model"], lift["Lift"], np.zeros(len(lift)),
                       [COLORS.get(m, "#4472C4") for m in lift["Model"]],
                       "HitRate@10 relative to random guessing (times better)",
                       "Times better than random"),
        use_container_width=True,
    )

# ---------------------------------------------------------------- 2. Synthetic catalogue
st.header("2. Synthetic catalogue (347 books)")
st.write(
    "Leave-one-out test repeated over five seeds. Each point is one seed; "
    "the larger marker is the mean."
)

if not SYNTHETIC_RESULTS.exists():
    st.error("evaluation_results.csv not found. Run scripts/evaluate.py first.")
else:
    syn = load_synthetic_results()
    fig = go.Figure()
    for strategy, grp in syn.groupby("strategy", sort=False):
        fig.add_trace(go.Box(y=grp["HitRate@10"], name=strategy,
                             marker_color=COLORS.get(strategy, "#4472C4"), boxpoints="all", jitter=0.4))
    fig.update_layout(title="HitRate@10 across seeds", yaxis_title="HitRate@10",
                      height=460, showlegend=False, margin=dict(t=60, b=40))
    st.plotly_chart(fig, use_container_width=True)

    summary = syn.groupby("strategy", sort=False).agg(
        HitRate=("HitRate@10", "mean"), MRR=("MRR@10", "mean"), Coverage=("Coverage", "mean")
    ).reset_index()
    st.subheader("Accuracy against catalogue coverage")
    st.write("Models in the top-right corner both find relevant books and recommend a wide range of titles.")
    fig = go.Figure()
    for _, r in summary.iterrows():
        fig.add_trace(go.Scatter(x=[r["Coverage"]], y=[r["HitRate"]], mode="markers+text",
                                 name=r["strategy"], text=[r["strategy"]], textposition="top center",
                                 marker=dict(size=16, color=COLORS.get(r["strategy"], "#4472C4"))))
    fig.update_layout(xaxis_title="Catalogue coverage", yaxis_title="HitRate@10",
                      height=460, showlegend=False, margin=dict(t=30, b=40))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- 3. Live score breakdown
st.header("3. Live score breakdown for a user")
st.write(
    "Pick a user and an alpha value. The chart shows the content and collaborative scores "
    "for the top recommendations, and how the hybrid score combines them."
)

if not Path(BOOKS_PATH).exists():
    st.error("data/books_goodbooks.csv not found.")
else:
    rec, books, ratings = load_recommender()
    user_ids = sorted(ratings["user_id"].unique().tolist())
    col1, col2, col3 = st.columns([2, 2, 1])
    user_id = col1.selectbox("User", user_ids, index=0)
    alpha = col2.slider("Alpha (1 = content only, 0 = collaborative only)", 0.0, 1.0, 0.5, 0.05)
    top_n = col3.selectbox("Top N", [5, 10], index=1)

    content, collab, fallback, rated_ids = rec._compute_scores(int(user_id))
    if int(user_id) not in rec._user_vectors:
        st.info("This user has no ratings, so the popularity fallback is used.")
        final = fallback
    else:
        norm_c = rec._min_max_norm(content)
        norm_f = rec._min_max_norm(collab)
        final = alpha * norm_c + (1 - alpha) * norm_f
        content, collab = norm_c, norm_f

    order = np.argsort(-final)
    rated_set = set(rated_ids)
    picks = [i for i in order if int(books.at[i, "book_id"]) not in rated_set][:top_n]
    titles = [books.at[i, "title"][:45] for i in picks]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Content score", x=titles, y=[content[i] for i in picks], marker_color="#4472C4"))
    fig.add_trace(go.Bar(name="Collaborative score", x=titles, y=[collab[i] for i in picks], marker_color="#ED7D31"))
    fig.add_trace(go.Scatter(name="Hybrid score", x=titles, y=[final[i] for i in picks],
                             mode="markers", marker=dict(size=14, color="#70AD47", symbol="diamond")))
    fig.update_layout(barmode="group", height=500, yaxis_title="Normalised score (0 to 1)",
                      margin=dict(t=30, b=160), xaxis_tickangle=-40)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("How scores are spread across the catalogue")
    hist = go.Figure()
    hist.add_trace(go.Histogram(x=content, name="Content", opacity=0.6, marker_color="#4472C4"))
    hist.add_trace(go.Histogram(x=collab, name="Collaborative", opacity=0.6, marker_color="#ED7D31"))
    hist.update_layout(barmode="overlay", height=380, xaxis_title="Normalised score",
                       yaxis_title="Number of books", margin=dict(t=30, b=40))
    st.plotly_chart(hist, use_container_width=True)

    st.subheader("Top recommendations")
    st.dataframe(pd.DataFrame({
        "Title": [books.at[i, "title"] for i in picks],
        "Author": [books.at[i, "author"] for i in picks],
        "Content": [round(float(content[i]), 3) for i in picks],
        "Collaborative": [round(float(collab[i]), 3) for i in picks],
        "Hybrid": [round(float(final[i]), 3) for i in picks],
    }), use_container_width=True)
