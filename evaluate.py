"""Offline evaluation of the recommendation strategies.

Protocol (leave-one-out, repeated over several random seeds):
  1. For every user, hold out ONE rating of 4 or 5 (a "liked" book).
  2. Train the recommender on the remaining ratings.
  3. Recommend the top 10 unrated books and check whether the held-out book appears.

Metrics: HitRate@10 (share of users whose held-out book is in the top 10),
MRR@10 (mean reciprocal rank), and catalogue coverage (share of distinct books
ever recommended). The popularity fallback is reported as the cold-start baseline.
"""
import os
import sys

import numpy as np
import pandas as pd

# make the repository root importable when run as scripts/evaluate.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_library_data
from src.recommender import HybridBookRecommender

K = 10
SEEDS = [0, 1, 2, 3, 4]
COLD_START_USER = -1  # unknown user id -> popularity fallback path


def make_split(ratings: pd.DataFrame, seed: int):
    rng = np.random.default_rng(seed)
    liked = ratings[ratings["rating"] >= 4]
    held = {}
    for uid, grp in liked.groupby("user_id"):
        held[uid] = int(rng.choice(grp["book_id"].values))
    held_df = pd.DataFrame(
        [{"user_id": u, "book_id": b} for u, b in held.items()]
    )
    mask = ratings.set_index(["user_id", "book_id"]).index.isin(
        held_df.set_index(["user_id", "book_id"]).index
    )
    train = ratings[~mask].reset_index(drop=True)
    return train, held


def evaluate_strategy(rec, held, strategy, ratings_all):
    hits, rr, recommended = [], [], set()
    for uid, target in held.items():
        if strategy == "Popularity (cold-start)":
            df = rec.recommend_hybrid(COLD_START_USER, top_n=10)
        elif strategy == "Content-Based":
            df = rec.recommend_content_based(uid, top_n=10)
        elif strategy == "Collaborative":
            df = rec.recommend_collaborative(uid, top_n=10)
        else:
            df = rec.recommend_hybrid(uid, top_n=10, alpha=0.5)
        ids = df["book_id"].astype(int).tolist()[:K]
        recommended.update(ids)
        if target in ids:
            hits.append(1)
            rr.append(1.0 / (ids.index(target) + 1))
        else:
            hits.append(0)
            rr.append(0.0)
    n_books = rec.books.shape[0]
    return {
        "HitRate@10": np.mean(hits),
        "MRR@10": np.mean(rr),
        "Coverage": len(recommended) / n_books,
    }


def main():
    books, ratings = load_library_data()
    strategies = [
        "Popularity (cold-start)",
        "Content-Based",
        "Collaborative",
        "Hybrid (alpha=0.5)",
    ]
    rows = []
    for seed in SEEDS:
        train, held = make_split(ratings, seed)
        rec = HybridBookRecommender(books, train)
        for s in strategies:
            res = evaluate_strategy(rec, held, s, train)
            rows.append({"seed": seed, "strategy": s, **res})
    df = pd.DataFrame(rows)
    summary = (
        df.groupby("strategy", sort=False)[["HitRate@10", "MRR@10", "Coverage"]]
        .agg(["mean", "std"])
        .round(3)
    )
    print(f"Users evaluated per seed: {len(make_split(ratings, 0)[1])}")
    print(f"Random-guess HitRate@10 (approx): {K / (books.shape[0] - 26):.3f}")
    print(summary.to_string())
    df.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation_results.csv"), index=False)


if __name__ == "__main__":
    main()
