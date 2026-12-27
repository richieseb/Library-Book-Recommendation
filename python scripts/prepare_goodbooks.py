"""Evaluate recommendation models on the Goodbooks-10k dataset.

Models compared:
  - Popularity: number of training ratings per book.
  - Content: TF-IDF over author names and the most common user tags, cosine similarity.
  - Item-kNN: mean-centred ratings, item cosine similarity with shrinkage for few co-ratings,
    restricted to the 50 nearest neighbours per book.
  - SVD-k: TruncatedSVD on mean-centred user-item ratings (k latent factors).
  - Hybrid: row z-scored content and SVD-50 scores blended with alpha = 0.5.

Protocol: 5-fold cross-validation over users. For each user, liked books (rating >= 4)
are split into folds; the held-out fold is the test set and everything else is training.
Metrics at K = 10: Precision, Recall, NDCG, HitRate. Results are reported as the mean
over folds with a 95% confidence interval (t distribution, 4 degrees of freedom).

Run from the repository root:  python scripts/goodbooks_eval.py
"""
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
DATA_DIR = os.path.join("data", "goodbooks")
N_BOOKS = 2000          # most-rated books kept (keeps matrices small)
MIN_USER_RATINGS = 20   # users need at least this many ratings within the kept books
N_USERS = 5000          # sampled users for speed
TOP_TAGS = 15           # tags per book used as content text
K = 10
FOLDS = 5
SEED = 0
T_CRIT = 2.776          # t value for 95% CI, df = FOLDS - 1 = 4


def fetch():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in ["books.csv", "ratings.csv", "book_tags.csv", "tags.csv"]:
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            print("downloading", name)
            urllib.request.urlretrieve(BASE_URL + name, path)


def prepare():
    books = pd.read_csv(os.path.join(DATA_DIR, "books.csv"),
                        usecols=["book_id", "goodreads_book_id", "title", "authors", "ratings_count"])
    books = books.sort_values("ratings_count", ascending=False).head(N_BOOKS).reset_index(drop=True)
    books_set = set(books.book_id)
    gr_to_book = dict(zip(books.goodreads_book_id, books.book_id))

    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
    ratings = ratings[ratings.book_id.isin(books_set)]
    counts = ratings.groupby("user_id").size()
    eligible = counts[counts >= MIN_USER_RATINGS].index.to_numpy()
    rng = np.random.default_rng(SEED)
    users = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
    ratings = ratings[ratings.user_id.isin(users)].reset_index(drop=True)

    # content text: author names plus the most common user tags per book
    tags = pd.read_csv(os.path.join(DATA_DIR, "tags.csv"))
    bt = pd.read_csv(os.path.join(DATA_DIR, "book_tags.csv"))
    bt = bt[bt.goodreads_book_id.isin(gr_to_book)].copy()
    bt["book_id"] = bt.goodreads_book_id.map(gr_to_book)
    bt = bt.merge(tags, on="tag_id")
    bt = bt.sort_values("count", ascending=False).groupby("book_id").head(TOP_TAGS)
    tag_text = bt.assign(t=bt.tag_name.str.replace(" ", "_")).groupby("book_id")["t"].apply(" ".join)
    books["text"] = (
        books.authors.fillna("").str.replace(" ", "_").str.replace(",", " ")
        + " " + books.book_id.map(tag_text).fillna("")
    )
    return books, ratings


def tfidf_similarity(texts):
    X = TfidfVectorizer(token_pattern=r"[^\s]+", sublinear_tf=True).fit_transform(texts)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0.0)
    return S


def rank_top_k(scores, train_mask, k=K):
    s = np.where(train_mask, -np.inf, scores)
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def metrics(topk, test_mask):
    hits = np.take_along_axis(test_mask, topk, axis=1).astype(float)
    n_test = test_mask.sum(axis=1)
    keep = n_test > 0
    hits, n_test = hits[keep], n_test[keep]
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    dcg = (hits * discounts).sum(axis=1)
    idcg_cum = np.concatenate([[0], np.cumsum(discounts)])
    idcg = idcg_cum[np.minimum(n_test, K)]
    return {
        "Precision@10": (hits.sum(axis=1) / K).mean(),
        "Recall@10": (hits.sum(axis=1) / n_test).mean(),
        "NDCG@10": (dcg / idcg).mean(),
        "HitRate@10": (hits.sum(axis=1) > 0).mean(),
    }


def build_models(R, observed, user_mean, S_content):
    """Return dict of name -> score matrix, given the training matrix R (users x books)."""
    n_users, n_items = R.shape
    out = {}

    pop = observed.sum(axis=0).astype(float)
    out["Popularity"] = np.tile(pop, (n_users, 1))

    rated_sum = np.maximum(R.sum(axis=1, keepdims=True), 1e-9)
    out["Content"] = (R @ S_content) / rated_sum

    Rc = np.where(observed, R - user_mean[:, None], 0.0)
    co = observed.T.astype(float) @ observed.astype(float)
    norms = np.sqrt((Rc ** 2).sum(axis=0)) + 1e-9
    cos = (Rc.T @ Rc) / np.outer(norms, norms)
    lam = 10.0
    S_knn = cos * (co / (co + lam))
    np.fill_diagonal(S_knn, 0.0)
    # keep only the NEIGHBOURS most similar books per item
    NEIGHBOURS = 50
    thresh = -np.sort(-S_knn, axis=1)[:, NEIGHBOURS - 1:NEIGHBOURS]
    S_knn = np.where(S_knn >= thresh, S_knn, 0.0)
    num = Rc @ S_knn
    den = observed.astype(float) @ np.abs(S_knn) + 1e-9
    out["Item-kNN"] = num / den

    for k in [20, 50]:
        svd = TruncatedSVD(n_components=k, random_state=SEED)
        U = svd.fit_transform(Rc)
        out[f"SVD-{k}"] = U @ svd.components_ + user_mean[:, None]

    def zrow(M):
        return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)

    out["Hybrid (Content + SVD-50)"] = 0.5 * zrow(out["Content"]) + 0.5 * zrow(out["SVD-50"])
    return out


def main():
    fetch()
    books, ratings = prepare()
    print(f"books={len(books)} users={ratings.user_id.nunique()} ratings={len(ratings)}")

    bidx = {b: i for i, b in enumerate(books.book_id)}
    uids = ratings.user_id.unique()
    uidx = {u: i for i, u in enumerate(uids)}
    r_u = ratings.user_id.map(uidx).to_numpy()
    r_i = ratings.book_id.map(bidx).to_numpy()
    r_v = ratings.rating.to_numpy().astype(float)
    n_users, n_items = len(uids), len(books)

    S_content = tfidf_similarity(books.text.tolist())

    # assign each liked rating to a fold, round-robin within each user
    liked = r_v >= 4
    fold_of = np.full(len(r_v), -1)
    liked_idx = np.where(liked)[0]
    rng = np.random.default_rng(SEED)
    rng.shuffle(liked_idx)
    per_user_pos = {}
    for pos in liked_idx:
        u = r_u[pos]
        c = per_user_pos.get(u, 0)
        fold_of[pos] = c % FOLDS
        per_user_pos[u] = c + 1

    results = {}
    for f in range(FOLDS):
        test_rows = liked & (fold_of == f)
        train_rows = ~test_rows
        R = np.zeros((n_users, n_items))
        R[r_u[train_rows], r_i[train_rows]] = r_v[train_rows]
        observed = R > 0
        test_mask = np.zeros((n_users, n_items), dtype=bool)
        test_mask[r_u[test_rows], r_i[test_rows]] = True
        user_mean = np.where(observed.sum(1) > 0, R.sum(1) / np.maximum(observed.sum(1), 1), 3.0)

        models = build_models(R, observed, user_mean, S_content)
        for name, scores in models.items():
            topk = rank_top_k(scores, observed)
            results.setdefault(name, []).append(metrics(topk, test_mask))
        print("fold", f, "done")

    rows = []
    for name, folds in results.items():
        df = pd.DataFrame(folds)
        row = {"Model": name}
        for m in df.columns:
            mean = df[m].mean()
            ci = T_CRIT * df[m].std(ddof=1) / np.sqrt(len(df))
            row[m] = f"{mean:.3f} ± {ci:.3f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("goodbooks_results.csv", index=False)

    print(f"Random HitRate@10 (approx): {K / n_items:.4f}")


if __name__ == "__main__":
    main()
