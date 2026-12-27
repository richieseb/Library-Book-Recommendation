import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


class HybridBookRecommender:
    """Hybrid recommender that scales to tens of thousands of books.

    Nothing is precomputed as a dense books x books matrix. Scores for a user are
    computed on demand from the user's rated books:
      - content score: TF-IDF cosine between every book and the user's rating-weighted profile
      - collaborative score: item-item cosine between every book and the user's rated books,
        weighted by the user's ratings and normalised by the similarities to rated books only
      - fallback (cold start): 0.7 * normalised rating + 0.3 * normalised log(reviews)
    """

    def __init__(self, books: pd.DataFrame, ratings: pd.DataFrame):
        self.books = books.reset_index(drop=True).copy()
        self.ratings = ratings.copy()
        self.book_id_to_idx = {int(bid): idx for idx, bid in enumerate(self.books["book_id"])}
        self._build_content_matrix()
        self._build_user_item_matrix()
        self._fallback_scores = (
            0.7 * self._min_max_norm(self.books["rating"].fillna(0.0).values)
            + 0.3 * self._min_max_norm(np.log1p(self.books["reviews"].clip(lower=0).values))
        )

    def _build_content_matrix(self) -> None:
        corpus = (
            self.books["description"].fillna("").astype(str)
            + " "
            + (self.books["author"].fillna("").astype(str) + " ") * 2
            + (self.books["category"].fillna("").astype(str) + " ") * 2
        )
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        # rows are L2-normalised by default, so a dot product equals cosine similarity
        self.tfidf_matrix = vectorizer.fit_transform(corpus).tocsr()

    def _build_user_item_matrix(self) -> None:
        n_books = len(self.books)
        if self.ratings.empty:
            self.user_index = {}
            self.item_norm = sparse.csr_matrix((n_books, 0))
            self._user_vectors = {}
            return

        users = self.ratings["user_id"].astype(int).unique()
        self.user_index = {int(u): i for i, u in enumerate(users)}
        rows = self.ratings["book_id"].astype(int).map(self.book_id_to_idx).to_numpy()
        cols = self.ratings["user_id"].astype(int).map(self.user_index).to_numpy()
        vals = self.ratings["rating"].astype(float).to_numpy()
        keep = ~pd.isna(rows)
        rows, cols, vals = rows[keep].astype(int), cols[keep], vals[keep]

        # books x users matrix of raw ratings, rows normalised for cosine similarity
        item_user = sparse.csr_matrix((vals, (rows, cols)), shape=(n_books, len(users)))
        norms = np.sqrt(np.asarray(item_user.multiply(item_user).sum(axis=1)).ravel())
        inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
        self.item_norm = sparse.diags(inv) @ item_user

        # per-user rated book indices and ratings
        self._user_vectors = {}
        grouped = pd.DataFrame({"u": cols, "b": rows, "r": vals}).groupby("u")
        for u, grp in grouped:
            uid = users[u]
            self._user_vectors[int(uid)] = (grp["b"].to_numpy(), grp["r"].to_numpy())

    @staticmethod
    def _min_max_norm(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        span = arr.max() - arr.min()
        if span <= 0.0:
            return np.zeros_like(arr, dtype=float)
        return (arr - arr.min()) / span

    def recommend_content_based(self, user_id: int, top_n: int = 5, exclude_rated: bool = True) -> pd.DataFrame:
        return self._format_results(user_id=user_id, top_n=top_n, alpha=1.0,
                                    use_collab=False, exclude_rated=exclude_rated)

    def recommend_collaborative(self, user_id: int, top_n: int = 5, exclude_rated: bool = True) -> pd.DataFrame:
        return self._format_results(user_id=user_id, top_n=top_n, alpha=0.0,
                                    use_collab=True, exclude_rated=exclude_rated)

    def recommend_hybrid(self, user_id: int, top_n: int = 10, alpha: float = 0.5,
                         exclude_rated: bool = True) -> pd.DataFrame:
        return self._format_results(user_id=user_id, top_n=top_n, alpha=alpha,
                                    use_collab=True, exclude_rated=exclude_rated)

    def _compute_scores(self, user_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, set[int]]:
        n_books = len(self.books)
        content_scores = np.zeros(n_books, dtype=float)
        collab_scores = np.zeros(n_books, dtype=float)
        rated_book_ids: set[int] = set()

        vec = self._user_vectors.get(int(user_id))
        if vec is not None:
            rated_idx, rated_vals = vec
            rated_book_ids = {int(self.books.at[i, "book_id"]) for i in rated_idx}
            total = rated_vals.sum()
            if total > 0.0:
                w = sparse.csr_matrix((rated_vals, (np.zeros(len(rated_idx), dtype=int), rated_idx)),
                                      shape=(1, n_books))
                profile = w @ self.tfidf_matrix          # 1 x vocab
                content_scores = np.asarray((self.tfidf_matrix @ profile.T).todense()).ravel() / total

            # similarity of every book to the user's rated books only
            sims = (self.item_norm @ self.item_norm[rated_idx].T).toarray()   # books x rated
            num = sims @ rated_vals
            den = np.abs(sims).sum(axis=1)
            collab_scores = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0.0)

        return content_scores, collab_scores, self._fallback_scores, rated_book_ids

    def _format_results(self, user_id: int, top_n: int, alpha: float,
                        use_collab: bool, exclude_rated: bool) -> pd.DataFrame:
        allowed_top_n = top_n if top_n in (5, 10) else (5 if top_n < 8 else 10)
        clamped_alpha = float(np.clip(alpha, 0.0, 1.0))

        content_scores, collab_scores, fallback_scores, rated_book_ids = self._compute_scores(user_id)
        has_ratings = int(user_id) in self._user_vectors

        if not has_ratings:
            final_scores = fallback_scores
        elif not use_collab:
            norm_c = self._min_max_norm(content_scores)
            final_scores = norm_c if norm_c.max() > 0 else fallback_scores
        else:
            norm_c = self._min_max_norm(content_scores)
            norm_f = self._min_max_norm(collab_scores)
            if norm_c.max() == 0 and norm_f.max() == 0:
                final_scores = fallback_scores
            else:
                final_scores = clamped_alpha * norm_c + (1.0 - clamped_alpha) * norm_f

        out = self.books.copy()
        out["recommendation_score"] = np.round(final_scores, 4)

        if exclude_rated and rated_book_ids:
            out = out[~out["book_id"].isin(rated_book_ids)]

        out = out.sort_values(
            by=["recommendation_score", "rating", "reviews"],
            ascending=[False, False, False],
        ).head(allowed_top_n).reset_index(drop=True)

        cols = ["book_id", "isbn", "title", "author", "category", "description",
                "availability_status", "rating", "recommendation_score"]
        return out[[c for c in cols if c in out.columns]]
