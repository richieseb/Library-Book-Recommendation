# Smart Library: Book Discovery, Hybrid Recommender & Resource Analytics

A modular Python mini project for book discovery, personalized recommendations, and catalog engagement analytics. The Streamlit app runs on a 10,000-book catalogue built from the public Goodbooks-10k dataset. Evaluation scripts benchmark the recommendation models on Goodbooks-10k and on the original 347-book synthetic catalogue.

Streamlit link: https://library-book-recommendation-richieseb.streamlit.app/

---

## Problem Statement & Objectives

### Problem Statement
* Manual catalog searching slows down book discovery.
* Readers frequently miss relevant titles across genres and topics.
* Static catalog listings lack personalized recommendations.
* Catalog engagement is uneven across topics and individual titles.
* Handling diverse reader preferences requires combining content metadata with interaction signals.

### Objectives
* **Objective 1:** Develop a recommendation engine that suggests books tailored to user preferences using content similarity and user-item collaborative filtering, with a popularity fallback for cold-start users.
* **Objective 2:** Improve book discovery and reader satisfaction through multi-field search, filtering, sorting, and personalized recommendations.
* **Objective 3:** Surface catalog engagement analytics: lowest-interaction books, genre/topic demand concentration, and high-rated/low-interaction discovery gaps.

---

## Dataset Summary

### Streamlit app catalogue (Goodbooks-10k)

| Dataset | Rows | Key Columns & Stats |
| :--- | :--- | :--- |
| `data/books_goodbooks.csv` | 10,000 books | `book_id`, `isbn`, `title`, `author`, `genre` (Fiction / Non Fiction), `topic` and `category` (27 genre categories), `description` (author and most common user tags), `rating` (average Goodreads rating), `reviews` (ratings count), `availability_status` (all "Available") |
| `data/ratings_goodbooks.csv` | 560,326 ratings | `user_id` (5,000 sampled users, remapped to 1–5000), `book_id`, `rating` (1–5) |

The app derives `genre` and `topic` as proxies, since Goodbooks does not provide them. Shelf tags such as "to-read" and "favorites" are removed from the descriptions.

### Original synthetic catalogue (used by `scripts/evaluate.py`)

| Dataset | Rows | Key Columns & Stats |
| :--- | :--- | :--- |
| `data/books_clean.csv` | 347 books | `book_id`, `title`, `author`, `genre` (`Non Fiction`: 190, `Fiction`: 157), `rating` (3.3–4.9, mean 4.61, median 4.60), `reviews` (37–87,841, mean 9,773.30), `price` ($0.00–$105.00, mean $13.02), `years_on_list`, `first_year`–`last_year` (2009–2019), `topic` (14 categories) |
| `data/ratings_synthetic.csv` | 12,845 ratings | `user_id` (500 unique users), `book_id` (all 347 books covered), `rating` |

### Goodbooks-10k (used by the evaluation script)

Goodbooks-10k is a public dataset of book ratings from Goodreads. It is **not stored in this repository** because it is about 90 MB. The evaluation script downloads it automatically the first time it runs (see [Getting the Goodbooks dataset](#getting-the-goodbooks-dataset)).

| File | Contents |
| :--- | :--- |
| `books.csv` | 10,000 books: titles, authors, ratings count, identifiers |
| `ratings.csv` | About 6 million ratings from about 53,000 users (1 to 5 stars) |
| `book_tags.csv` / `tags.csv` | User-assigned tags for each book, used as content text |

The evaluation uses the 2,000 most-rated books and 5,000 sampled users with at least 20 ratings each, which gives about 380,000 ratings.

---

## Project Architecture & Module Guide

```text
library-recommender/
├── data/
│   ├── books_goodbooks.csv        # app catalogue (10,000 books)
│   ├── ratings_goodbooks.csv      # app ratings (5,000 users)
│   ├── books_clean.csv            # original synthetic catalogue
│   ├── ratings_synthetic.csv      # original synthetic ratings
│   └── goodbooks/                 # raw Goodbooks files, downloaded automatically, git-ignored
├── src/
│   ├── __init__.py                # Exposes load_library_data at package level
│   ├── data_loader.py             # Loads CSVs, enforces types, removes orphan/duplicate rows
│   ├── search.py                  # Keyword + genre/topic/rating/price filtering and sorting
│   ├── recommender.py             # HybridBookRecommender (sparse, computed on demand)
│   ├── analytics.py               # compute_resource_analytics (low engagement, topic demand, gaps)
│   ├── ratings.py                 # Rating submission and book summary refresh
│   ├── catalogue.py               # Add, edit and delete books
│   └── auth.py                    # Registration and login (PBKDF2 password hashing)
├── scripts/
│   ├── prepare_goodbooks_app.py   # Builds the 10,000-book app catalogue and ratings
│   ├── goodbooks_eval.py          # 5-fold evaluation on Goodbooks-10k
│   ├── evaluate.py                # Holdout evaluation on the synthetic catalogue
│   └── prepare_dataset.py         # Builds the original synthetic catalogue
├── app.py                         # Streamlit UI
├── goodbooks_results.csv          # Output of goodbooks_eval.py
├── evaluation_results.csv         # Output of evaluate.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

The app reads `data/books_goodbooks.csv` and `data/ratings_goodbooks.csv`, which are included in the repository. To rebuild them from the raw Goodbooks files, run this from the repository root:

```bash
python scripts/prepare_goodbooks_app.py
streamlit run app.py
```

---

## Evaluation

Two evaluations are included. Both must be run from the repository root.

### 1. Goodbooks-10k benchmark (`scripts/goodbooks_eval.py`)

5-fold cross-validation over users. For each user, liked books (rating 4 or 5) are split into five folds. Each fold is held out in turn, the models are trained on everything else, and the top 10 unrated books are checked against the held-out fold. Results are the mean over folds with a 95% confidence interval.

Models:
* **Popularity:** number of training ratings per book.
* **Content:** TF-IDF over author names and each book's 15 most common user tags, with cosine similarity.
* **Item-kNN:** mean-centred ratings, item cosine similarity with shrinkage for few co-ratings, 50 nearest neighbours per book.
* **SVD-20 / SVD-50:** TruncatedSVD on mean-centred ratings with 20 or 50 latent factors.
* **Hybrid (Content + SVD-50):** row z-scored content and SVD-50 scores blended with weight 0.5.

| Model | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 |
| :--- | :---: | :---: | :---: | :---: |
| Popularity | 0.082 ± 0.002 | 0.073 ± 0.002 | 0.096 ± 0.002 | 0.481 ± 0.006 |
| Content | 0.120 ± 0.004 | 0.122 ± 0.001 | 0.153 ± 0.004 | 0.635 ± 0.018 |
| Item-kNN | 0.034 ± 0.001 | 0.032 ± 0.001 | 0.050 ± 0.001 | 0.215 ± 0.006 |
| SVD-20 | 0.099 ± 0.003 | 0.093 ± 0.002 | 0.135 ± 0.002 | 0.561 ± 0.008 |
| SVD-50 | 0.094 ± 0.003 | 0.088 ± 0.002 | 0.128 ± 0.003 | 0.558 ± 0.010 |
| **Hybrid (Content + SVD-50)** | **0.154 ± 0.004** | **0.150 ± 0.003** | **0.197 ± 0.004** | **0.727 ± 0.010** |

Random guessing gives a HitRate@10 of about 0.005. Metrics are in `goodbooks_results.csv`.

**Note on Item-kNN:** this implementation scores below popularity, which is unusual for item-based methods. It is likely due to the untuned neighbourhood and shrinkage settings rather than the method itself, so treat that row as a lower bound.

### 2. Synthetic catalog holdout (`scripts/evaluate.py`)

Leave-one-out on the 347-book synthetic catalogue, repeated over five seeds, checking whether one held-out liked book appears in the top 10. Results are in `evaluation_results.csv`.

| Strategy | HitRate@10 | MRR@10 | Coverage |
| :--- | :---: | :---: | :---: |
| Popularity (cold-start) | 0.057 ± 0.005 | 0.021 ± 0.004 | 0.029 |
| Content-Based | 0.241 ± 0.008 | 0.075 ± 0.005 | 0.756 ± 0.006 |
| Collaborative | 0.148 ± 0.007 | 0.037 ± 0.004 | 0.953 ± 0.007 |
| Hybrid (α = 0.5) | 0.262 ± 0.017 | 0.077 ± 0.006 | 0.870 ± 0.008 |

The collaborative score changed in this version. It is now normalised by the similarity to the books the user has rated, which avoids a bias in the earlier version and makes the model scale to 10,000 books. On this small synthetic data it is less accurate than before, while the hybrid is slightly better. The synthetic ratings may favour genre-based content matching, so read these results with that in mind.

---

## Getting the Goodbooks dataset

The dataset is downloaded automatically when you run the evaluation script for the first time. The script saves the four CSV files to `data/goodbooks/`.

```bash
python scripts/goodbooks_eval.py
```

To download the files manually instead, run these commands from the repository root:

```bash
mkdir -p data/goodbooks
cd data/goodbooks
for f in books ratings book_tags tags; do
  curl -L -o "$f.csv" "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/$f.csv"
done
cd ../..
```

On Windows PowerShell, use:

```powershell
New-Item -ItemType Directory -Force data\goodbooks | Out-Null
foreach ($f in "books","ratings","book_tags","tags") {
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/$f.csv" -OutFile "data\goodbooks\$f.csv"
}
```

Then run the evaluation:

```bash
python scripts/goodbooks_eval.py
```

The data is git-ignored (`data/goodbooks/` in `.gitignore`), so it will not be committed.

Original dataset: https://github.com/zygmuntz/goodbooks-10k

---

## Reproducing the catalog data

```bash
python scripts/prepare_dataset.py
```

---

## Limitations

* Goodbooks has no book descriptions, so the content model uses author names and user tags. Genre and topic are proxies derived from the tags.
* Every book is marked "Available" because Goodbooks has no loan data, so the availability filter has no effect.
* Ratings and user accounts are saved to local CSV and JSON files. Hosted platforms may not keep these changes across restarts.
* New user accounts start at ID 10001. If `data/users.json` contains accounts created before this change, delete it so their IDs do not clash with the sampled ratings users.
