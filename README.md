# Smart Library: Book Discovery, Hybrid Recommender & Resource Analytics

A modular Python mini project for book discovery, personalized recommendations, and catalog engagement analytics. The Streamlit app runs on a small catalog (`books_clean.csv`, `ratings_synthetic.csv`). A separate evaluation script benchmarks the recommendation models on the public Goodbooks-10k dataset.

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

### Library catalog (used by the Streamlit app)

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
│   ├── books_clean.csv
│   ├── ratings_synthetic.csv
│   └── goodbooks/                 # downloaded automatically, git-ignored
├── src/
│   ├── __init__.py                # Exposes load_library_data at package level
│   ├── data_loader.py             # Loads CSVs, enforces types, removes orphan/duplicate rows
│   ├── search.py                  # Keyword + genre/topic/rating/price filtering and sorting
│   ├── recommender.py             # HybridBookRecommender (TF-IDF + item similarity + popularity)
│   ├── analytics.py               # compute_resource_analytics (low engagement, topic demand, gaps)
│   ├── ratings.py                 # Rating submission and book summary refresh
│   ├── catalogue.py               # Add, edit and delete books
│   └── auth.py                    # Registration and login (PBKDF2 password hashing)
├── scripts/
│   ├── prepare_dataset.py         # Builds the catalog CSVs
│   ├── evaluate.py                # Holdout evaluation on the synthetic catalog
│   └── goodbooks_eval.py          # 5-fold evaluation on Goodbooks-10k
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

```bash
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

Leave-one-out on the 347-book catalog, repeated over five seeds, checking whether one held-out liked book appears in the top 10. Results are in `evaluation_results.csv`.

| Strategy | HitRate@10 | MRR@10 | Coverage |
| :--- | :---: | :---: | :---: |
| Popularity (cold-start) | 0.057 ± 0.005 | 0.021 ± 0.004 | 0.029 |
| Content-Based | 0.241 ± 0.008 | 0.075 ± 0.005 | 0.756 ± 0.006 |
| Collaborative | 0.211 ± 0.010 | 0.051 ± 0.005 | 0.963 ± 0.010 |
| Hybrid (α = 0.5) | 0.255 ± 0.013 | 0.074 ± 0.007 | 0.860 ± 0.006 |

The synthetic ratings may favour genre-based content matching, so these results should be read with that in mind.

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

* The Streamlit app uses the 347-book synthetic catalog. The Goodbooks models are evaluated offline and are not yet connected to the app.
* Book descriptions are generated from title, author and category. Goodbooks has no descriptions, so the content model uses user tags instead.
* Ratings and user accounts are saved to local CSV and JSON files. Hosted platforms may not keep these changes across restarts.
