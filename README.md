# DSA 4060XA - Meal / Recipe Recommender

Individual Recommender Systems Project - **Option 21: Meal / Recipe Recommender**
USIU-Africa · BSc Data Science and Analytics

> **Goal:** for each Food.com user, recommend 10 recipes they have not tried yet and are likely to enjoy, using their past ratings and the recipes' ingredients and tags.

| | |
|---|---|
| **Users** | Food.com members who rate recipes (7,196 after cleaning) |
| **Items** | Recipes, with ingredients, tags, cooking time and nutrition (12,474 after cleaning) |
| **Interactions** | 1-5 star ratings with dates (298,969 after cleaning) |
| **"Liked"** | rating >= 4 |
| **Final model** | Hybrid: 70% PureSVD (latent factors) + 30% content-based (ingredients/tags) |

---

## Results (test set = newest 20% of each user's ratings)

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage | Novelty | Diversity | Avg popularity |
|---|---|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.0133 | 0.0240 | 0.0204 | 11.9% | 0.4% | 3.97 | 0.93 | 466 |
| Content-based | 0.0027 | 0.0042 | 0.0039 | 2.5% | 39.7% | 8.59 | 0.70 | 29 |
| Funk-SVD | 0.0009 | 0.0012 | 0.0013 | 0.9% | 0.6% | 8.03 | 0.96 | 35 |
| PureSVD (k=15) | 0.0137 | 0.0251 | 0.0222 | 12.3% | 3.7% | 4.53 | 0.93 | 348 |
| **Hybrid (alpha=0.7)** | **0.0139** | **0.0254** | **0.0225** | **12.4%** | 13.6% | 4.92 | 0.88 | 306 |

- The hybrid beats the popularity baseline on all four ranking metrics (NDCG@10 +10.2%). A paired bootstrap gives a 95% CI for the NDCG gain of [+0.0007, +0.0035]; the hybrid wins in 99.9% of resamples.
- It recommends **37 times more of the catalogue** than popularity, and cuts average recommendation popularity by 34%.
- Rating prediction: Funk-SVD test RMSE **0.542** / MAE **0.336**, against 0.555 / 0.347 for the user-mean baseline.

---

## Repository structure

```
DSA4060XA-Recommender-Project/
├── README.md
├── requirements.txt
├── PROJECT_REPORT.pdf            <- final report (8-12 pages)
├── data/
│   ├── raw/                      <- put the Kaggle files here (not in the repo: 600 MB)
│   └── cleaned/                  <- created by notebook 02 (included)
├── notebooks/
│   ├── 01_data_understanding.ipynb   problem, dataset, size/missing/duplicates, rating distribution
│   ├── 02_eda.ipynb                  cleaning, EDA, sparsity, long tail, time-based split
│   ├── 03_baseline.ipynb             popularity recommender
│   ├── 04_personalized_model.ipynb   content-based filtering (TF-IDF + cosine)
│   ├── 05_advanced_model.ipynb       Funk-SVD, PureSVD, hybrid, tuning on validation
│   └── 06_evaluation.ipynb           final test comparison, bootstrap, responsible-rec checks
├── src/
│   └── recommender.py            all models, metrics and helpers (imported by the notebooks)
├── app/
│   └── app.py                    Streamlit prototype
├── images/                       every chart used in the notebooks/report
└── results/                      best_params.json, test_results.csv, bootstrap, example recs
```

---

## How to reproduce

**1. Set up Python (3.10+ recommended)**
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
> On Windows, `scikit-surprise` may need *Microsoft C++ Build Tools*. Alternatively use `conda install -c conda-forge scikit-surprise`.

**2. Get the data**
Download **Food.com Recipes and Interactions** from Kaggle:
https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions
Put `RAW_recipes.csv` and `RAW_interactions.csv` in `data/raw/`.
*(You can skip this step if you only want to run notebooks 03-06 or the app, because `data/cleaned/` is included.)*

**3. Run the notebooks in order (from the `notebooks/` folder)**
```bash
cd notebooks
jupyter notebook
```
Run 01 -> 06 top to bottom. Total run time is about 4 minutes on a laptop. Results are deterministic (`random_state = 42`).

**4. Launch the prototype (from the project root)**
```bash
streamlit run app/app.py
```
The first load trains the models (about 20 s). The app has:
- **Existing user** - pick a user and a model, see their history, taste profile and Top-N with a reason for each recipe
- **New user (cold start)** - pick ingredients and styles you like and get recommendations straight away
- **Sidebar filters** - exclude ingredients (allergies), require diet tags (vegetarian, vegan...), set a max cooking time
- **Model results** - the test comparison table

---

## Method in one paragraph
Ratings with 0 stars (reviews without a score) were removed. A 10-core filter kept users and recipes with at least 10 ratings. Each user's ratings were split **by time** into train (70%), validation (10%) and test (20%). Models: (1) **popularity** - most-liked recipes; (2) **content-based** - TF-IDF vectors of ingredients and tags, with a user profile = sum of rated recipes weighted by (rating - 3), ranked by cosine similarity; (3) **Funk-SVD** (`surprise`) for star prediction; (4) **PureSVD** - truncated SVD of the 0/1 "who rated what" matrix, for ranking; (5) a **hybrid** of PureSVD and content scores (min-max scaled, alpha tuned on validation). Evaluation uses Precision, Recall, NDCG and Hit Rate @10 (relevant = rating >= 4 in the test period), plus coverage, novelty, intra-list diversity and average recommendation popularity, plus MAE/RMSE.

---

## Future work
- Ingredient names were not standardised (e.g. "garlic clove" vs "garlic cloves" are separate TF-IDF features). The dataset's ingr_map.pkl could be used to merge such synonyms and may improve the content-based model.

---

## Acknowledgements and references
- **Dataset:** Shuyang Li, *Food.com Recipes and Interactions*, Kaggle (2019). Collected for: B. P. Majumder, S. Li, J. Ni, J. McAuley, *Generating Personalized Recipes from Historical User Preferences*, EMNLP 2019.
- **Funk-SVD:** N. Hug, *Surprise: A Python library for recommender systems*, JOSS 2020 (`scikit-surprise`).
- **PureSVD:** P. Cremonesi, Y. Koren, R. Turrin, *Performance of Recommender Algorithms on Top-N Recommendation Tasks*, RecSys 2010.
- **Matrix factorization:** Y. Koren, R. Bell, C. Volinsky, *Matrix Factorization Techniques for Recommender Systems*, IEEE Computer 2009.
- Libraries: pandas, NumPy, SciPy, scikit-learn, matplotlib, Streamlit.
- AI assistance (Claude, Anthropic) was used to help structure code and documentation. All design choices, results and interpretations were reviewed and can be explained by the author.
