# MealMatch: Meal & Recipe Recommender

I built MealMatch for my individual Recommender Systems project (Option 21: Meal / Recipe Recommender) at USIU-Africa, BSc Data Science and Analytics. It recommends 10 Food.com recipes a user has not tried yet and is likely to enjoy, based on their past ratings and each recipe's ingredients and tags, and then lets them turn those recommendations into an actual meal plan and shopping list.

**Author:** Ilham Mohamed, 670152 · **Course:** DSA 4060XA, Option 21

---

## 1. The problem I solved and why it matters

Home cooks on a recipe site like Food.com face hundreds of thousands of recipes, and most people never find the handful that would actually suit their taste. I wanted to answer one concrete question: **given what a user has rated before, which 10 recipes that they have not tried yet are they most likely to enjoy?** This matters for two reasons I kept coming back to while working on this. First, it is the right level of difficulty for the models I was asked to build: a baseline, a personalized content model, and an advanced matrix-factorization model, each one addressing a real weakness of the one before it. Second, a working recommender is only half of what a home cook actually needs - knowing *that* you'll like a recipe doesn't tell you what to cook on Tuesday or what to buy at the shop, which is why I built the Meal plan page on top of it.

---

## 2. Screenshots of the app

*(Images are plain embedded pictures below, not links.)*

![Research - Overview](images/app/01_research_overview.png)

#### Research - Overview
I built this page as my project report inside the app. It opens with the four headline numbers - ratings, users, recipes and how empty the rating matrix is - right under the project's goal and a table of the key terms I use throughout. A contents list on the left lets me jump to any of the other nine sections, from data preparation to limitations.

![Research - Evaluation](images/app/02_research_evaluation.png)

#### Research - Evaluation
This is where I compare all five models on the test set. The hybrid row is highlighted because it is my final model, and the table covers both ranking metrics (precision, recall, NDCG, hit rate) and "beyond-accuracy" ones like coverage, novelty and diversity. Underneath it there's a second table comparing rating-prediction error, which the viewer can see continues further down the page.

![Profile - existing user](images/app/03_profile_existing.png)

#### Profile - Existing user
Here I pick a real Food.com user to see what the system knows about them. The viewer can see their "Existing user" card selected, the chosen user's rating count, and a list of their most recently rated recipes with the star rating they gave each one; scrolling down from here reveals their taste profile of top ingredients and tags.

![Profile - new user](images/app/04_profile_new_user.png)

#### Profile - New user
This page handles cold start. A new user with no ratings picks ingredients and styles they like - here chicken, garlic and lemon, and the "healthy" tag - and gets a first taste of recommendations straight away in the preview cards at the bottom, each one explaining which of the picks it matches.

![For you](images/app/05_for_you.png)

#### For you
This is the heart of the recommender: ten recipes the user hasn't tried, each with a "Because you liked..." reason tying it back to something in their history. Filters for allergies, diets and cooking time are in the sidebar, along with a choice of which model to use and how many recipes to show.

![Recipe page](images/app/06_recipe_page.png)

#### Recipe page
Every recommendation opens into a full recipe page. The viewer can see the ingredient checklist and a nutrition-per-serving table side by side, with the numbered cooking method starting right underneath; scrolling further down shows similar recipes the user might also like.

![Meal plan - a week](images/app/07_meal_plan_week.png)

#### Meal plan (week)
I added this so MealMatch recommends whole meals, not just single recipes. It plans breakfast, lunch and dinner from the user's own recommendations, one day at a time, and each meal card opens its recipe or swaps in another option with a single click.

![Shopping list](images/app/08_shopping_list.png)

#### Shopping list
The shopping list collects every ingredient in the plan into one list, so the user can shop for the whole week at once. This shot is scrolled down to the last two days of the plan, where the "Shopping list" button reveals the combined, de-duplicated list in a box the user can select and copy.

![Explore recipes - search](images/app/09_explore_search.png)

#### Explore recipes
Here anyone can search the catalogue, for example "lasagna", and open any recipe. The sidebar filters still apply to the search, and each result card shows the same cooking time, ingredient count and nutrition summary as everywhere else in the app.

![Saved recipes](images/app/10_saved.png)

#### Saved
Recipes the user hearts are kept here so they can come back to them. The viewer can see two recipes saved from earlier in this walkthrough, each with a button to remove it or open the full recipe again.

---

## 3. The dataset

I used **Food.com Recipes and Interactions**, published by Shuyang Li on Kaggle in 2019: `kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions`. It was collected for the paper *Generating Personalized Recipes from Historical User Preferences* (Majumder et al., EMNLP 2019).

I used exactly two files from it:
- **`RAW_interactions.csv`** - `user_id`, `recipe_id`, `date`, `rating` (0-5) and a free-text `review`. 1,132,367 rows.
- **`RAW_recipes.csv`** - `name`, `id`, `minutes`, `contributor_id`, `submitted`, `tags`, `nutrition` (a 7-number list: calories, then total fat, sugar, sodium, protein, saturated fat and carbohydrates each as % of Daily Value), `n_steps`, `steps`, `description`, `ingredients`, `n_ingredients`. 231,637 rows.

**Why I did not use the pre-processed files.** The Kaggle download also ships `PP_*` files and an `interactions_train/validation/test` split that the original paper's authors built for their own model. I deliberately did not use any of them, so that every cleaning decision and every train/validation/test split in this project is my own and I can explain all of it - rather than inheriting someone else's choices without knowing why they made them.

---

## 4. How I cleaned the data

| Step | What | Rows remaining |
|---|---|---|
| 0 | Raw interactions | 1,132,367 |
| 1 | Remove rating = 0 (a 0 means "review written, no stars given" on Food.com - not a preference signal) | 1,071,520 |
| 2 | Drop duplicate (user, recipe) pairs, keep the latest | 1,071,520 (there were none) |
| 3 | Keep only recipes that exist in `RAW_recipes.csv` | 1,071,520 (no change) |
| 4 | **k-core filter**: keep only users and recipes with at least k ratings each, repeated until stable | 298,969 (k = 10) |

I chose k = 10 by comparing it directly against the alternatives:

| k | Interactions | Users | Recipes | Sparsity |
|---|---|---|---|---|
| 5 | 535,047 | 17,034 | 40,027 | 99.9215% |
| **10** | **298,969** | **7,196** | **12,474** | **99.6669%** |
| 15 | 179,654 | 3,807 | 5,433 | 99.1314% |
| 20 | 102,720 | 2,086 | 2,503 | 98.0327% |

k = 5 keeps many users with a very short history (as few as 3-4 training ratings once I split off validation and test). k = 15 and k = 20 throw away most of the data I would otherwise have to learn from. I picked k = 10 as the balance: about 300k interactions - still roughly 30 times the brief's minimum of 10,000 - while leaving every kept user and recipe with a workable amount of history.

After cleaning I kept 26.4% of the raw interactions, across 7,196 users and 12,474 recipes, with 99.67% of the user x recipe table still empty (**sparsity**: the share of possible user-recipe pairs that were never actually rated).

---

## 5. What I found in the data (EDA)

![Rating distribution](images/02_rating_distribution_clean.png)
Ratings after cleaning are heavily skewed towards the top: the mean rating is 4.74, and 95.5% of ratings are 4 or 5 stars. This told me that "liked" (rating >= 4) is the *normal* outcome, not a special case, so the real modelling question is not "will this user rate the recipe highly" but "which specific recipes will this user choose to try next".

![User activity](images/02_user_activity.png)
Users are very unequal even after the k-core filter: the median user has 20 ratings, the most active single user has 1,660, and the top 1% of users made 13.3% of all ratings. A model that mostly learns from whoever rates the most will end up shaped by this small group of heavy users.

![Long tail](images/02_long_tail.png)
Recipe popularity has a strong long tail: the top 20% most-rated recipes receive 51% of all ratings. This is exactly why a popularity baseline is a strong *accuracy* baseline on this data, and also why it is so narrow - most of the catalogue barely gets seen.

![Popularity vs rating](images/02_popularity_vs_rating.png)
Popularity does not mean quality: the correlation between how many ratings a recipe has and its average rating is -0.008, essentially zero. Popular recipes are not rated any better than obscure ones - they are simply cooked more often.

![Top ingredients and tags](images/02_top_ingredients_tags.png)
There are 4,963 distinct ingredients and 445 informative tags (after removing generic ones like `course` or `60-minutes-or-less` that say nothing about taste), with a median of 8 ingredients and 35 minutes of cooking time per recipe - a rich amount of text to build a content-based model from.

![Cleaning funnel](images/02_cleaning_funnel.png)
The cleaning funnel makes it visually obvious that almost all of the shrinkage from 1.07M to 299k rows comes from the k-core filter, not from removing 0-star ratings.

---

## 6. How I split the data and why

For **each user** I sorted their ratings by date and cut them into three pieces: the oldest ~70% became **train**, the next ~10% became **validation** (used to choose settings like the number of latent factors or the hybrid blend weight), and the newest ~20% became **test** (used exactly once, for the final comparison).

**Why by time and not at random?** I considered a random split, which is more common in tutorials, but rejected it: a real recommender only ever knows a user's past when it makes a recommendation, and a random split would let a model "see into the future" by training on some of a user's later ratings. A time-based, per-user split mimics how the system would actually be used, and it also guarantees every test user already has history in training, so I am not accidentally testing user cold start in this split (I test that separately and on purpose in the app and notebook 06).

| Part | Rows | Share | Users | Recipes | Share liked (>=4) |
|---|---|---|---|---|---|
| Train | 209,471 | 70.1% | 7,196 | 12,457 | 95.4% |
| Validation | 29,794 | 10.0% | 7,196 | 9,956 | 96.0% |
| Test | 59,704 | 20.0% | 7,196 | 11,493 | 95.8% |

**Checks I ran on the split:** every test rating for a user is confirmed to fall on or after that same user's last training rating; no (user, recipe) pair appears in more than one of the three parts; and only 17 test recipes (0.1%) are unseen in training, so item cold start barely affects the evaluation.

---

## 7. The five models

**1. Popularity (baseline).** Recommends whichever recipes the most training users *liked* (rated 4 or 5), the same list for everyone minus recipes they have already rated. I counted *likes* rather than average rating because an average from only 10 ratings is noisy and almost every recipe averages above 4.4 anyway, so it barely distinguishes recipes; counting likes captures both how many people cooked a recipe and whether they were satisfied.

**2. Content-based filtering (personalized model).** Every recipe becomes a **TF-IDF** vector of its ingredients and tags (TF-IDF weights a token highly if it is distinctive - rare across recipes - and low if it is common, like "salt"). Each user gets a taste profile: $\text{profile}_u = \text{normalise}\big(\sum_{i \in \text{rated}(u)} (r_{ui}-3)\cdot\mathbf{x}_i\big)$, so a 5-star rating contributes +2 and a 1-star rating contributes -2 - a disliked recipe actively pushes the profile *away* from its ingredients, not just withholds a positive push. Recipes are then ranked by **cosine similarity** (the angle between two vectors, regardless of their length) to the profile.

**3. Funk-SVD (rating prediction).** A **matrix factorization** model (`surprise.SVD`) that predicts $\hat r_{ui} = \mu + b_u + b_i + \mathbf{p}_u \cdot \mathbf{q}_i$ - a global mean, a user bias, a recipe bias, and the dot product of two learned "taste" vectors (**SVD** here is used loosely for this gradient-descent factorization, not the exact linear-algebra decomposition). I tuned it on validation over `n_factors` in {10, 50, 100} and `reg_all` in {0.02, 0.05, 0.1}, and chose **10 factors with reg_all = 0.1** (the smallest, most regularised setting), because with ratings this concentrated near 4-5 stars there was little extra structure for more factors to learn.

**4. PureSVD (ranking).** Instead of factorising star values, PureSVD factorises the simpler 0/1 matrix of *whether* a user rated a recipe, keeping only its top-k singular vectors: $A \approx U_k\Sigma_k V_k^T$, $\text{score}(u) = \mathbf{a}_u V_k V_k^T$. I chose **k = 15** because it had the best validation NDCG@10 among k in {5, 10, 15, 25, 50, 100} - smaller k captures only broad popular themes (high accuracy, low coverage), larger k models niche patterns too noisy for a 99.7%-empty matrix (lower accuracy, higher coverage).

**5. Hybrid (final model).** $\text{score} = \alpha \cdot \text{minmax}(\text{PureSVD}) + (1-\alpha)\cdot\text{minmax}(\text{content})$, scaled 0-1 per user so neither score dominates just because its numbers are bigger. I chose **alpha = 0.7** because it was the single highest point on the validation NDCG@10 curve as I swept alpha from 1.0 to 0.0 - it already buys a meaningful jump in coverage over PureSVD alone before accuracy starts to fall at lower alpha.

**Why Funk-SVD ranks badly despite predicting stars well:** nearly every real rating is 4-5 stars, so Funk-SVD's predicted ratings end up squeezed into a narrow band (for one example user, 3.58 to 4.56 across the *entire* catalogue). Within that narrow band, the top of the ranking gets decided by small, noisy per-recipe bias terms that are largest for obscure recipes with a handful of perfect ratings by chance. More fundamentally, star ratings only describe recipes a user *already chose to cook* - they say nothing about which recipes, out of everything they haven't tried, the user would choose *next*. This matches a known finding in the literature (Cremonesi, Koren & Turrin, 2010): models tuned to minimise rating-prediction error are not necessarily good Top-N rankers.

---

## 8. How I evaluated them

- **Precision@10** - of the 10 recipes shown, the share the user actually went on to like.
- **Recall@10** - of everything the user liked in the hidden period, the share that made it into the Top-10.
- **NDCG@10** (Normalized Discounted Cumulative Gain) - like precision, but a hit counts for more near the top of the list than near the bottom.
- **Hit Rate@10** - the share of users with at least one correct recipe in their Top-10.
- **Coverage** - the share of the whole catalogue that gets recommended to *anyone*.
- **Novelty** - how un-obvious the recommendations are (-log2 of the share of users who rated the recipe); higher means less popular, more surprising.
- **Diversity (ILD, intra-list diversity)** - how different the 10 recipes inside *one* person's list are from each other, via ingredient/tag similarity.
- **ARP (average recommendation popularity)** - the average training-rating count of the recommended recipes; lower means less popularity bias.
- **MAE / RMSE** - for Funk-SVD only, the average and root-mean-square error between predicted and actual star ratings.

---

## 9. Results

Final test-set comparison (`results/test_results.csv`, 7,175 of 7,196 users had at least one liked recipe in the test period and could be scored):

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage | Novelty | Diversity (ILD) | Avg popularity (ARP) |
|---|---|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.0133 | 0.0240 | 0.0204 | 11.9% | 0.4% | 3.97 | 0.93 | 466 |
| Content-based | 0.0027 | 0.0042 | 0.0039 | 2.5% | 39.7% | 8.59 | 0.70 | 29 |
| Funk-SVD | 0.0009 | 0.0012 | 0.0013 | 0.9% | 0.6% | 8.03 | 0.96 | 35 |
| PureSVD (k=15) | 0.0137 | 0.0251 | 0.0222 | 12.3% | 3.7% | 4.53 | 0.93 | 348 |
| **Hybrid (alpha=0.7)** | **0.0139** | **0.0254** | **0.0225** | **12.4%** | 13.6% | 4.92 | 0.88 | 306 |

Rating prediction (`results/test_rating_errors.csv`, lower is better):

| Predictor | MAE | RMSE |
|---|---|---|
| Global mean | 0.4105 | 0.5866 |
| User mean | 0.3467 | 0.5553 |
| Recipe mean | 0.3725 | 0.5841 |
| **Funk-SVD** | **0.3364** | **0.5424** |

**The bootstrap result.** Because the accuracy gaps above are small, I checked them with a paired **bootstrap**: a way of estimating how much a result would vary by chance, by resampling the same 7,175 scored users with replacement 1,000 times and recomputing each model's NDCG@10 advantage over popularity every time (`results/bootstrap_ndcg.csv`). The hybrid's mean NDCG@10 advantage over popularity is +0.00208, with a 95% confidence interval of **[+0.00065, +0.00351]** - a range that does not include zero - and it wins in **99.9%** of the 1,000 resamples. PureSVD shows the same pattern, slightly more weakly (+0.00174, CI [+0.00039, +0.00305], wins 99.6%). Content-based and Funk-SVD are reliably *worse* than popularity (their intervals sit entirely below zero). This tells me the hybrid's improvement is small but statistically real, not an artefact of how the test set happened to be sampled.

**Results by user activity** (NDCG@10, test users split into three equal-sized groups by training-rating count):

| Group | Popularity | Content-based | Funk-SVD | PureSVD | Hybrid |
|---|---|---|---|---|---|
| Light (fewest ratings) | 0.0163 | 0.0028 | 0.0005 | 0.0172 | 0.0182 |
| Medium | 0.0185 | 0.0035 | 0.0011 | 0.0219 | 0.0215 |
| Heavy | 0.0269 | 0.0055 | 0.0023 | 0.0279 | 0.0282 |

The hybrid matches or beats popularity in every activity group, not just for the heaviest users, which told me its advantage is not simply an artefact of a handful of very active users.

---

## 10. The key insight: predicting stars well is not the same as ranking well

Funk-SVD has the best rating-prediction RMSE (0.542) of any model that predicts stars, yet by far the worst ranking score (NDCG@10 = 0.0013) of all five models - about 12 times worse than the popularity baseline. With 95.5% of ratings being 4 or 5 stars, predicting the *right* star barely distinguishes recipes a user will actually choose. PureSVD fixes this by modelling *which* recipes users choose to rate (a 0/1 signal) rather than *what rating* they would give - which is what ranking actually needs. This single finding is the reason this project ends up with two separate "winning" models for two separate jobs, rather than one model that does everything.

---

## 11. Responsible recommendation

- **Popularity bias.** The hybrid cuts average recommendation popularity (ARP) by 34% versus the popularity baseline (466 -> 306), spreading exposure across far more of the catalogue. It does not eliminate the bias, though: 96.8% of the hybrid's test-set recommendations still come from the globally most-rated 20% of recipes, against 100.0% for popularity, 99.7% for PureSVD alone, and only 33.9% for content-based.
- **Allergies & diet filters.** Excluding ingredients containing "nut" still leaves 84.6% of recipes (10,552) available - a generous margin, since the substring match also removes safe words like "nutmeg", a safe-fail direction. Diet-tag filters are stricter: vegetarian leaves 17.3% (2,158 recipes), vegan only 4.6% (573), simply because far fewer recipes carry those author-applied tags. Ingredient-text filters are a safety net, not a guarantee - a hidden allergen inside a named sauce or stock may not appear in the listed ingredients, and the app's sidebar says so.
- **Cold start.** A brand-new user has no ratings, so the collaborative half of the hybrid (PureSVD) cannot rank for them. The app falls back to a content profile built from a few ingredients and tags the user picks, blended with popularity.
- **Explainability & privacy.** Every recommendation ships with a plain-language reason ("Because you liked...") built from shared ingredients and tags. The whole project only ever uses an internal numeric user ID and star ratings - no names, free text or external data.

---

## 12. The MealMatch app

I built the app in Streamlit (`app/app.py`), reading only from `results/` and `images/` for the Research page - it never recomputes a model result, so the report always matches the four locked files in `results/`.

- **Research** - the whole evaluation story as 10 sections: overview & data, preparation, exploratory analysis, the five models, the key insight, the final evaluation, a live user lookup, responsible recommendation, limitations, and sources. I navigate it with Previous/Next or by jumping straight to a section from the contents list.
- **Profile** - pick "Existing user" to see a demo Food.com user's rating history and taste profile, or "I'm new here" to pick a few ingredients and styles instead. Either way there is a 3-recipe preview before committing to a full list.
- **For you** - the Top-10 (or fewer, via the sidebar) for the current profile, each with a reason, filterable by excluded ingredients, diet tags and maximum cooking time.
- **Meal plan** - a rule-based layer on top of the same rankings: pick 1 day or 7 days, toggle a Dessert slot, and I fill Breakfast/Lunch/Dinner/Dessert with the highest-ranked recipe that still matches each slot's tag, skipping recipes already used in the plan and trying not to repeat the same main protein (chicken, beef, pork, fish/seafood) twice in a day. Each day shows its total calories and cooking time, each meal can be swapped for the next-best match, and a shopping-list button collects every ingredient in the plan, de-duplicated and sorted, into a copy-friendly box. This page does not retrain or change any of the five evaluated models - it only reorders and filters their existing output for a specific use case, which I also say on the Research page itself.
- **The full recipe page** - opened by "View" on any card, anywhere: a header with an emoji, the recipe's name and description and a few pill badges, an ingredients checklist, a numbered method, a "Nutrition per serving" table (calories in kcal, the other six nutrients as % of Daily Value), the "Because you liked..." reason when I arrived from a recommendation, a Save button, and five similar recipes by the same TF-IDF cosine similarity used in the content model.
- **Explore recipes** - search and filter the whole catalogue directly, sorted by popularity.
- **Saved** - every recipe saved with the heart button, from anywhere in the app.

---

## 13. Repository structure

```
DSA4060XA-Recommender-Project/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                      the two Kaggle files (not in the repo, ~600 MB - see data/raw/README.md)
│   └── cleaned/                  created by notebook 02 and scripts/make_recipe_details.py (included)
├── notebooks/
│   ├── 01_data_understanding.ipynb   problem, dataset, size/missing/duplicates, rating distribution
│   ├── 02_eda.ipynb                  cleaning, EDA, sparsity, long tail, time-based split
│   ├── 03_baseline.ipynb             popularity recommender
│   ├── 04_personalized_model.ipynb   content-based filtering (TF-IDF + cosine)
│   ├── 05_advanced_model.ipynb       Funk-SVD, PureSVD, hybrid, tuning on validation
│   └── 06_evaluation.ipynb           final test comparison, bootstrap, responsible-rec checks
├── src/
│   └── recommender.py             all models, metrics and helpers (imported by the notebooks and the app)
├── scripts/
│   └── make_recipe_details.py     builds data/cleaned/recipe_details.csv (steps/description for display)
├── app/
│   └── app.py                     the MealMatch Streamlit app
├── tests/
│   └── test_app.py                headless smoke tests for every page and flow in the app
├── images/                        every chart used in the notebooks/Research page
│   └── app/                       the 10 app screenshots embedded above
└── results/                       best_params.json, test_results.csv, test_rating_errors.csv, bootstrap_ndcg.csv
```

---

## 14. How to reproduce (Windows, using `py`)

**1. Set up Python and a virtual environment**
```
py -m venv venv
venv\Scripts\activate
py -m pip install -r requirements.txt
```
On Windows, `scikit-surprise` may need *Microsoft C++ Build Tools*, or install it with `conda install -c conda-forge scikit-surprise` instead.

**2. Get the raw data (only needed to re-run notebooks 01-02)**
Download **Food.com Recipes and Interactions** from Kaggle - `kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions` - and place `RAW_recipes.csv` and `RAW_interactions.csv` in `data/raw/`. `data/cleaned/` is already included in the repository, so notebooks 03-06, the app and the tests all work without this step.

**3. Run the notebooks in order, from the `notebooks/` folder**
```
cd notebooks
py -m jupyter nbconvert --to notebook --execute --inplace 01_data_understanding.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 02_eda.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 03_baseline.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 04_personalized_model.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 05_advanced_model.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 06_evaluation.ipynb
```
Results are deterministic (`random_state = 42`); this reproduces every number in `results/`.

**4. Build the display-only recipe details file (from the project root)**
```
py scripts\make_recipe_details.py
```
This writes `data/cleaned/recipe_details.csv` (step text and a cleaned description for the app's full recipe page). The app still works without it, showing "Cooking steps not available".

**5. Run the app (from the project root)**
```
py -m streamlit run app/app.py
```
The first load trains the models (about 20 seconds).

**6. Run the tests (from the project root)**
```
py -m pytest tests/test_app.py -v
```

---

## 15. Limitations and what I would do next

**Limitations**
- Offline test only - I have no live user feedback on these exact recommendations yet.
- Selection bias - I only observe recipes users chose to rate, never the ones they considered and skipped.
- Heavy filtering - the 10-core filter and the allergy/diet filters both shrink the usable catalogue a lot.
- Positive rating skew - almost all ratings are 4-5 stars, which compresses what "relevant" means.
- Old, North American data - Food.com skews toward a specific cuisine, era and audience.
- The calorie figure on the full recipe page is Food.com's own per-serving value, not a %DV figure like the other six nutrients, since the raw dataset only gives calories in kcal.

**What I would do next**
- A diversity re-ranker on top of the hybrid score, to reduce redundancy within one list.
- Time-weighted tastes, so recent ratings matter more than old ones.
- Ingredient synonym merging (e.g. via the dataset's `ingr_map.pkl`) to sharpen the content features - right now "garlic clove" and "garlic cloves" are separate TF-IDF tokens.
- Local Kenyan recipes, so the catalogue better reflects this audience.
- A live A/B test, since offline ranking metrics are only a proxy for real user satisfaction.

---

## 16. References and acknowledgements

- **Dataset:** Shuyang Li, *Food.com Recipes and Interactions*, Kaggle (2019). Collected for: B. P. Majumder, S. Li, J. Ni, J. McAuley, *Generating Personalized Recipes from Historical User Preferences*, EMNLP 2019.
- **Funk-SVD:** N. Hug, *Surprise: A Python library for recommender systems*, JOSS 2020 (`scikit-surprise`).
- **PureSVD:** P. Cremonesi, Y. Koren, R. Turrin, *Performance of Recommender Algorithms on Top-N Recommendation Tasks*, RecSys 2010.
- **Matrix factorization:** Y. Koren, R. Bell, C. Volinsky, *Matrix Factorization Techniques for Recommender Systems*, IEEE Computer 2009.
- Libraries: pandas, NumPy, SciPy, scikit-learn, matplotlib, Streamlit, Playwright, pytest.
- I used AI assistance (Claude, Anthropic) for code and documentation support throughout this project. I reviewed everything it helped produce myself, and I can explain every design choice, result and interpretation in this repository.
