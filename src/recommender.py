"""
recommender.py
==============
All reusable code for the DSA 4060XA Meal / Recipe Recommender project.

The notebooks import from this file so that every step (cleaning, splitting,
models, metrics) is written once and used the same way everywhere.

Contents
--------
1. Data loading and cleaning
2. Train / validation / test split (per-user, by time)
3. Recipe text features (ingredients + tags -> TF-IDF)
4. Models
     - PopularityRecommender   (baseline)
     - ContentBasedRecommender (personalized model)
     - SVDRecommender          (advanced model: matrix factorization)
     - HybridRecommender       (SVD + content blend)
5. Evaluation metrics
     - Precision@K, Recall@K, NDCG@K, Hit Rate@K   (ranking)
     - Coverage, Novelty, Diversity, Popularity bias (beyond accuracy)
     - MAE, RMSE                                     (rating prediction)
"""

import ast
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

RANDOM_STATE = 42
LIKE_THRESHOLD = 4          # a rating of 4 or 5 counts as "the user liked it"

# Tags that appear on almost every recipe and say nothing about taste.
GENERIC_TAGS = {
    "time-to-make", "course", "main-ingredient", "preparation", "occasion",
    "cuisine", "dietary", "equipment", "number-of-servings", "taste-mood",
    "main-dish", "easy", "low-in-something", "inexpensive", "3-steps-or-less",
    "4-hours-or-less", "60-minutes-or-less", "30-minutes-or-less",
    "15-minutes-or-less", "1-day-or-more",
}


# ---------------------------------------------------------------------------
# 1. Data loading and cleaning
# ---------------------------------------------------------------------------
def load_raw(raw_dir="../data/raw"):
    """Read the two original Food.com files."""
    interactions = pd.read_csv(f"{raw_dir}/RAW_interactions.csv")
    recipes = pd.read_csv(f"{raw_dir}/RAW_recipes.csv")
    return interactions, recipes


def parse_list(text):
    """Food.com stores lists as text, e.g. "['salt', 'butter']". Turn it into a real list."""
    if isinstance(text, list):
        return text
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []


def k_core_filter(df, min_user=10, min_item=10, max_rounds=20):
    """
    Keep only users with >= min_user ratings AND recipes with >= min_item ratings.
    Removing users can push a recipe below the limit (and the other way round),
    so we repeat until nothing changes.
    """
    for _ in range(max_rounds):
        before = len(df)
        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].map(user_counts) >= min_user]
        item_counts = df["recipe_id"].value_counts()
        df = df[df["recipe_id"].map(item_counts) >= min_item]
        if len(df) == before:
            break
    return df


def clean_data(interactions, recipes, min_user=10, min_item=10):
    """
    Cleaning steps (each one is explained in the report):
      1. Drop rows with rating 0 - on Food.com a 0 means "review written, no stars given".
      2. Drop exact duplicate (user, recipe) pairs, keeping the latest one.
      3. Keep only recipes that exist in the recipe metadata file.
      4. Apply the k-core filter (>= 10 ratings per user and per recipe).
      5. Parse ingredients / tags / nutrition from text to lists.
    Returns the cleaned interactions, cleaned recipes and a log of row counts.
    """
    log = {"raw_interactions": len(interactions)}

    df = interactions.copy()
    df["date"] = pd.to_datetime(df["date"])

    df = df[df["rating"] > 0]
    log["after_drop_rating_0"] = len(df)

    df = df.sort_values("date").drop_duplicates(["user_id", "recipe_id"], keep="last")
    log["after_drop_duplicates"] = len(df)

    df = df[df["recipe_id"].isin(recipes["id"])]
    log["after_match_metadata"] = len(df)

    df = k_core_filter(df, min_user, min_item)
    log["after_k_core"] = len(df)

    df = df[["user_id", "recipe_id", "date", "rating"]].reset_index(drop=True)

    rec = recipes[recipes["id"].isin(df["recipe_id"].unique())].copy()
    rec = rec.rename(columns={"id": "recipe_id"})
    rec["ingredients"] = rec["ingredients"].apply(parse_list)
    rec["tags"] = rec["tags"].apply(parse_list)
    nutrition = rec["nutrition"].apply(parse_list)
    nut_cols = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
                "protein_pdv", "sat_fat_pdv", "carbs_pdv"]
    rec[nut_cols] = pd.DataFrame(nutrition.tolist(), index=rec.index)
    rec["name"] = rec["name"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    rec["description"] = rec["description"].fillna("")
    rec = rec[["recipe_id", "name", "minutes", "n_steps", "n_ingredients",
               "ingredients", "tags", "description"] + nut_cols].reset_index(drop=True)

    log["users"] = df["user_id"].nunique()
    log["recipes"] = df["recipe_id"].nunique()
    return df, rec, log


def sparsity(df):
    """Share of the user x item table that is empty."""
    n_u, n_i = df["user_id"].nunique(), df["recipe_id"].nunique()
    return 1 - len(df) / (n_u * n_i)


# ---------------------------------------------------------------------------
# 2. Train / validation / test split
# ---------------------------------------------------------------------------
def temporal_split(df, test_frac=0.2, val_frac=0.1):
    """
    For EACH user, sort their ratings by date:
        oldest 70%  -> train
        next   10%  -> validation  (used to tune settings)
        newest 20%  -> test        (used once, for the final comparison)
    This copies real life: we learn from a user's past and predict their future.
    Every user appears in all three parts, so there is no user cold start in testing.
    """
    df = df.sort_values(["user_id", "date", "recipe_id"]).copy()
    df["rank"] = df.groupby("user_id").cumcount()
    df["n"] = df.groupby("user_id")["recipe_id"].transform("size")
    n_test = np.maximum(1, np.round(df["n"] * test_frac)).astype(int)
    n_val = np.maximum(1, np.round(df["n"] * val_frac)).astype(int)
    is_test = df["rank"] >= df["n"] - n_test
    is_val = (~is_test) & (df["rank"] >= df["n"] - n_test - n_val)
    cols = ["user_id", "recipe_id", "date", "rating"]
    train = df.loc[~is_test & ~is_val, cols].reset_index(drop=True)
    val = df.loc[is_val, cols].reset_index(drop=True)
    test = df.loc[is_test, cols].reset_index(drop=True)
    return train, val, test


# ---------------------------------------------------------------------------
# 3. Recipe text features
# ---------------------------------------------------------------------------
def recipe_tokens(row):
    """
    Turn one recipe into a list of 'words' for TF-IDF.
    Multi-word ingredients become one token ("olive oil" -> "ing_olive_oil")
    so the model treats them as one thing. Tags get a "tag_" prefix.
    """
    ings = ["ing_" + i.strip().replace(" ", "_") for i in row["ingredients"]]
    tags = ["tag_" + t.strip() for t in row["tags"] if t.strip() and t not in GENERIC_TAGS]
    return ings + tags


def build_tfidf(recipes):
    """Return (TF-IDF matrix, vectorizer). Row order matches `recipes`."""
    docs = recipes.apply(recipe_tokens, axis=1)
    vec = TfidfVectorizer(analyzer=lambda x: x, min_df=2, sublinear_tf=True)
    X = vec.fit_transform(docs)          # rows are already L2-normalised
    return X, vec


def pretty_token(tok):
    return tok.split("_", 1)[1].replace("_", " ")


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
class BaseRecommender:
    """
    Shared code. Every model must define score_users(user_idx) which returns a
    (n_users_in_batch x n_items) array of scores. Higher = better.
    """
    name = "base"

    def _setup(self, train, item_ids):
        self.item_ids = np.asarray(item_ids)
        self.item_index = {r: i for i, r in enumerate(self.item_ids)}
        self.user_ids = np.sort(train["user_id"].unique())
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        rows = train["user_id"].map(self.user_index).values
        cols = train["recipe_id"].map(self.item_index).values
        # "seen" matrix: which recipes each user already rated (we never recommend these)
        self.seen = sparse.csr_matrix(
            (np.ones(len(train)), (rows, cols)),
            shape=(len(self.user_ids), len(self.item_ids)))
        self.train = train

    def score_users(self, user_idx):
        raise NotImplementedError

    def recommend(self, user_id, k=10, exclude_seen=True, allowed_mask=None):
        """Top-k recipe ids for one user."""
        u = self.user_index[user_id]
        s = self.score_users(np.array([u]))[0].astype(float)
        if exclude_seen:
            s[self.seen[u].indices] = -np.inf
        if allowed_mask is not None:
            s[~allowed_mask] = -np.inf
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        return self.item_ids[top], s[top]


class PopularityRecommender(BaseRecommender):
    """
    BASELINE. Score = how many training users LIKED the recipe (rating >= 4).
    Every user gets the same list (minus recipes they already rated).
    """
    name = "Popularity"

    def fit(self, train, item_ids):
        self._setup(train, item_ids)
        likes = train[train["rating"] >= LIKE_THRESHOLD]["recipe_id"].value_counts()
        self.pop_score = np.array([likes.get(r, 0) for r in self.item_ids], dtype=float)
        return self

    def score_users(self, user_idx):
        return np.tile(self.pop_score, (len(user_idx), 1))


class ContentBasedRecommender(BaseRecommender):
    """
    PERSONALIZED MODEL (content-based filtering).

    1. Each recipe = TF-IDF vector of its ingredients and tags.
    2. Each user = "taste profile" = weighted sum of the vectors of recipes they rated.
       Weight = rating - 3, so 5 stars -> +2, 4 -> +1, 3 -> 0, 2 -> -1, 1 -> -2.
       Liked recipes pull the profile towards their ingredients; disliked ones push away.
    3. Score of a recipe = cosine similarity between the user profile and the recipe.
    Users whose profile is empty (e.g. only 3-star ratings) fall back to popularity.
    """
    name = "Content-based"

    def __init__(self, neutral=3.0):
        self.neutral = neutral

    def fit(self, train, recipes, X=None, vectorizer=None):
        self._setup(train, recipes["recipe_id"].values)
        if X is None:
            X, vectorizer = build_tfidf(recipes)
        self.X, self.vec = X, vectorizer
        self.vocab = np.array(vectorizer.get_feature_names_out())
        w = train["rating"].values - self.neutral
        rows = train["user_id"].map(self.user_index).values
        cols = train["recipe_id"].map(self.item_index).values
        W = sparse.csr_matrix((w, (rows, cols)), shape=self.seen.shape)
        self.profiles = normalize(W @ self.X)                 # users x features
        self.empty = np.asarray(self.profiles.getnnz(axis=1) == 0)
        pop = PopularityRecommender().fit(train, self.item_ids).pop_score
        self.pop_fallback = pop / (pop.max() + 1e-9)
        return self

    def score_users(self, user_idx):
        S = (self.profiles[user_idx] @ self.X.T).toarray()
        empty = self.empty[user_idx]
        if empty.any():
            S[empty] = self.pop_fallback
        return S

    def profile_from_text(self, liked_ingredients=(), liked_tags=()):
        """COLD START: build a profile for a brand-new user from things they pick."""
        toks = ["ing_" + i.replace(" ", "_") for i in liked_ingredients] + \
               ["tag_" + t for t in liked_tags]
        idx = [self.vec.vocabulary_[t] for t in toks if t in self.vec.vocabulary_]
        p = np.zeros(self.X.shape[1])
        p[idx] = 1.0
        return p / (np.linalg.norm(p) + 1e-9)

    def explain(self, user_id, recipe_id, n=4):
        """Return the ingredients/tags that link this user's taste to this recipe."""
        u = self.user_index[user_id]
        i = self.item_index[recipe_id]
        contrib = self.profiles[u].multiply(self.X[i]).toarray().ravel()
        top = np.argsort(-contrib)[:n]
        return [pretty_token(self.vocab[t]) for t in top if contrib[t] > 0]


class SVDRecommender(BaseRecommender):
    """
    ADVANCED MODEL (matrix factorization, Funk-SVD from the `surprise` library).

    Predicted rating = global mean + user bias + recipe bias + (user vector . recipe vector)
    The vectors are 'latent factors' learned from the ratings only - the model finds
    hidden taste dimensions by itself. It also predicts star ratings, so we can
    measure MAE / RMSE.
    """
    name = "SVD"

    def __init__(self, n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02):
        self.params = dict(n_factors=n_factors, n_epochs=n_epochs,
                           lr_all=lr_all, reg_all=reg_all, random_state=RANDOM_STATE)

    def fit(self, train, item_ids):
        from surprise import SVD, Dataset, Reader
        self._setup(train, item_ids)
        data = Dataset.load_from_df(train[["user_id", "recipe_id", "rating"]],
                                    Reader(rating_scale=(1, 5)))
        self.trainset = data.build_full_trainset()
        self.algo = SVD(**self.params)
        self.algo.fit(self.trainset)
        ts, a = self.trainset, self.algo
        # Re-order the learned vectors so they line up with our user/item order.
        u_inner = np.array([ts.to_inner_uid(u) for u in self.user_ids])
        self.P = a.pu[u_inner]
        self.bu = a.bu[u_inner]
        n_f = a.qi.shape[1]
        self.Q = np.zeros((len(self.item_ids), n_f))
        self.bi = np.zeros(len(self.item_ids))
        for j, r in enumerate(self.item_ids):
            if ts.knows_item(r):
                k = ts.to_inner_iid(r)
                self.Q[j], self.bi[j] = a.qi[k], a.bi[k]
        self.mu = ts.global_mean
        return self

    def score_users(self, user_idx):
        return self.mu + self.bu[user_idx, None] + self.bi[None, :] + self.P[user_idx] @ self.Q.T

    def predict(self, user_id, recipe_id):
        return self.algo.predict(user_id, recipe_id).est


class PureSVDRecommender(BaseRecommender):
    """
    ADVANCED MODEL for RANKING (PureSVD, Cremonesi et al., 2010).

    Funk-SVD learns to predict star values. On Food.com almost every rating is
    4 or 5, so predicted stars are nearly identical and rank recipes poorly.
    PureSVD instead factorises the 0/1 matrix "did this user rate this recipe?":

        A  (users x recipes)  ~  U * S * V^T      (keep the top k factors)
        score(user) = a_user * V * V^T

    In words: project the user's history onto k hidden 'taste themes', then
    score every recipe by how strongly it belongs to those same themes.
    """
    name = "PureSVD"

    def __init__(self, k=10):
        self.k = k
        self.name = f"PureSVD (k={k})"

    def fit(self, train, item_ids):
        from scipy.sparse.linalg import svds
        self._setup(train, item_ids)
        U, s, Vt = svds(self.seen.astype(float), k=self.k, random_state=RANDOM_STATE)
        order = np.argsort(-s)
        self.singular_values = s[order]
        self.V = Vt[order].T                     # recipes x k
        return self

    def score_users(self, user_idx):
        return (self.seen[user_idx] @ self.V) @ self.V.T


class HybridRecommender(BaseRecommender):
    """
    HYBRID: final score = alpha * latent-factor score + (1 - alpha) * content score.
    Both scores are first rescaled to 0-1 for each user (min-max), so neither
    dominates just because its numbers are bigger. alpha is chosen on validation data.
    """
    name = "Hybrid"

    def __init__(self, svd_model, content_model, alpha=0.5):
        self.svd, self.cb, self.alpha = svd_model, content_model, alpha
        self.item_ids, self.item_index = svd_model.item_ids, svd_model.item_index
        self.user_ids, self.user_index = svd_model.user_ids, svd_model.user_index
        self.seen = svd_model.seen
        self.name = f"Hybrid (alpha={alpha})"

    @staticmethod
    def _minmax(S):
        lo = S.min(axis=1, keepdims=True)
        hi = S.max(axis=1, keepdims=True)
        return (S - lo) / (hi - lo + 1e-9)

    def score_users(self, user_idx):
        return (self.alpha * self._minmax(self.svd.score_users(user_idx))
                + (1 - self.alpha) * self._minmax(self.cb.score_users(user_idx)))


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------
def top_k_all_users(model, users, k=10, batch=512):
    """Top-k recipe indices for many users at once (seen recipes removed)."""
    out = {}
    for start in range(0, len(users), batch):
        ub = users[start:start + batch]
        uidx = np.array([model.user_index[u] for u in ub])
        S = model.score_users(uidx).astype(float)
        seen = model.seen[uidx]
        S[seen.nonzero()] = -np.inf
        top = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        for u, row in zip(ub, top):
            out[u] = row
    return out


def ranking_metrics(recs, relevant, k=10):
    """
    recs:     {user: array of recommended item indices (best first)}
    relevant: {user: set of item indices the user liked in the held-out data}
    Only users with at least one relevant item are scored.
    """
    P, R, N, H = [], [], [], []
    discounts = 1 / np.log2(np.arange(2, k + 2))
    for u, rel in relevant.items():
        if not rel or u not in recs:
            continue
        hits = np.array([i in rel for i in recs[u][:k]], dtype=float)
        P.append(hits.sum() / k)
        R.append(hits.sum() / len(rel))
        dcg = (hits * discounts).sum()
        idcg = discounts[:min(len(rel), k)].sum()
        N.append(dcg / idcg)
        H.append(float(hits.sum() > 0))
    return {f"Precision@{k}": np.mean(P), f"Recall@{k}": np.mean(R),
            f"NDCG@{k}": np.mean(N), f"HitRate@{k}": np.mean(H),
            "users_evaluated": len(P)}


def beyond_accuracy(recs, item_popularity, n_users_train, X, k=10):
    """
    Coverage  : share of the catalogue that appears in at least one user's list.
    Novelty   : average 'surprise' of recommended items = -log2(share of users who rated it).
                Higher = less obvious, less popular recipes.
    Diversity : intra-list diversity = average (1 - cosine similarity) between every pair
                of recipes in a user's list, using ingredient/tag vectors. Higher = more varied.
    ARP       : average recommendation popularity = mean number of training ratings of the
                recommended recipes. Lower = less popularity bias.
    """
    all_items = np.concatenate([r[:k] for r in recs.values()])
    coverage = len(np.unique(all_items)) / X.shape[0]
    p = np.clip(item_popularity / n_users_train, 1e-9, None)
    novelty = float(np.mean(-np.log2(p[all_items])))
    arp = float(np.mean(item_popularity[all_items]))
    ild = []
    for r in recs.values():
        V = X[r[:k]]
        sim = (V @ V.T).toarray()
        n = sim.shape[0]
        ild.append(1 - (sim.sum() - np.trace(sim)) / (n * (n - 1)))
    return {"Coverage": coverage, "Novelty": novelty,
            "Diversity (ILD)": float(np.mean(ild)), "Avg popularity (ARP)": arp}


def relevant_sets(heldout, item_index, like_threshold=LIKE_THRESHOLD):
    liked = heldout[heldout["rating"] >= like_threshold]
    return {u: set(item_index[r] for r in g["recipe_id"]) for u, g in liked.groupby("user_id")}


def evaluate_model(model, heldout, X, item_popularity, n_users_train, k=10):
    """Run all ranking + beyond-accuracy metrics for one model."""
    users = np.array(sorted(heldout["user_id"].unique()))
    recs = top_k_all_users(model, users, k)
    rel = relevant_sets(heldout, model.item_index)
    res = {"Model": model.name}
    res.update(ranking_metrics(recs, rel, k))
    res.update(beyond_accuracy(recs, item_popularity, n_users_train, X, k))
    return res, recs


def rating_errors(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": float(np.mean(np.abs(y_true - y_pred))),
            "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}


# ---------------------------------------------------------------------------
# 6. Helpers: saving/loading cleaned data, explanations, diet filters
# ---------------------------------------------------------------------------
def save_clean(df, rec, train, val, test, out_dir="../data/cleaned"):
    df.to_csv(f"{out_dir}/interactions_clean.csv", index=False)
    rec.to_csv(f"{out_dir}/recipes_clean.csv", index=False)
    train.to_csv(f"{out_dir}/train.csv", index=False)
    val.to_csv(f"{out_dir}/val.csv", index=False)
    test.to_csv(f"{out_dir}/test.csv", index=False)


def load_clean(in_dir="../data/cleaned"):
    """Load the cleaned files written by notebook 02."""
    read = lambda f: pd.read_csv(f"{in_dir}/{f}", parse_dates=["date"])
    rec = pd.read_csv(f"{in_dir}/recipes_clean.csv")
    rec["ingredients"] = rec["ingredients"].apply(parse_list)
    rec["tags"] = rec["tags"].apply(parse_list)
    rec["description"] = rec["description"].fillna("")
    return (read("interactions_clean.csv"), rec,
            read("train.csv"), read("val.csv"), read("test.csv"))


def item_popularity(train, item_ids):
    counts = train["recipe_id"].value_counts()
    return np.array([counts.get(r, 0) for r in item_ids], dtype=float)


def because_you_liked(cb_model, recipes, user_id, recipe_id, n_shared=3):
    """
    Plain-language reason for ANY model's recommendation:
    find the recipe this user liked (rating >= 4) that is most similar in
    ingredients/tags to the recommended one, and list what they share.
    """
    tr = cb_model.train
    liked = tr[(tr["user_id"] == user_id) & (tr["rating"] >= LIKE_THRESHOLD)]["recipe_id"].values
    if len(liked) == 0:
        return "Popular with other users."
    i = cb_model.item_index[recipe_id]
    li = np.array([cb_model.item_index[r] for r in liked])
    sims = (cb_model.X[li] @ cb_model.X[i].T).toarray().ravel()
    best = li[np.argmax(sims)]
    shared = cb_model.X[best].multiply(cb_model.X[i]).toarray().ravel()
    top = [pretty_token(cb_model.vocab[t]) for t in np.argsort(-shared)[:n_shared] if shared[t] > 0]
    name = recipes.loc[recipes["recipe_id"] == cb_model.item_ids[best], "name"].iloc[0]
    reason = f"Because you liked '{name}'"
    return reason + (f" (shares: {', '.join(top)})" if top else "")


def diet_mask(recipes, exclude_ingredients=(), require_tags=(), max_minutes=None):
    """
    HARD FILTER for preferences / allergies. Returns True for recipes that are allowed.
    exclude_ingredients uses substring match, so "nut" also removes "peanuts", "walnuts".
    """
    ok = np.ones(len(recipes), dtype=bool)
    excl = [e.lower().strip() for e in exclude_ingredients if e.strip()]
    if excl:
        ok &= ~recipes["ingredients"].apply(
            lambda ings: any(e in ing.lower() for ing in ings for e in excl)).values
    for t in require_tags:
        ok &= recipes["tags"].apply(lambda tags: t in tags).values
    if max_minutes:
        ok &= (recipes["minutes"] <= max_minutes).values
    return ok


# ---------------------------------------------------------------------------
# 7. Plot style (same look in every notebook)
# ---------------------------------------------------------------------------
MODEL_COLORS = {"Popularity": "#2a78d6", "Content-based": "#eb6834",
                "SVD": "#1baf7a", "PureSVD": "#eda100", "Hybrid": "#6250d6"}
MAIN_COLOR = "#2a78d6"


def set_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.figsize": (8, 4.2), "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
        "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 12,
        "font.size": 10, "legend.frameon": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    })


def model_color(name):
    for k, c in MODEL_COLORS.items():
        if name.startswith(k):
            return c
    return "#8a8984"
