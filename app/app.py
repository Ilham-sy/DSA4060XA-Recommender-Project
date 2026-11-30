"""
Streamlit prototype - Meal / Recipe Recommender (DSA 4060XA)

Run from the project root:
    streamlit run app/app.py

Three tabs:
  1. Existing user  - pick a user, see their history and their Top-N with reasons
  2. New user       - cold start: pick ingredients/tags you like, get recommendations
  3. Model results  - the test-set comparison table from notebook 06
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from recommender import (ContentBasedRecommender, HybridRecommender, PopularityRecommender,  # noqa: E402
                         PureSVDRecommender, because_you_liked, build_tfidf, diet_mask,
                         load_clean, LIKE_THRESHOLD)

st.set_page_config(page_title="Recipe Recommender", page_icon="🍲", layout="wide")


# ---------------------------------------------------------------------------
# Load data and train models once (cached between clicks)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and training models (about 20 seconds, first run only)...")
def load_everything():
    df, rec, train, val, test = load_clean(os.path.join(ROOT, "data", "cleaned"))
    params_path = os.path.join(ROOT, "results", "best_params.json")
    best = json.load(open(params_path)) if os.path.exists(params_path) else {"puresvd_k": 10, "hybrid_alpha": 0.7}
    # The demo uses ALL cleaned ratings (train + val + test): in a live system we
    # would use everything we know about the user.
    items = rec["recipe_id"].values
    X, vec = build_tfidf(rec)
    pop = PopularityRecommender().fit(df, items)
    cb = ContentBasedRecommender().fit(df, rec, X, vec)
    ps = PureSVDRecommender(best["puresvd_k"]).fit(df, items)
    hy = HybridRecommender(ps, cb, best["hybrid_alpha"])
    models = {"Hybrid (final model)": hy, f"PureSVD (k={best['puresvd_k']})": ps,
              "Content-based": cb, "Popularity (baseline)": pop}
    return df, rec, models, cb, best


df, rec, models, cb, best = load_everything()
name_of = rec.set_index("recipe_id")["name"]
rec_idx = rec.set_index("recipe_id")

# ---------------------------------------------------------------------------
# Sidebar: filters (hard constraints, applied before ranking)
# ---------------------------------------------------------------------------
st.sidebar.header("Preferences & filters")
st.sidebar.caption("These are hard rules: recipes that break them are never shown.")
exclude = st.sidebar.text_input("Exclude ingredients (comma separated)", placeholder="e.g. nut, pork, milk")
diet_opts = ["vegetarian", "vegan", "gluten-free", "low-carb", "low-fat", "healthy", "kosher"]
need_tags = st.sidebar.multiselect("Must be", diet_opts)
max_min = st.sidebar.slider("Max cooking time (minutes)", 10, 240, 240, step=10)
k = st.sidebar.slider("How many recommendations", 5, 10, 10)
mask = diet_mask(rec, exclude_ingredients=[e for e in exclude.split(",") if e.strip()],
                 require_tags=need_tags, max_minutes=None if max_min == 240 else max_min)
st.sidebar.metric("Recipes that pass the filters", f"{mask.sum():,} / {len(rec):,}")
st.sidebar.warning("Allergy filters use ingredient names only. Always read the full recipe. "
                   "Hidden allergens (e.g. in sauces) may not be listed.", icon="⚠️")


def recipe_card(rank, rid, reason):
    r = rec_idx.loc[rid]
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{rank}. {r['name'].title()}**")
        c2.caption(f"⏱ {int(r['minutes'])} min · {int(r['n_ingredients'])} ingredients")
        st.caption(f"💡 {reason}")
        with st.expander("Ingredients"):
            st.write(", ".join(r["ingredients"]))


tab1, tab2, tab3 = st.tabs(["👤 Existing user", "✨ New user (cold start)", "📊 Model results"])

# ---------------------------------------------------------------------------
# Tab 1: existing user
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Recommendations for an existing Food.com user")
    counts = df.groupby("user_id").size()
    act = counts.sort_values()
    examples = [int((act - v).abs().idxmin()) for v in act.quantile([0.1, 0.3, 0.5, 0.8, 0.98]).values]
    col_a, col_b = st.columns([1, 1])
    user = col_a.selectbox("Choose a user (5 example users first)",
                           examples + [u for u in counts.index if u not in examples],
                           format_func=lambda u: f"{u}  ({counts[u]} ratings)")
    model_name = col_b.selectbox("Model", list(models.keys()))
    model = models[model_name]

    hist = df[df.user_id == user].sort_values("date", ascending=False)
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Recently rated**")
        show = hist.head(10).assign(recipe=lambda d: d.recipe_id.map(name_of))[["recipe", "rating"]]
        st.dataframe(show, hide_index=True, width="stretch")
        liked = hist[hist.rating >= LIKE_THRESHOLD]
        st.caption(f"{len(hist)} ratings · {len(liked)} liked (4-5 stars)")
        prof = cb.profiles[cb.user_index[user]].toarray().ravel()
        top_feats = [cb.vocab[t].split("_", 1)[1].replace("_", " ") for t in np.argsort(-prof)[:8]]
        st.markdown("**Taste profile (top ingredients & tags)**")
        st.write(" · ".join(top_feats))
    with right:
        st.markdown(f"**Top {k} by {model_name}**")
        if mask.sum() < k:
            st.error("Too few recipes pass the filters. Relax them in the sidebar.")
        else:
            ids, _ = model.recommend(user, k=k, allowed_mask=mask)
            for i, rid in enumerate(ids, 1):
                reason = ("Popular with many users" if model_name.startswith("Popularity")
                          else because_you_liked(cb, rec, user, rid))
                recipe_card(i, rid, reason)

# ---------------------------------------------------------------------------
# Tab 2: new user (cold start)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("New here? Tell us what you like")
    st.caption("A new user has no ratings, so collaborative models cannot help. "
               "We build a taste profile from your choices (content-based) and blend in popularity.")
    from collections import Counter
    defaults = ["chicken", "garlic", "lemon"]
    common_ings = [i for i, _ in Counter(i for l in rec.ingredients for i in l).most_common(400)]
    common_ings = defaults + [i for i in common_ings if i not in defaults]
    common_tags = ["italian", "mexican", "asian", "indian", "chicken", "beef", "seafood", "pasta",
                   "vegetables", "desserts", "breakfast", "soups-stews", "baking", "healthy",
                   "comfort-food", "spicy", "one-dish-meal", "crock-pot-slow-cooker"]
    c1, c2 = st.columns(2)
    picks_i = c1.multiselect("Ingredients you enjoy", common_ings, default=defaults)
    picks_t = c2.multiselect("Styles you enjoy", common_tags, default=["healthy"])
    w_pop = st.slider("Blend in popularity (0 = only your choices, 1 = only popular)", 0.0, 1.0, 0.2, 0.1)
    if st.button("Recommend", type="primary"):
        p = cb.profile_from_text(picks_i, picks_t)
        sim = cb.X @ p
        pop_s = models["Popularity (baseline)"].pop_score
        score = (1 - w_pop) * sim / (sim.max() + 1e-9) + w_pop * pop_s / pop_s.max()
        score[~mask] = -np.inf
        top = np.argsort(-score)[:k]
        chosen = {"ing_" + i.replace(" ", "_") for i in picks_i} | {"tag_" + t for t in picks_t}
        for i, idx in enumerate(top, 1):
            rid = rec.recipe_id.iloc[idx]
            row = cb.X[idx]
            matched = [cb.vocab[j].split("_", 1)[1].replace("_", " ") for j in row.indices if cb.vocab[j] in chosen]
            recipe_card(i, rid, "Matches your picks: " + (", ".join(matched) if matched else "popular choice"))

# ---------------------------------------------------------------------------
# Tab 3: results
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("How the models compare (test set, newest 20% of each user's ratings)")
    path = os.path.join(ROOT, "results", "test_results.csv")
    if os.path.exists(path):
        t = pd.read_csv(path).set_index("Model")
        st.dataframe(t.style.format("{:.4f}"), width="stretch")
        st.caption("Ranking metrics @10: higher is better. Coverage/Novelty/Diversity: higher = wider, less obvious lists. "
                   "Avg popularity (ARP): lower = less popularity bias.")
    img = os.path.join(ROOT, "images", "06_tradeoff.png")
    if os.path.exists(img):
        st.image(img, caption="Accuracy vs coverage trade-off")
    st.json(best)
