"""
MealMatch - Meal / Recipe Recommender (DSA 4060XA)

Run from the project root:
    streamlit run app/app.py

Pages (see the top navigation bar):
  Research        - the offline evaluation report, read straight from results/ and images/
  Profile         - pick a demo user or build a cold-start taste profile
  For you         - Top-N recommendations for the chosen profile (existing user or cold start)
  Meal plan       - a rule-based layer on top of the recommender's rankings (breakfast/lunch/
                    dinner/dessert slots, a shopping list), built from the same rankings as For you
  Explore recipes - search + filter the catalogue, view a recipe and similar ones
  Saved           - recipes saved with the heart button
Any card's "View" button opens the same full recipe page (ingredients checklist, numbered
method, nutrition table, "You might also like").
"""
import html
import inspect
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from recommender import (ContentBasedRecommender, GENERIC_TAGS, HybridRecommender,  # noqa: E402
                         LIKE_THRESHOLD, PopularityRecommender, PureSVDRecommender,
                         because_you_liked, build_tfidf, clean_data, diet_mask, load_clean,
                         parse_list, sparsity, temporal_split)

st.set_page_config(page_title="MealMatch", page_icon="🍲", layout="wide")

DIET_OPTS = ["vegetarian", "vegan", "gluten-free", "low-carb", "low-fat", "healthy", "kosher"]
NAV_ITEMS = [("research", "Research"), ("profile", "Profile"), ("foryou", "For you"),
             ("mealplan", "Meal plan"), ("explore", "Explore recipes"), ("saved", "Saved")]
EXTRA_SKIP_TAGS = {"for-1-or-2", "for-large-groups", "north-american", "american"}
MEAL_TAGS = {"Breakfast": {"breakfast"}, "Lunch": {"lunch", "salads", "soups-stews"},
             "Dinner": {"main-dish"}, "Dessert": {"desserts"}}
PROTEIN_TAGS = {"chicken": {"chicken"}, "beef": {"beef"}, "pork": {"pork"},
                "fish/seafood": {"seafood", "fish"}}


# ---------------------------------------------------------------------------
# Load data and train models once (cached between clicks)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and training models (about 20 seconds, first run only)...")
def load_everything():
    df, rec, train, val, test = load_clean(os.path.join(ROOT, "data", "cleaned"))
    params_path = os.path.join(ROOT, "results", "best_params.json")
    best = json.load(open(params_path)) if os.path.exists(params_path) else {"puresvd_k": 10, "hybrid_alpha": 0.7}
    # The demo uses ALL cleaned ratings (train + val + test): in a live system we
    # would use everything we know about the user. This never touches results/.
    items = rec["recipe_id"].values
    X, vec = build_tfidf(rec)
    pop = PopularityRecommender().fit(df, items)
    cb = ContentBasedRecommender().fit(df, rec, X, vec)
    ps = PureSVDRecommender(best["puresvd_k"]).fit(df, items)
    hy = HybridRecommender(ps, cb, best["hybrid_alpha"])
    models = {"Hybrid (final model)": hy, f"PureSVD (k={best['puresvd_k']})": ps,
              "Content-based": cb, "Popularity (baseline)": pop}

    details_path = os.path.join(ROOT, "data", "cleaned", "recipe_details.csv")
    steps_of, desc_of = {}, {}
    if os.path.exists(details_path):
        det = pd.read_csv(details_path)
        det["steps"] = det["steps"].apply(parse_list)
        steps_of = det.set_index("recipe_id")["steps"].to_dict()
        desc_of = det.set_index("recipe_id")["description"].fillna("").to_dict()
    return df, rec, models, cb, best, steps_of, desc_of


df, rec, models, cb, best, steps_of, desc_of = load_everything()
name_of = rec.set_index("recipe_id")["name"]
rec_idx = rec.set_index("recipe_id")
pop_model = models["Popularity (baseline)"]
pop_series = pd.Series(pop_model.pop_score, index=pop_model.item_ids)

_defaults_ing = ["chicken", "garlic", "lemon"]
_common_ing = [i for i, _ in Counter(i for l in rec.ingredients for i in l).most_common(400)]
COMMON_INGREDIENTS = _defaults_ing + [i for i in _common_ing if i not in _defaults_ing]
COMMON_TAGS = ["italian", "mexican", "asian", "indian", "chicken", "beef", "seafood", "pasta",
               "vegetables", "desserts", "breakfast", "soups-stews", "baking", "healthy",
               "comfort-food", "spicy", "one-dish-meal", "crock-pot-slow-cooker"]


def example_users():
    counts = df.groupby("user_id").size()
    act = counts.sort_values()
    examples = [int((act - v).abs().idxmin()) for v in act.quantile([0.1, 0.3, 0.5, 0.8, 0.98]).values]
    return examples, counts


EXAMPLE_USERS, USER_COUNTS = example_users()

for _k, _v in {"page": "research", "saved": set(), "user_mode": "existing",
               "current_user": EXAMPLE_USERS[0], "viewing_recipe": None, "viewing_reason": None,
               "research_section": 0, "meal_plan": None, "show_shopping": False,
               "cold_ings": ["chicken", "garlic", "lemon"], "cold_tags": ["healthy"]}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ---------------------------------------------------------------------------
# Look & feel
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
button, input, textarea, select, [data-testid="stMarkdownContainer"] {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, [data-testid="stHeader"], footer { visibility: hidden; height: 0; }
[data-testid="stAppViewContainer"] { background-color: #FBF7F1; }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E8DFD3; }
.block-container { padding-top: 1.2rem; max-width: 1200px; }

/* ---- Top navigation bar ---- */
.st-key-topnav { background-color: #B4471B; padding: 0.7rem 1.2rem 0.3rem 1.2rem;
    border-radius: 14px; margin-bottom: 1.4rem; }
.st-key-topnav [data-testid="stBaseButton-primary"],
.st-key-topnav [data-testid="stBaseButton-secondary"],
.st-key-topnav [data-testid="stBaseButton-tertiary"] {
    background: transparent !important; border: none !important; box-shadow: none !important;
    padding: 0.3rem 0.3rem !important; margin-top: 0.25rem;
}
.st-key-topnav [data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important; font-weight: 700 !important;
    text-decoration: underline; text-decoration-color: #E8955C; text-decoration-thickness: 3px;
}
.st-key-topnav [data-testid="stBaseButton-tertiary"] p,
.st-key-topnav [data-testid="stBaseButton-secondary"] p {
    color: #F0DED0 !important; font-weight: 500 !important; text-decoration: none !important;
    font-size: 0.92rem !important;
}
.mm-brand { display: flex; align-items: center; gap: 0.55rem; padding: 0.4rem 0 0.6rem 0; }
.mm-logo { background: #FFFFFF; color: #B4471B; font-weight: 700; border-radius: 9px;
    width: 34px; height: 34px; display: inline-flex; align-items: center; justify-content: center;
    font-size: 1.15rem; flex-shrink: 0; }
.mm-brand-text { color: #FFFFFF; font-weight: 700; font-size: 1.2rem; letter-spacing: 0.01em;
    line-height: 1.2; }
.mm-brand-sub { color: #F0DED0; font-weight: 500; font-size: 0.72rem; line-height: 1.2;
    opacity: 0.9; }

/* ---- Cards ---- */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px !important;
    border: 1px solid #E8DFD3 !important; background: #FFFFFF; }
.mm-card-head { display: flex; align-items: flex-start; gap: 0.55rem; margin-bottom: 0.25rem; }
.mm-card-emoji { font-size: 1.7rem; line-height: 1.3; }
.mm-card-title { font-weight: 700; color: #2A1F1A; font-size: 1.0rem; line-height: 1.3; }
.mm-rank { color: #6B7280; font-weight: 600; margin-right: 0.35rem;
    font-family: 'JetBrains Mono', monospace; }
.mm-pills { margin: 0.45rem 0 0.3rem 0; }
.mm-pill { display: inline-block; background: #F2EAE0; color: #B4471B; border-radius: 999px;
    padding: 0.14rem 0.6rem; margin: 0.12rem 0.25rem 0.12rem 0; font-size: 0.76rem; font-weight: 500; }
.mm-nutrition { color: #6B7280; font-size: 0.8rem; margin-bottom: 0.4rem; }
.mm-reason { background: #F2EAE0; border: 1px solid #E3D2BD; color: #B4471B; border-radius: 10px;
    padding: 0.45rem 0.7rem; font-size: 0.83rem; margin: 0.6rem 0; }

/* ---- Full recipe page ---- */
.mm-steps { padding-left: 1.4rem; margin: 0; }
.mm-steps li { font-size: 18px; line-height: 1.6; margin-bottom: 0.85rem; color: #2A1F1A; }

/* ---- Research page ---- */
.mm-section-num { font-family: 'JetBrains Mono', monospace; color: #8A5A2E; font-weight: 700;
    font-size: 0.95rem; }
.mm-section-title { font-size: 1.35rem; font-weight: 700; color: #2A1F1A; margin-left: 0.5rem; }
.mm-stat-num { font-size: clamp(1.5rem, 2.3vw, 2.3rem); font-weight: 700; color: #B4471B;
    line-height: 1.15; white-space: nowrap; }
.mm-stat-label { font-weight: 700; color: #2A1F1A; font-size: 0.95rem; }
.mm-stat-note { color: #6B7280; font-size: 0.78rem; }
.mm-contents-label { color: #6B7280; font-size: 0.72rem; font-weight: 700;
    letter-spacing: 0.08em; margin-bottom: 0.4rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
EMOJI_RULES = [
    ({"soups-stews"}, "🍲"),
    ({"desserts", "cakes", "cookies-and-brownies", "pies-and-tarts"}, "🍰"),
    ({"chicken"}, "🍗"),
    ({"beef"}, "🥩"),
    ({"seafood", "fish"}, "🐟"),
    ({"salads", "vegetables"}, "🥗"),
    ({"pasta"}, "🍝"),
    ({"breakfast"}, "🍳"),
    ({"mexican"}, "🌮"),
    ({"indian", "asian"}, "🍛"),
]

APOSTROPHE_S = re.compile(r"(\w) [Ss]\b")
QUOTED_NAME = re.compile(r"'([^']+)'")


def display_name(name):
    """Title-case a recipe/user name, restoring the apostrophe-s that Food.com
    strips out (e.g. "kittencal s italian" -> "Kittencal's Italian")."""
    return APOSTROPHE_S.sub(r"\1's", str(name).title())


def ing_display(ing):
    """Capitalise an ingredient name for display (checklist / shopping list)."""
    ing = str(ing).strip()
    return ing[:1].upper() + ing[1:] if ing else ing


def fix_reason_names(reason):
    """Apply display_name() to any 'quoted recipe name' inside a reason string,
    without needing to change because_you_liked() itself."""
    return QUOTED_NAME.sub(lambda m: f"'{display_name(m.group(1))}'", reason)


def emoji_for(tags):
    tagset = set(tags)
    for keys, emo in EMOJI_RULES:
        if tagset & keys:
            return emo
    return "🍽️"


def meaningful_tags(tags, n=3):
    out = []
    for t in tags:
        if t in GENERIC_TAGS or t in EXTRA_SKIP_TAGS or t.endswith("-ingredients-or-less"):
            continue
        out.append(t.replace("-", " ").title())
        if len(out) == n:
            break
    return out


def nutrition_line(r):
    return (f"{int(round(r['calories']))} kcal &middot; Protein {int(round(r['protein_pdv']))}% DV "
            f"&middot; Sugar {int(round(r['sugar_pdv']))}% DV &middot; Fat {int(round(r['total_fat_pdv']))}% DV")


def nutrition_rows(r):
    """Full per-serving nutrition table. Calories is Food.com's raw kcal value
    (not a %DV figure); every other nutrient is already a % of Daily Value."""
    return [
        ("Calories", f"{int(round(r['calories']))} kcal"),
        ("Total fat", f"{int(round(r['total_fat_pdv']))}% DV"),
        ("Sugar", f"{int(round(r['sugar_pdv']))}% DV"),
        ("Sodium", f"{int(round(r['sodium_pdv']))}% DV"),
        ("Protein", f"{int(round(r['protein_pdv']))}% DV"),
        ("Saturated fat", f"{int(round(r['sat_fat_pdv']))}% DV"),
        ("Carbohydrates", f"{int(round(r['carbs_pdv']))}% DV"),
    ]


def pill(text):
    return f'<span class="mm-pill">{html.escape(text)}</span>'


def card_html(r, rank=None, reason=None):
    emoji = emoji_for(r["tags"])
    badge = f'<span class="mm-rank">#{rank}</span>' if rank else ""
    pills = [pill(f"⏱ {int(r['minutes'])} min"), pill(f"🧂 {int(r['n_ingredients'])} ingredients")]
    pills += [pill(t) for t in meaningful_tags(r["tags"])]
    reason_html = f'<div class="mm-reason">💡 {html.escape(reason)}</div>' if reason else ""
    return (f'<div class="mm-card-head"><div class="mm-card-emoji">{emoji}</div>'
            f'<div class="mm-card-title">{badge}{html.escape(display_name(r["name"]))}</div></div>'
            f'<div class="mm-pills">{"".join(pills)}</div>'
            f'<div class="mm-nutrition">{nutrition_line(r)}</div>{reason_html}')


def recipe_card(rid, context, rank=None, reason=None, show_view=False, compact=False):
    r = rec_idx.loc[rid]
    with st.container(border=True):
        st.markdown(card_html(r, rank, reason), unsafe_allow_html=True)
        if compact:
            if st.button("View", key=f"view_{context}_{rid}", width="stretch"):
                st.session_state.viewing_recipe = rid
                st.session_state.viewing_reason = reason
                st.rerun()
            return
        saved = rid in st.session_state.saved
        label = "✕ Remove" if saved else "♡ Save"
        cols = st.columns(2) if show_view else st.columns(1)
        if cols[0].button(label, key=f"save_{context}_{rid}", width="stretch"):
            st.session_state.saved.symmetric_difference_update({rid})
            st.rerun()
        if show_view:
            if cols[1].button("View", key=f"view_{context}_{rid}", width="stretch"):
                st.session_state.viewing_recipe = rid
                st.session_state.viewing_reason = reason
                st.rerun()


def compact_similar_card(rid):
    r = rec_idx.loc[rid]
    with st.container(border=True):
        st.markdown(f"{emoji_for(r['tags'])} **{html.escape(display_name(r['name']))}**", unsafe_allow_html=False)
        st.caption(f"⏱ {int(r['minutes'])} min")
        if st.button("View", key=f"simview_{rid}", width="stretch"):
            st.session_state.viewing_recipe = rid
            st.session_state.viewing_reason = None
            st.rerun()


def render_topnav():
    with st.container(key="topnav"):
        left, right = st.columns([2.3, 6])
        with left:
            st.markdown('<div class="mm-brand"><span class="mm-logo">M</span>'
                        '<div><div class="mm-brand-text">MealMatch</div>'
                        '<div class="mm-brand-sub">Meal &amp; Recipe Recommender</div></div></div>',
                        unsafe_allow_html=True)
        with right:
            cols = st.columns(len(NAV_ITEMS))
            for col, (key, label) in zip(cols, NAV_ITEMS):
                active = st.session_state.page == key
                if col.button(label, key=f"nav_{key}", type="primary" if active else "tertiary",
                              width="stretch"):
                    st.session_state.page = key
                    st.session_state.viewing_recipe = None
                    st.rerun()


def filters_sidebar(show_k=False, show_model=False):
    st.sidebar.markdown("### Filters")
    exclude = st.sidebar.text_input("Avoid ingredients (comma separated)", key="flt_exclude",
                                    placeholder="e.g. nut, pork, milk")
    diet = st.sidebar.multiselect("Diet tags", DIET_OPTS, key="flt_diet")
    max_min = st.sidebar.slider("Max cooking time (minutes) — 240 = no limit", 10, 240, 240,
                                step=10, key="flt_time")
    if max_min == 240:
        st.sidebar.caption("No limit")
    model_name, k = None, 10
    if show_model:
        model_name = st.sidebar.selectbox("Model", list(models.keys()), key="foryou_model")
    if show_k:
        k = st.sidebar.slider("Number of recommendations", 5, 10, 10, key="foryou_k")
    mask = diet_mask(rec, exclude_ingredients=[e for e in exclude.split(",") if e.strip()],
                     require_tags=diet, max_minutes=None if max_min == 240 else max_min)
    st.sidebar.caption(f"{mask.sum():,} / {len(rec):,} recipes pass the filters")
    st.sidebar.warning("Allergy filters use ingredient names only. Always read the full recipe. "
                       "Hidden allergens (e.g. in sauces) may not be listed.", icon="⚠️")
    return mask, model_name, k


def compute_recommendations(k, mask=None, model_name=None):
    """Shared scoring logic for For You and the Profile preview. Returns a list
    of (recipe_id, reason) tuples, or None if too few recipes pass the filters."""
    if mask is None:
        mask = np.ones(len(rec), dtype=bool)
    if mask.sum() < k:
        return None
    if st.session_state.user_mode == "new":
        picks_i = st.session_state.get("cold_ings", [])
        picks_t = st.session_state.get("cold_tags", [])
        if not picks_i and not picks_t:
            return []
        p = cb.profile_from_text(picks_i, picks_t)
        sim = np.asarray(cb.X @ p).ravel()
        pop_s = pop_model.pop_score
        w_pop = 0.2
        score = (1 - w_pop) * sim / (sim.max() + 1e-9) + w_pop * pop_s / pop_s.max()
        score[~mask] = -np.inf
        top = np.argsort(-score)[:k]
        chosen = {"ing_" + i.replace(" ", "_") for i in picks_i} | {"tag_" + t for t in picks_t}
        out = []
        for idx in top:
            rid = rec["recipe_id"].iloc[idx]
            row = cb.X[idx]
            matched = [cb.vocab[j].split("_", 1)[1].replace("_", " ") for j in row.indices if cb.vocab[j] in chosen]
            reason = "Matches your picks: " + (", ".join(matched) if matched else "popular choice")
            out.append((rid, reason))
        return out
    else:
        user = st.session_state.current_user
        model = models[model_name or "Hybrid (final model)"]
        ids, _ = model.recommend(user, k=k, allowed_mask=mask)
        out = []
        for rid in ids:
            if (model_name or "").startswith("Popularity"):
                reason = "Popular with many users"
            else:
                reason = fix_reason_names(because_you_liked(cb, rec, user, rid))
            out.append((rid, reason))
        return out


def ranked_pool(mask, model_name=None, limit=400):
    """A long, ranked list of candidate recipe ids (best first) respecting the
    current profile and filters - used by the meal planner, which needs many
    more candidates than the 5-10 shown on For You."""
    if mask is None:
        mask = np.ones(len(rec), dtype=bool)
    if st.session_state.user_mode == "new":
        picks_i = st.session_state.get("cold_ings", [])
        picks_t = st.session_state.get("cold_tags", [])
        if not picks_i and not picks_t:
            return []
        p = cb.profile_from_text(picks_i, picks_t)
        sim = np.asarray(cb.X @ p).ravel()
        pop_s = pop_model.pop_score
        w_pop = 0.2
        score = (1 - w_pop) * sim / (sim.max() + 1e-9) + w_pop * pop_s / pop_s.max()
        score[~mask] = -np.inf
        order = np.argsort(-score)[:limit]
        return [int(rec["recipe_id"].iloc[i]) for i in order if score[i] > -np.inf]
    else:
        user = st.session_state.current_user
        model = models[model_name or "Hybrid (final model)"]
        limit = min(limit, mask.sum())
        if limit <= 0:
            return []
        ids, _ = model.recommend(user, k=limit, allowed_mask=mask)
        return [int(i) for i in ids]


def recipe_protein(rid):
    tags = set(rec_idx.loc[rid, "tags"])
    for name, tagset in PROTEIN_TAGS.items():
        if tags & tagset:
            return name
    return None


def build_meal_plan(pool, n_days, meals):
    """Assign the highest-ranked unused recipe to each day/meal slot, preferring
    a recipe with the meal's tag and (within a day) a different main protein."""
    used = set()
    plan = {}
    for day in range(n_days):
        day_plan = {}
        day_proteins = set()
        for meal in meals:
            wanted = MEAL_TAGS.get(meal, set())
            pick = None
            for rid in pool:
                if rid in used:
                    continue
                tags = set(rec_idx.loc[rid, "tags"])
                if wanted and not (tags & wanted):
                    continue
                prot = recipe_protein(rid)
                if prot and prot in day_proteins:
                    continue
                pick = rid
                break
            if pick is None:
                for rid in pool:
                    if rid in used:
                        continue
                    tags = set(rec_idx.loc[rid, "tags"])
                    if wanted and tags & wanted:
                        pick = rid
                        break
            if pick is None:
                pick = next((rid for rid in pool if rid not in used), None)
            if pick is not None:
                used.add(pick)
                prot = recipe_protein(pick)
                if prot:
                    day_proteins.add(prot)
                day_plan[meal] = pick
        plan[day] = day_plan
    return plan


def swap_meal(day, meal):
    plan = st.session_state.meal_plan
    pool = st.session_state.get("meal_plan_pool", [])
    used = {rid for d in plan.values() for rid in d.values() if rid}
    wanted = MEAL_TAGS.get(meal, set())
    candidate = next((rid for rid in pool if rid not in used
                      and (set(rec_idx.loc[rid, "tags"]) & wanted)), None)
    if candidate is None:
        candidate = next((rid for rid in pool if rid not in used), None)
    if candidate is not None:
        plan[day][meal] = candidate


def profile_summary():
    if st.session_state.user_mode == "new":
        i = ", ".join(st.session_state.get("cold_ings", [])) or "no ingredients picked"
        t = ", ".join(st.session_state.get("cold_tags", [])) or "no styles picked"
        return f"For: new user · {i} · {t}"
    user = st.session_state.current_user
    return f"For: user {user} ({USER_COUNTS.get(user, 0)} ratings)"


# ---------------------------------------------------------------------------
# Full recipe page (opened by "View" on any card, anywhere)
# ---------------------------------------------------------------------------
def render_full_recipe_page(rid):
    r = rec_idx.loc[rid]
    reason = st.session_state.get("viewing_reason")

    if st.button("← Back", key="recipe_back_top"):
        st.session_state.viewing_recipe = None
        st.session_state.viewing_reason = None
        st.rerun()

    emoji = emoji_for(r["tags"])
    st.markdown(f"# {emoji} {display_name(r['name'])}")
    desc = desc_of.get(rid) or r["description"]
    if isinstance(desc, str) and desc.strip():
        st.markdown(desc)

    pills = [pill(f"⏱ {int(r['minutes'])} min"), pill(f"🧂 {int(r['n_ingredients'])} ingredients"),
             pill(f"📋 {int(r['n_steps'])} steps")] + [pill(t) for t in meaningful_tags(r["tags"])]
    st.markdown(f'<div class="mm-pills">{"".join(pills)}</div>', unsafe_allow_html=True)

    if reason:
        st.markdown(f'<div class="mm-reason">💡 {html.escape(fix_reason_names(reason))}</div>',
                   unsafe_allow_html=True)

    saved = rid in st.session_state.saved
    label = "✕ Remove from saved" if saved else "♡ Save"
    if st.button(label, key=f"full_save_{rid}"):
        st.session_state.saved.symmetric_difference_update({rid})
        st.rerun()

    st.markdown("---")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Ingredients")
        for i, ing in enumerate(r["ingredients"]):
            st.checkbox(ing_display(ing), key=f"ingchk_{rid}_{i}")
    with right:
        st.markdown("#### Nutrition per serving")
        nut_df = pd.DataFrame(nutrition_rows(r), columns=["Nutrient", "Value"])
        st.dataframe(nut_df, hide_index=True, width="stretch")
        st.caption("Values except calories are % of a recommended Daily Value (% DV).")

    st.markdown("#### Method")
    steps = steps_of.get(rid)
    if steps:
        html_steps = "".join(f"<li>{html.escape(str(s))}</li>" for s in steps)
        st.markdown(f'<ol class="mm-steps">{html_steps}</ol>', unsafe_allow_html=True)
    else:
        st.info("Cooking steps not available.")

    st.markdown("---")
    st.markdown("#### You might also like")
    i = cb.item_index[rid]
    sims = (cb.X[i] @ cb.X.T).toarray().ravel()
    sims[i] = -1
    top = np.argsort(-sims)[:5]
    cols = st.columns(5)
    for pos, idx in enumerate(top):
        sim_rid = cb.item_ids[idx]
        with cols[pos]:
            compact_similar_card(sim_rid)


# ---------------------------------------------------------------------------
# Explore recipes
# ---------------------------------------------------------------------------
def page_explore():
    mask, _, _ = filters_sidebar()
    st.markdown("## Explore recipes")
    search = st.text_input("Search recipes", key="explore_search", placeholder="e.g. lasagna, chicken, pasta")
    pool = rec[mask].copy()
    if search.strip():
        q = search.strip().lower()
        pool = pool[pool["name"].str.lower().str.contains(q, regex=False)]
    st.caption(f"{len(pool):,} recipes match")
    pool["_pop"] = pool["recipe_id"].map(pop_series)
    pool = pool.sort_values("_pop", ascending=False).head(60)
    if pool.empty:
        st.info("No recipes match your search and filters. Try relaxing them.")
        return
    cols = st.columns(3)
    for i, (_, r) in enumerate(pool.iterrows()):
        with cols[i % 3]:
            recipe_card(r["recipe_id"], context="explore", show_view=True)


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
def page_profile():
    sel = st.session_state.user_mode
    st.markdown(f"""
    <style>
    .st-key-card_existing {{ border: 2px solid {"#B4471B" if sel == "existing" else "#E8DFD3"} !important;
        background: {"#F7E3D3" if sel == "existing" else "#FFFFFF"} !important; }}
    .st-key-card_new {{ border: 2px solid {"#B4471B" if sel == "new" else "#E8DFD3"} !important;
        background: {"#F7E3D3" if sel == "new" else "#FFFFFF"} !important; }}
    .st-key-card_existing button, .st-key-card_new button {{
        background: transparent !important; border: none !important; box-shadow: none !important;
        width: 100%; text-align: left !important; justify-content: flex-start !important;
        font-size: 1.1rem !important; }}
    </style>
    """, unsafe_allow_html=True)

    st.markdown("## Profile")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(key="card_existing", border=True):
            if st.button("👤 Existing user", key="pick_existing", width="stretch"):
                st.session_state.user_mode = "existing"
                st.rerun()
            st.caption("See recommendations from a Food.com user's rating history.")
    with c2:
        with st.container(key="card_new", border=True):
            if st.button("✨ I'm new here", key="pick_new", width="stretch"):
                st.session_state.user_mode = "new"
                st.rerun()
            st.caption("No ratings yet? Pick ingredients you like.")

    st.markdown("---")

    if st.session_state.user_mode == "existing":
        all_users = EXAMPLE_USERS + [u for u in USER_COUNTS.index if u not in EXAMPLE_USERS]
        user = st.selectbox("Choose a demo user (5 example users first)", all_users, key="profile_user",
                            format_func=lambda u: f"User {u}  ·  {USER_COUNTS[u]} ratings")
        st.session_state.current_user = user

        hist = df[df.user_id == user].sort_values("date", ascending=False)
        liked = hist[hist.rating >= LIKE_THRESHOLD]
        st.caption(f"{len(hist)} ratings &middot; {len(liked)} liked (4-5 stars)")

        st.markdown("#### Recently rated")
        for _, row in hist.head(10).iterrows():
            stars = "★" * int(row.rating) + "☆" * (5 - int(row.rating))
            st.markdown(f"- {display_name(name_of.get(row.recipe_id, 'Unknown'))} — {stars}")

        prof = cb.profiles[cb.user_index[user]].toarray().ravel()
        top_feats = [cb.vocab[t].split("_", 1)[1].replace("_", " ") for t in np.argsort(-prof)[:8]]
        st.markdown("#### Taste profile (top ingredients & tags)")
        st.markdown(" ".join(pill(t) for t in top_feats), unsafe_allow_html=True)
    else:
        st.caption("A new user has no ratings yet, so we build a taste profile from what you tell us. "
                   "Collaborative models cannot help here - we blend content with popularity instead.")
        c1, c2 = st.columns(2)
        c1.multiselect("Ingredients you enjoy", COMMON_INGREDIENTS, default=["chicken", "garlic", "lemon"],
                       key="cold_ings_widget")
        c2.multiselect("Styles you enjoy", COMMON_TAGS, default=["healthy"], key="cold_tags_widget")
        # Streamlit clears a widget's own session_state key once that widget stops
        # being rendered (e.g. after navigating away from Profile), so the picks are
        # mirrored into plain session_state keys that survive moving to another page.
        st.session_state.cold_ings = st.session_state.cold_ings_widget
        st.session_state.cold_tags = st.session_state.cold_tags_widget

    st.markdown("---")
    fc1, fc2 = st.columns(2)
    if fc1.button("See my recommendations →", key="profile_see_recs", type="primary", width="stretch"):
        st.session_state.page = "foryou"
        st.rerun()
    if fc2.button("Plan my meals →", key="profile_plan_meals", width="stretch"):
        st.session_state.page = "mealplan"
        st.rerun()

    st.markdown("#### A taste of your recommendations")
    preview = compute_recommendations(3, model_name="Hybrid (final model)")
    if not preview:
        st.caption("Pick a user, or some ingredients/styles, to see a preview here.")
    else:
        cols = st.columns(3)
        for i, (rid, reason) in enumerate(preview):
            with cols[i % 3]:
                recipe_card(rid, context="profile_preview", rank=i + 1, reason=reason, compact=True)


# ---------------------------------------------------------------------------
# For you
# ---------------------------------------------------------------------------
def page_foryou():
    is_existing = st.session_state.user_mode == "existing"
    mask, model_name, k = filters_sidebar(show_k=True, show_model=is_existing)
    st.markdown("## For you")

    top_row = st.columns([3, 1, 1])
    top_row[0].caption(profile_summary())
    if top_row[1].button("Change profile", key="foryou_change_profile", width="stretch"):
        st.session_state.page = "profile"
        st.rerun()
    if top_row[2].button("Plan my meals →", key="foryou_plan_meals", width="stretch"):
        st.session_state.page = "mealplan"
        st.rerun()

    if not is_existing:
        st.markdown('<span class="mm-pill" style="background:#F7E3D3; color:#B4471B;">'
                    'Cold start: content + popularity</span>', unsafe_allow_html=True)
        picks_i = st.session_state.get("cold_ings", [])
        picks_t = st.session_state.get("cold_tags", [])
        if not picks_i and not picks_t:
            st.warning("Pick some ingredients or styles on the **Profile** page first.")
            return
        recs_list = compute_recommendations(k, mask)
        if recs_list is None:
            st.error("Too few recipes pass the filters. Relax them in the sidebar.")
            return
        cols = st.columns(3)
        for i, (rid, reason) in enumerate(recs_list):
            with cols[i % 3]:
                recipe_card(rid, context="foryou_new", rank=i + 1, reason=reason, show_view=True)
    else:
        st.caption(f"Top {k} using **{model_name}**")
        recs_list = compute_recommendations(k, mask, model_name)
        if recs_list is None:
            st.error("Too few recipes pass the filters. Relax them in the sidebar.")
            return
        cols = st.columns(3)
        for i, (rid, reason) in enumerate(recs_list):
            with cols[i % 3]:
                recipe_card(rid, context="foryou_existing", rank=i + 1, reason=reason, show_view=True)


# ---------------------------------------------------------------------------
# Meal plan
# ---------------------------------------------------------------------------
def meal_slot_card(rid, day, meal):
    r = rec_idx.loc[rid]
    with st.container(border=True):
        st.markdown(f"**{meal}**")
        st.markdown(f"{emoji_for(r['tags'])} **{html.escape(display_name(r['name']))}**")
        st.caption(f"⏱ {int(r['minutes'])} min &middot; {int(round(r['calories']))} kcal",
                  unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button("View recipe", key=f"mp_view_{day}_{meal}", width="stretch"):
            st.session_state.viewing_recipe = rid
            st.session_state.viewing_reason = None
            st.rerun()
        if c2.button("🔄 Swap", key=f"mp_swap_{day}_{meal}", width="stretch"):
            swap_meal(day, meal)
            st.rerun()


def page_mealplan():
    is_existing = st.session_state.user_mode == "existing"
    mask, model_name, _ = filters_sidebar(show_model=is_existing)
    st.markdown("## Meal plan")
    top_row = st.columns([3, 1])
    top_row[0].caption(profile_summary())
    if top_row[1].button("Change profile", key="mealplan_change_profile", width="stretch"):
        st.session_state.page = "profile"
        st.rerun()

    if not is_existing and not (st.session_state.get("cold_ings") or st.session_state.get("cold_tags")):
        st.warning("Pick some ingredients or styles on the **Profile** page first.")
        return

    c1, c2, c3 = st.columns([1.3, 1.3, 1])
    days_label = c1.radio("Plan length", ["1 day", "7 days"], key="mp_days", horizontal=True)
    dessert = c2.checkbox("Include dessert", key="mp_dessert")
    build = c3.button("🍽️ Build my meal plan", key="mp_build", type="primary", width="stretch")

    n_days = 1 if days_label == "1 day" else 7
    meals = ["Breakfast", "Lunch", "Dinner"] + (["Dessert"] if dessert else [])

    if build:
        pool = ranked_pool(mask, model_name, limit=max(400, n_days * len(meals) * 8))
        if len(pool) < len(meals):
            st.error("Too few recipes pass the filters to build a plan. Relax them in the sidebar.")
            return
        st.session_state.meal_plan = build_meal_plan(pool, n_days, meals)
        st.session_state.meal_plan_pool = pool
        st.session_state.meal_plan_meals = meals
        st.session_state.meal_plan_days = n_days
        st.session_state.show_shopping = False

    plan = st.session_state.get("meal_plan")
    if not plan:
        st.info("Choose a plan length and click **Build my meal plan**.")
        return

    plan_meals = st.session_state.meal_plan_meals
    for day in range(st.session_state.meal_plan_days):
        st.markdown(f"#### Day {day + 1}")
        cols = st.columns(len(plan_meals))
        day_cal, day_time = 0, 0
        for mcol, meal in zip(cols, plan_meals):
            rid = plan.get(day, {}).get(meal)
            with mcol:
                if rid is None:
                    st.markdown(f"**{meal}**")
                    st.caption("No match found")
                    continue
                r = rec_idx.loc[rid]
                day_cal += r["calories"]
                day_time += r["minutes"]
                meal_slot_card(rid, day, meal)
        st.caption(f"Day {day + 1} total: **{int(round(day_cal)):,} kcal** &middot; "
                  f"**{int(day_time)} min** cooking", unsafe_allow_html=True)
        st.markdown("---")

    if st.button("🛒 Shopping list", key="mp_shopping_btn"):
        st.session_state.show_shopping = True
    if st.session_state.show_shopping:
        all_rids = [rid for d in plan.values() for rid in d.values() if rid]
        ings = sorted({ing_display(i) for rid in all_rids for i in rec_idx.loc[rid, "ingredients"]})
        st.text_area("All ingredients for this plan (select all, copy)", "\n".join(ings),
                    height=280, key="mp_shop_box")

    st.caption("Calories use Food.com's per-serving values; this is not medical or dietary advice.")


# ---------------------------------------------------------------------------
# Saved
# ---------------------------------------------------------------------------
def page_saved():
    st.markdown("## Saved recipes")
    if not st.session_state.saved:
        st.info("Nothing saved yet. Use the ♡ Save button on any recipe card.")
        return
    st.caption(f"{len(st.session_state.saved)} saved")
    cols = st.columns(3)
    for i, rid in enumerate(sorted(st.session_state.saved)):
        with cols[i % 3]:
            recipe_card(rid, context="saved", show_view=True)


# ---------------------------------------------------------------------------
# Research report - reads only results/ and images/, never recomputes
# ---------------------------------------------------------------------------
def img_path(name):
    return os.path.join(ROOT, "images", name)


def sec_overview():
    n_ratings, n_users, n_recipes = len(df), df.user_id.nunique(), len(rec)
    pct_liked = (df.rating >= LIKE_THRESHOLD).mean() * 100
    sp = sparsity(df) * 100
    stat_cols = st.columns(4)
    stats = [
        (f"{n_ratings:,}", "Ratings", "from 1.13M raw, after cleaning"),
        (f"{n_users:,}", "Users", "each rated at least 10 recipes"),
        (f"{n_recipes:,}", "Recipes", "each rated at least 10 times"),
        (f"{sp:.2f}%", "Matrix sparsity", f"{pct_liked:.1f}% of ratings are 4-5 stars"),
    ]
    for col, (num, label, note) in zip(stat_cols, stats):
        with col:
            st.markdown(f'<div class="mm-stat-num">{num}</div>'
                        f'<div class="mm-stat-label">{label}</div>'
                        f'<div class="mm-stat-note">{note}</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Goal:** for each Food.com user, recommend 10 recipes they have not tried "
               "yet and are likely to enjoy, using their past ratings and the recipes' "
               "ingredients and tags.")
    st.markdown(f"""
| Concept | Definition |
|---|---|
| User | A Food.com member who rated recipes |
| Item | A recipe, with ingredients, tags, cooking time and nutrition |
| Interaction | A 1-5 star rating with a date |
| "Liked" | rating >= {LIKE_THRESHOLD} |
""")


def sec_preparation():
    min_user = inspect.signature(clean_data).parameters["min_user"].default
    min_item = inspect.signature(clean_data).parameters["min_item"].default
    test_frac = inspect.signature(temporal_split).parameters["test_frac"].default
    val_frac = inspect.signature(temporal_split).parameters["val_frac"].default
    train_frac = 1 - test_frac - val_frac
    st.markdown(f"""
| Step | What | Why |
|---|---|---|
| 1 | Remove rating = 0 | A 0 means "review without stars" - not a preference signal |
| 2 | Drop duplicate (user, recipe) pairs | Keep the latest rating only |
| 3 | Match recipes to metadata | Keep only interactions whose recipe has metadata |
| 4 | {min_user}-core filter | Keep users and recipes with at least {min_user} ratings each, repeated until stable |
""")
    if os.path.exists(img_path("02_cleaning_funnel.png")):
        st.image(img_path("02_cleaning_funnel.png"), caption="Rows remaining after each cleaning step")
    st.markdown(f"Each user's ratings were then split **by time**: oldest **{train_frac:.0%}** to "
               f"train, next **{val_frac:.0%}** to validation, newest **{test_frac:.0%}** to test - "
               f"so every evaluation predicts a user's future from their own past, and every user "
               f"appears in all three parts.")


def sec_eda():
    eda_images = [
        ("02_rating_distribution_clean.png", "Ratings are heavily skewed towards 4-5 stars."),
        ("02_user_activity.png", "A small share of users account for a large share of ratings."),
        ("02_long_tail.png", "Recipe popularity has a long tail - most recipes are rated rarely."),
        ("02_popularity_vs_rating.png", "Popularity and average rating are only weakly related."),
        ("02_top_ingredients_tags.png", "Common ingredients and tags used to build recipe features."),
    ]
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(eda_images):
        p = img_path(fname)
        if os.path.exists(p):
            with cols[i % 2]:
                st.image(p, caption=caption)


def sec_models():
    fk = best.get("funk_svd", {})
    model_cards = [
        ("Popularity", "Recommends whatever the most users rated 4-5 stars.",
         "Every user gets the same list. The baseline every other model must beat."),
        ("Content-based", "Builds a taste profile from the ingredients and tags of recipes "
         "a user rated highly.", "Ranks unseen recipes by cosine similarity to that profile."),
        ("Funk-SVD", f"Learns {fk.get('n_factors', '?')} hidden taste factors per user/recipe "
         f"to predict star ratings directly ({fk.get('n_epochs', '?')} training epochs).",
         "Good at predicting stars, poor at ranking - almost every rating is 4 or 5."),
        (f"PureSVD (k={best['puresvd_k']})", "Factorises the 0/1 'did this user rate this "
         "recipe?' matrix instead of star values.",
         "Ranks far better than predicting stars does."),
        ("Hybrid - final model", f"score = {best['hybrid_alpha']:.1f} × PureSVD + "
         f"{1 - best['hybrid_alpha']:.1f} × content (each rescaled 0-1 per user).",
         "Most accurate ranking and far less popularity-biased than PureSVD alone."),
    ]
    for name, line1, line2 in model_cards:
        st.markdown(f"**{name}** — {line1} {line2}")
    img_cols = st.columns(2)
    for col, fname, caption in [(img_cols[0], "05_puresvd_k.png", "Choosing k for PureSVD (validation set)"),
                                (img_cols[1], "05_hybrid_alpha.png", "Choosing the hybrid blend weight alpha")]:
        p = img_path(fname)
        if os.path.exists(p):
            col.image(p, caption=caption)
    st.markdown("---")
    st.markdown(
        "**A note on the Meal plan page:** the Meal plan tab in this app is a rule-based layer "
        "I built on top of these same five models' rankings. For each day it slots in the "
        "highest-ranked recipe that still matches a meal's tag (breakfast, lunch, main-dish, "
        "dessert), skips recipes already used, and tries not to repeat the same main protein "
        "twice in one day. It respects the same filters as For you, and it reuses the hybrid "
        "ranking for an existing user or the cold-start ranking for a new one - it does not "
        "retrain or change any of the five models evaluated in this report, it only reorders "
        "and filters their existing output for a specific use case.")


def sec_key_insight():
    t = pd.read_csv(os.path.join(ROOT, "results", "test_results.csv")).set_index("Model")
    re_df = pd.read_csv(os.path.join(ROOT, "results", "test_rating_errors.csv"), index_col=0)
    worst_model = t["NDCG@10"].idxmin()
    worst_ndcg = t.loc[worst_model, "NDCG@10"]
    pct_liked = (df.rating >= LIKE_THRESHOLD).mean() * 100
    st.markdown("**Predicting stars well is not the same as ranking well.**")
    # The worst-NDCG model in test_results.csv ("SVD (Funk)") and the only rating-predicting
    # model in test_rating_errors.csv ("Funk-SVD") are the same model under two file-specific
    # labels - refer to it by one consistent name so the two numbers read as one claim.
    if "Funk-SVD" in re_df.index and "funk" in worst_model.lower():
        funk_rmse = re_df.loc["Funk-SVD", "RMSE"]
        st.markdown(
            f"**Funk-SVD** has the best rating-prediction RMSE ({funk_rmse:.3f}) of any model "
            f"that predicts stars, yet the worst ranking score (NDCG@10 = {worst_ndcg:.4f}) among "
            f"all models tested. {pct_liked:.1f}% of ratings are {LIKE_THRESHOLD} or "
            f"{LIKE_THRESHOLD + 1} stars, so predicting the *right* star barely distinguishes "
            f"recipes a user will actually choose.")
    st.markdown("PureSVD fixes this by modelling *which* recipes users choose to rate (a 0/1 "
               "signal) rather than *what rating* they would give - which is what ranking needs.")


def sec_evaluation():
    results_path = os.path.join(ROOT, "results", "test_results.csv")
    t = pd.read_csv(results_path).set_index("Model")

    def highlight_hybrid(col):
        hl = col.name.startswith("Hybrid")
        return ["background-color:#F7E3D3; font-weight:700;" if hl else "" for _ in col]

    # Transposed (metrics as rows, models as columns): with 5 models and 8 metrics
    # this fits the available width without clipping the last column.
    st.dataframe(t.T.style.format("{:.4f}").apply(highlight_hybrid, axis=0), width="stretch")
    st.caption("Ranking metrics @10: higher is better. Coverage/Novelty/Diversity: higher = "
              "wider, less obvious lists. Avg popularity (ARP): lower = less popularity bias.")

    errors_path = os.path.join(ROOT, "results", "test_rating_errors.csv")
    if os.path.exists(errors_path):
        re_df = pd.read_csv(errors_path, index_col=0)
        st.markdown("**Rating prediction (lower is better)**")
        st.dataframe(re_df.style.format("{:.4f}"), width="stretch")

    img_cols = st.columns(2)
    for col, fname, caption in [(img_cols[0], "06_ranking_metrics.png", "Ranking metrics by model"),
                                (img_cols[1], "06_beyond_accuracy.png", "Coverage, novelty and diversity")]:
        p = img_path(fname)
        if os.path.exists(p):
            col.image(p, caption=caption)
    img_cols2 = st.columns(2)
    for col, fname, caption in [(img_cols2[0], "06_tradeoff.png", "Accuracy vs coverage trade-off"),
                                (img_cols2[1], "06_by_activity.png", "Results by user activity level")]:
        p = img_path(fname)
        if os.path.exists(p):
            col.image(p, caption=caption)

    boot_path = os.path.join(ROOT, "results", "bootstrap_ndcg.csv")
    if os.path.exists(boot_path):
        b = pd.read_csv(boot_path)
        hyb = b[b["model"].str.startswith("Hybrid")].iloc[0]
        pop_ndcg = t.loc[[i for i in t.index if i.startswith("Popularity")][0], "NDCG@10"]
        hyb_ndcg = t.loc[[i for i in t.index if i.startswith("Hybrid")][0], "NDCG@10"]
        pct_gain = (hyb_ndcg / pop_ndcg - 1) * 100
        ci_lo, ci_hi = hyb["95% CI low"], hyb["95% CI high"]
        win_share = hyb["share of resamples model wins"] * 100
        st.markdown(
            f"A paired bootstrap over users gives a 95% CI for the hybrid's NDCG@10 gain "
            f"over popularity of **[{ci_lo:+.4f}, {ci_hi:+.4f}]**, winning in "
            f"**{win_share:.1f}%** of 1,000 resamples.")
        st.markdown(f"**Takeaway:** the hybrid improves NDCG@10 over the popularity baseline "
                   f"by **{pct_gain:.1f}%**, a small but statistically reliable gain, while "
                   f"recommending a far wider and less popularity-biased slice of the catalogue.")


def sec_user_lookup():
    all_users = EXAMPLE_USERS + [u for u in USER_COUNTS.index if u not in EXAMPLE_USERS]
    ruser = st.selectbox("Pick a user", all_users, key="research_user",
                         format_func=lambda u: f"User {u}  ·  {USER_COUNTS[u]} ratings")
    hist = df[df.user_id == ruser].sort_values("date", ascending=False)
    rcol1, rcol2 = st.columns([1, 1])
    with rcol1:
        st.markdown("**Recent history**")
        show = hist.head(5).assign(recipe=lambda d: d.recipe_id.map(lambda r: display_name(name_of.get(r, "Unknown"))))[["recipe", "rating"]]
        st.dataframe(show, hide_index=True, width="stretch")
        prof = cb.profiles[cb.user_index[ruser]].toarray().ravel()
        top_feats = [cb.vocab[t].split("_", 1)[1].replace("_", " ") for t in np.argsort(-prof)[:6]]
        st.markdown("**Taste profile**")
        st.markdown(" ".join(pill(t) for t in top_feats), unsafe_allow_html=True)
    with rcol2:
        st.markdown("**Hybrid Top-10**")
        hy = models["Hybrid (final model)"]
        ids, _ = hy.recommend(ruser, k=10)
        for i, rid in enumerate(ids, 1):
            reason = fix_reason_names(because_you_liked(cb, rec, ruser, rid))
            st.markdown(f"{i}. {display_name(name_of.get(rid, 'Unknown'))} — *{reason}*")


def sec_responsible():
    t = pd.read_csv(os.path.join(ROOT, "results", "test_results.csv")).set_index("Model")
    pop_arp = t.loc[[i for i in t.index if i.startswith("Popularity")][0], "Avg popularity (ARP)"]
    hyb_arp = t.loc[[i for i in t.index if i.startswith("Hybrid")][0], "Avg popularity (ARP)"]
    arp_cut = (1 - hyb_arp / pop_arp) * 100
    nut_free_pct = diet_mask(rec, exclude_ingredients=["nut"]).mean() * 100
    cards = [
        ("Popularity bias", f"The hybrid cuts average recommendation popularity (ARP) by "
         f"{arp_cut:.0f}% versus the popularity baseline, spreading exposure across far more "
         f"of the catalogue instead of always pushing the same best-sellers."),
        ("Allergies & diet filters", f"Excluding ingredients containing 'nut' still leaves "
         f"{nut_free_pct:.1f}% of recipes available. Ingredient-text filters are a safety net, "
         f"not a guarantee: hidden allergens (e.g. in a sauce or stock) may not be listed."),
        ("Cold start", "A brand-new user has no ratings, so collaborative models (PureSVD, "
         "Hybrid) cannot rank for them. This app falls back to a content profile built from "
         "a few ingredients/styles they pick, blended with popularity."),
        ("Explainability & privacy", "Every recommendation ships with a plain-language reason "
         "('Because you liked...') built from shared ingredients/tags. Only an internal "
         "numeric user ID and star ratings are used - no names, free text or external data."),
    ]
    cols = st.columns(2)
    for i, (title, body) in enumerate(cards):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(body)


def sec_limitations():
    st.markdown("**Limitations**")
    st.markdown(
        "- Offline test only - no live user feedback on these exact recommendations yet\n"
        "- Selection bias - we only observe recipes users chose to rate, never the ones they ignored\n"
        "- Heavy filtering - the 10-core filter and allergy/diet filters both shrink the usable catalogue\n"
        "- Positive rating skew - almost all ratings are 4-5 stars, which compresses what 'relevant' means\n"
        "- Old, North American data - Food.com skews toward a specific cuisine, era and audience")
    st.markdown("**Next steps**")
    st.markdown(
        "- A diversity re-ranker on top of the hybrid score, to reduce redundancy within a list\n"
        "- Time-weighted tastes, so recent ratings matter more than old ones\n"
        "- Ingredient synonym merging (e.g. via the dataset's ingredient map) to sharpen content features\n"
        "- Local Kenyan recipes, so the catalogue better reflects this audience\n"
        "- A live A/B test, since offline ranking metrics are only a proxy for real user satisfaction")


def sec_source():
    st.markdown(
        "- **Dataset:** Food.com Recipes and Interactions, by Shuyang Li, on Kaggle (2019) - "
        "`kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions`\n"
        "- **Author:** Ilham Mohamed (670152)\n"
        "- **Course:** DSA 4060XA\n"
        "- **Repository:** `github.com/Ilham-sy/DSA4060XA-Recommender-Project`")
    st.markdown("**References**")
    st.markdown(
        "- P. Cremonesi, Y. Koren, R. Turrin, *Performance of Recommender Algorithms on "
        "Top-N Recommendation Tasks*, RecSys 2010 (PureSVD)\n"
        "- Y. Koren, R. Bell, C. Volinsky, *Matrix Factorization Techniques for Recommender "
        "Systems*, IEEE Computer 2009\n"
        "- N. Hug, *Surprise: A Python library for recommender systems*, JOSS 2020 (Funk-SVD)\n"
        "- B. P. Majumder, S. Li, J. Ni, J. McAuley, *Generating Personalized Recipes from "
        "Historical User Preferences*, EMNLP 2019 (dataset collection)")


SECTIONS = [
    ("01", "Overview & Data", sec_overview),
    ("02", "Preparation", sec_preparation),
    ("03", "Exploratory Analysis", sec_eda),
    ("04", "Models", sec_models),
    ("05", "Key Insight", sec_key_insight),
    ("06", "Evaluation", sec_evaluation),
    ("07", "User Lookup", sec_user_lookup),
    ("08", "Responsible Recommendation", sec_responsible),
    ("09", "Limitations & Next Steps", sec_limitations),
    ("10", "Source", sec_source),
]


def render_contents():
    st.markdown('<div class="mm-contents-label">CONTENTS</div>', unsafe_allow_html=True)
    for i, (num, title, _) in enumerate(SECTIONS):
        active = i == st.session_state.research_section
        bg = "#F7E3D3" if active else "transparent"
        bar = "#2A1F1A" if active else "transparent"
        name_color = "#2A1F1A" if active else "#8A7A70"
        name_weight = "700" if active else "500"
        num_color = "#B4471B" if active else "#8A7A70"
        st.markdown(f"""
        <style>
        .st-key-contents_row_{i} {{ background: {bg}; border-left: 3px solid {bar};
            border-radius: 8px; padding: 0.15rem 0 0.15rem 0.3rem; margin-bottom: 0.3rem; }}
        .st-key-contents_row_{i} button {{ background: transparent !important; border: none !important;
            box-shadow: none !important; padding: 0.35rem 0.3rem !important; }}
        .st-key-contents_row_{i} button p {{ color: {name_color} !important;
            font-weight: {name_weight} !important; text-align: left !important;
            white-space: normal !important; text-decoration: none !important; }}
        </style>
        """, unsafe_allow_html=True)
        with st.container(key=f"contents_row_{i}"):
            cols = st.columns([1, 6], gap="small")
            cols[0].markdown(
                f'<div style="font-family:\'JetBrains Mono\', monospace; font-weight:700; '
                f'color:{num_color}; padding-top:0.45rem;">{num}</div>', unsafe_allow_html=True)
            if cols[1].button(title, key=f"contents_{i}", type="tertiary", width="stretch"):
                st.session_state.research_section = i
                st.rerun()


def page_research():
    st.markdown("# MealMatch Research")
    st.markdown('<p style="color:#6B7280; margin-top:-0.5rem;">Offline evaluation of popularity, '
                'TF-IDF content, Funk-SVD, PureSVD and hybrid recipe ranking on Food.com ratings.</p>',
                unsafe_allow_html=True)
    st.markdown("---")

    idx = st.session_state.research_section
    left, right = st.columns([1, 3])
    with left:
        render_contents()

    with right:
        num, title, render_fn = SECTIONS[idx]
        st.markdown(f'<span class="mm-section-num" style="font-size:1.1rem;">{num}</span>'
                   f'<span class="mm-section-title" style="font-size:2rem;">{title}</span>',
                   unsafe_allow_html=True)
        st.markdown('<hr style="border:none; border-top:1px solid #E8DFD3; margin:12px 0 16px 0;">',
                   unsafe_allow_html=True)
        render_fn()
        st.markdown("---")
        st.progress((idx + 1) / len(SECTIONS))
        st.caption(f"{idx + 1} / {len(SECTIONS)}")
        nav_cols = st.columns([1, 1, 1, 1])
        with nav_cols[0]:
            if idx > 0 and st.button("← Previous", key="pres_prev", width="stretch"):
                st.session_state.research_section -= 1
                st.rerun()
        if idx == len(SECTIONS) - 1:
            with nav_cols[2]:
                if st.button("Demo: existing user →", key="pres_demo_existing",
                             type="primary", width="stretch"):
                    st.session_state.user_mode = "existing"
                    st.session_state.page = "profile"
                    st.rerun()
            with nav_cols[3]:
                if st.button("Demo: new user →", key="pres_demo_new",
                             type="primary", width="stretch"):
                    st.session_state.user_mode = "new"
                    st.session_state.page = "profile"
                    st.rerun()
        else:
            with nav_cols[3]:
                if st.button("Next →", key="pres_next", type="primary", width="stretch"):
                    st.session_state.research_section += 1
                    st.rerun()


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
render_topnav()
if st.session_state.viewing_recipe is not None:
    render_full_recipe_page(st.session_state.viewing_recipe)
else:
    PAGES = {"research": page_research, "profile": page_profile, "foryou": page_foryou,
             "mealplan": page_mealplan, "explore": page_explore, "saved": page_saved}
    PAGES[st.session_state.page]()
