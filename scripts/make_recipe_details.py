"""
make_recipe_details.py

Builds data/cleaned/recipe_details.csv (recipe_id, steps, n_steps, description)
from data/raw/RAW_recipes.csv, restricted to the recipes that survived cleaning
in data/cleaned/recipes_clean.csv. This is a display-only file: the app shows
cooking steps and descriptions from it, but no model in src/recommender.py
reads it, and it does not change any train/val/test file or result.

Run once, from the project root:
    python scripts/make_recipe_details.py
"""
import ast
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

APOSTROPHE_S = re.compile(r"(\w) [Ss]\b")
MULTI_SPACE = re.compile(r"\s+")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def parse_list(text):
    if isinstance(text, list):
        return text
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []


def fix_apostrophes(text):
    """Food.com stores "it's" as "it s", "mom's" as "mom s", etc. Restore them."""
    return APOSTROPHE_S.sub(r"\1's", text)


def tidy_spaces(text):
    return MULTI_SPACE.sub(" ", text).strip()


def capitalize_first(text):
    text = text.strip()
    return text[:1].upper() + text[1:] if text else text


def clean_step(step):
    step = fix_apostrophes(step)
    step = tidy_spaces(step)
    return capitalize_first(step)


def clean_description(desc):
    desc = fix_apostrophes(desc)
    desc = tidy_spaces(desc)
    if not desc:
        return desc
    sentences = [capitalize_first(s) for s in SENTENCE_SPLIT.split(desc)]
    return " ".join(sentences)


def main():
    clean_path = os.path.join(ROOT, "data", "cleaned", "recipes_clean.csv")
    raw_path = os.path.join(ROOT, "data", "raw", "RAW_recipes.csv")
    out_path = os.path.join(ROOT, "data", "cleaned", "recipe_details.csv")

    keep_ids = set(pd.read_csv(clean_path, usecols=["recipe_id"])["recipe_id"])
    raw = pd.read_csv(raw_path, usecols=["id", "steps", "description"])
    raw = raw[raw["id"].isin(keep_ids)].copy()

    raw["steps"] = raw["steps"].apply(parse_list).apply(
        lambda steps: [clean_step(s) for s in steps])
    raw["description"] = raw["description"].fillna("").apply(clean_description)
    raw["n_steps"] = raw["steps"].apply(len)
    raw = raw.rename(columns={"id": "recipe_id"})[
        ["recipe_id", "steps", "n_steps", "description"]]

    raw.to_csv(out_path, index=False)
    print(f"Wrote {len(raw):,} rows to {out_path}")


if __name__ == "__main__":
    main()
