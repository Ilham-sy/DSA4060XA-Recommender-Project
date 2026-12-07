"""Capture the 10 app screenshots used in README.md.

Run from the project root (after `pip install -r requirements.txt` and
`playwright install chromium`):

    venv/Scripts/python.exe scripts/take_screenshots.py

Starts the Streamlit app headlessly, drives it with Playwright, and saves
PNGs into images/app/. For every shot it waits for the Streamlit "running"
spinner to disappear AND for a known piece of text on that page to be
visible, then waits 2 more seconds before capturing, so nothing is captured
mid-load. Afterwards it checks each image for near-blank (very low pixel
variation) and reports / retakes any that fail.
"""
import os
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeoutError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "images", "app")
PORT = 8713
BASE_URL = f"http://localhost:{PORT}"
VIEWPORT = {"width": 1440, "height": 1000}
PYTHON = os.path.join(ROOT, "venv", "Scripts", "python.exe")


def start_streamlit():
    proc = subprocess.Popen(
        [PYTHON, "-m", "streamlit", "run", os.path.join(ROOT, "app", "app.py"),
         "--server.port", str(PORT), "--server.headless", "true"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for _ in range(120):
        try:
            urllib.request.urlopen(BASE_URL, timeout=1)
            return proc
        except Exception:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("Streamlit server did not start in time")


def wait_ready(page, markers, timeout=90, min_checkboxes=0):
    """Wait until no Streamlit spinner is present, every marker string is
    visible somewhere on the page, and (if min_checkboxes > 0) at least that
    many checkbox widgets are mounted with their labels finished rendering
    (they are initially blank), then wait 2 more seconds."""
    if isinstance(markers, str):
        markers = [markers]
    deadline = time.time() + timeout
    while time.time() < deadline:
        spinners = page.locator('[data-testid="stSpinner"]').count()
        all_visible = True
        for m in markers:
            loc = page.get_by_text(m, exact=False)
            if loc.count() == 0 or not loc.first.is_visible():
                all_visible = False
                break
        checkboxes_ready = True
        if all_visible and min_checkboxes:
            labels = page.locator('[data-testid="stCheckbox"]').all_inner_texts()
            if len(labels) < min_checkboxes or any(not t.strip() for t in labels):
                checkboxes_ready = False
        if spinners == 0 and all_visible and checkboxes_ready:
            time.sleep(2)
            return
        time.sleep(0.3)
    raise TimeoutError(f"Timed out waiting for markers {markers!r}")


def key(k):
    return f".st-key-{k}"


def click_key(page, k, timeout=30000):
    page.locator(f"{key(k)} button").first.click(timeout=timeout)


def is_blank(path, std_threshold=5.0):
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    return float(arr.std()) < std_threshold


def shoot(page, name, markers=None, post_action=None, scroll_to=None, retries=2,
          min_checkboxes=0):
    """post_action: callable(page) run right before the readiness wait (e.g. a click
    that changes page state). markers: text(s) to wait for. scroll_to: a Playwright
    locator to scroll into view just before capturing."""
    path = os.path.join(OUT_DIR, name)
    last_err = None
    for attempt in range(retries + 1):
        try:
            if post_action is not None:
                post_action(page)
            if markers:
                wait_ready(page, markers, min_checkboxes=min_checkboxes)
            else:
                time.sleep(2)
            if scroll_to is not None:
                scroll_to(page)
                time.sleep(1)
            page.screenshot(path=path)
            if not is_blank(path):
                return True
            last_err = "blank image (low pixel variation)"
        except (PWTimeoutError, TimeoutError) as e:
            last_err = str(e)
        print(f"  retry {attempt + 1} for {name}: {last_err}")
        page.reload()
        time.sleep(3)
    print(f"  FAILED: {name} still bad after retries ({last_err})")
    return False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Starting Streamlit server...")
    proc = start_streamlit()
    results = {}
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport=VIEWPORT)
            page.goto(BASE_URL)

            # 1. Research - Overview (default landing state)
            wait_ready(page, "298,969")
            page.screenshot(path=os.path.join(OUT_DIR, "01_research_overview.png"))
            results["01_research_overview.png"] = not is_blank(
                os.path.join(OUT_DIR, "01_research_overview.png"))

            # 2. Research - Evaluation
            def to_evaluation(p):
                click_key(p, "contents_5")
            results["02_research_evaluation.png"] = shoot(
                page, "02_research_evaluation.png",
                markers=["Evaluation", "NDCG@10"], post_action=to_evaluation)

            # 3. Profile - existing user (default user_mode)
            def to_profile(p):
                click_key(p, "nav_profile")
            results["03_profile_existing.png"] = shoot(
                page, "03_profile_existing.png",
                markers=["Profile", "Recently rated"], post_action=to_profile)

            # 4. Profile - new user
            def to_new_user(p):
                click_key(p, "pick_new")
            results["04_profile_new_user.png"] = shoot(
                page, "04_profile_new_user.png",
                markers=["Profile", "Ingredients you enjoy"], post_action=to_new_user)

            # back to existing mode for the rest of the walkthrough
            click_key(page, "pick_existing")
            wait_ready(page, "Recently rated")

            # 5. For you
            def to_foryou(p):
                click_key(p, "nav_foryou")
            results["05_for_you.png"] = shoot(
                page, "05_for_you.png",
                markers=["For you", "Top 10 using"], post_action=to_foryou)

            # 6. Recipe page (open the #1 recommendation)
            def open_recipe(p):
                p.get_by_role("button", name="View", exact=True).first.click()
            results["06_recipe_page.png"] = shoot(
                page, "06_recipe_page.png", markers=["Method"], post_action=open_recipe,
                min_checkboxes=1)

            # back to For you, then save two recipes for the Saved page later
            click_key(page, "recipe_back_top")
            wait_ready(page, "For you")
            for _ in range(2):
                page.get_by_role("button", name="♡ Save", exact=True).first.click()
                wait_ready(page, "For you")

            # 7. Meal plan - a week
            def build_week_plan(p):
                click_key(p, "nav_mealplan")
                wait_ready(p, "Meal plan")
                p.get_by_text("7 days", exact=True).first.click()
                click_key(p, "mp_build")
            results["07_meal_plan_week.png"] = shoot(
                page, "07_meal_plan_week.png",
                markers=["Meal plan", "Day 1", "Day 2"], post_action=build_week_plan)

            # 8. Shopping list (scroll to the bottom of the built plan)
            def open_shopping_list(p):
                p.locator(f"{key('mp_shopping_btn')} button").scroll_into_view_if_needed()
                click_key(p, "mp_shopping_btn")

            def scroll_bottom(p):
                p.evaluate("window.scrollTo(0, document.body.scrollHeight)")

            results["08_shopping_list.png"] = shoot(
                page, "08_shopping_list.png",
                markers=["All ingredients for this plan"],
                post_action=open_shopping_list, scroll_to=scroll_bottom)

            # 9. Explore recipes - search "lasagna"
            def search_lasagna(p):
                click_key(p, "nav_explore")
                wait_ready(p, "Explore recipes")
                box = p.locator(f"{key('explore_search')} input")
                box.fill("lasagna")
                box.press("Enter")
            results["09_explore_search.png"] = shoot(
                page, "09_explore_search.png",
                markers=[re.compile("lasagna", re.I)], post_action=search_lasagna)

            # 10. Saved
            def to_saved(p):
                click_key(p, "nav_saved")
            results["10_saved.png"] = shoot(
                page, "10_saved.png", markers=["Saved recipes"], post_action=to_saved)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    print("\n--- Summary ---")
    all_ok = True
    for name, ok in results.items():
        status = "OK" if ok else "BLANK/FAILED"
        if not ok:
            all_ok = False
        print(f"{name}: {status}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
