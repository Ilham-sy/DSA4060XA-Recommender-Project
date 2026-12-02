"""Headless smoke tests for app/app.py using streamlit.testing.v1.AppTest."""
import os

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(ROOT, "app", "app.py")


def fresh_app():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=120)
    assert not at.exception
    return at


def test_loads_without_exception():
    fresh_app()


def test_all_nav_pages():
    at = fresh_app()
    for key in ["nav_profile", "nav_foryou", "nav_explore", "nav_saved", "nav_research"]:
        at.button(key=key).click().run(timeout=60)
        assert not at.exception, f"exception on page {key}"


def test_presentation_mode_all_sections_and_contents_click():
    at = fresh_app()
    # click through all 10 sections via Next
    for _ in range(9):
        at.button(key="pres_next").click().run(timeout=60)
        assert not at.exception
    # last section: Next is replaced by the two demo buttons
    assert not any(b.key == "pres_next" for b in at.button)
    assert any(b.key == "pres_demo_existing" for b in at.button)
    assert any(b.key == "pres_demo_new" for b in at.button)
    # jump back to an earlier section via the Contents list
    at.button(key="contents_2").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["research_section"] == 2


def test_demo_buttons_open_profile():
    at = fresh_app()
    for _ in range(9):
        at.button(key="pres_next").click().run(timeout=60)
    at.button(key="pres_demo_existing").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["page"] == "profile"
    assert at.session_state["user_mode"] == "existing"

    at = fresh_app()
    for _ in range(9):
        at.button(key="pres_next").click().run(timeout=60)
    at.button(key="pres_demo_new").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["page"] == "profile"
    assert at.session_state["user_mode"] == "new"


def test_new_user_cold_start_pick_ingredients_and_see_recommendations():
    at = fresh_app()
    at.button(key="nav_profile").click().run(timeout=60)
    at.button(key="pick_new").click().run(timeout=60)
    assert not at.exception
    at.multiselect(key="cold_ings").set_value(["chicken", "garlic"]).run(timeout=60)
    at.multiselect(key="cold_tags").set_value(["healthy"]).run(timeout=60)
    assert not at.exception
    at.button(key="profile_see_recs").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["page"] == "foryou"


def test_save_recipe_and_see_on_saved_page():
    at = fresh_app()
    at.button(key="nav_explore").click().run(timeout=60)
    save_buttons = [b for b in at.button if b.key and b.key.startswith("save_explore_")]
    assert save_buttons, "no recipe cards rendered on Explore"
    save_buttons[0].click().run(timeout=60)
    assert not at.exception
    at.button(key="nav_saved").click().run(timeout=60)
    assert not at.exception
    assert any(b.key and b.key.startswith("save_saved_") for b in at.button)


def test_avoid_ingredients_filter():
    at = fresh_app()
    at.button(key="nav_explore").click().run(timeout=60)
    at.text_input(key="flt_exclude").set_value("nut").run(timeout=60)
    assert not at.exception


def test_switch_model_to_popularity():
    at = fresh_app()
    at.button(key="nav_foryou").click().run(timeout=60)
    at.selectbox(key="foryou_model").set_value("Popularity (baseline)").run(timeout=60)
    assert not at.exception


def test_search_lasagna_in_explore():
    at = fresh_app()
    at.button(key="nav_explore").click().run(timeout=60)
    at.text_input(key="explore_search").set_value("lasagna").run(timeout=60)
    assert not at.exception
