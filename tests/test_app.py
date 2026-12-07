"""Headless smoke tests for app/app.py using streamlit.testing.v1.AppTest."""
import os
import shutil
import subprocess
import sys

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(ROOT, "app", "app.py")
RECIPE_DETAILS_PATH = os.path.join(ROOT, "data", "cleaned", "recipe_details.csv")


def fresh_app():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=120)
    assert not at.exception
    return at


def goto(at, nav_key):
    at.button(key=nav_key).click().run(timeout=60)
    assert not at.exception
    return at


def test_loads_without_exception():
    fresh_app()


def test_all_nav_pages():
    at = fresh_app()
    for key in ["nav_profile", "nav_foryou", "nav_mealplan", "nav_explore", "nav_saved", "nav_research"]:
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
    at.multiselect(key="cold_ings_widget").set_value(["chicken", "garlic"]).run(timeout=60)
    at.multiselect(key="cold_tags_widget").set_value(["healthy"]).run(timeout=60)
    assert not at.exception
    at.button(key="profile_see_recs").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["page"] == "foryou"


def test_plan_my_meals_button_on_profile_and_foryou():
    at = fresh_app()
    at.button(key="nav_profile").click().run(timeout=60)
    at.button(key="profile_plan_meals").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["page"] == "mealplan"

    at = fresh_app()
    at.button(key="nav_foryou").click().run(timeout=60)
    at.button(key="foryou_plan_meals").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["page"] == "mealplan"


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


def test_open_recipe_page_from_explore_tick_ingredient_and_back():
    at = fresh_app()
    at.button(key="nav_explore").click().run(timeout=60)
    view_buttons = [b for b in at.button if b.key and b.key.startswith("view_explore_")]
    assert view_buttons, "no View buttons rendered on Explore"
    view_buttons[0].click().run(timeout=60)
    assert not at.exception
    assert at.session_state["viewing_recipe"] is not None
    # method / nutrition / "you might also like" should be present
    assert any("Method" in h.value for h in at.markdown) or any("Method" in m.value for m in at.markdown)
    ing_boxes = [c for c in at.checkbox if c.key and c.key.startswith("ingchk_")]
    assert ing_boxes, "no ingredient checkboxes rendered on the recipe page"
    ing_boxes[0].check().run(timeout=60)
    assert not at.exception
    at.button(key="recipe_back_top").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["viewing_recipe"] is None


def test_open_recipe_page_from_foryou_shows_reason():
    at = fresh_app()
    at.button(key="nav_foryou").click().run(timeout=60)
    view_buttons = [b for b in at.button if b.key and b.key.startswith("view_foryou_existing_")]
    assert view_buttons, "no View buttons rendered on For you"
    view_buttons[0].click().run(timeout=60)
    assert not at.exception
    assert at.session_state["viewing_reason"]


def test_open_recipe_page_from_saved():
    at = fresh_app()
    at.button(key="nav_explore").click().run(timeout=60)
    save_buttons = [b for b in at.button if b.key and b.key.startswith("save_explore_")]
    save_buttons[0].click().run(timeout=60)
    at.button(key="nav_saved").click().run(timeout=60)
    view_buttons = [b for b in at.button if b.key and b.key.startswith("view_saved_")]
    assert view_buttons, "no View buttons rendered on Saved"
    view_buttons[0].click().run(timeout=60)
    assert not at.exception
    assert at.session_state["viewing_recipe"] is not None


def test_build_1day_and_7day_plan_existing_user():
    at = fresh_app()
    at.button(key="nav_mealplan").click().run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    assert not at.exception
    assert st_plan_has_meals(at, 1)

    at.radio(key="mp_days").set_value("7 days").run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    assert not at.exception
    assert st_plan_has_meals(at, 7)


def test_build_plan_new_user():
    at = fresh_app()
    at.button(key="nav_profile").click().run(timeout=60)
    at.button(key="pick_new").click().run(timeout=60)
    at.multiselect(key="cold_ings_widget").set_value(["chicken", "garlic", "lemon"]).run(timeout=60)
    at.multiselect(key="cold_tags_widget").set_value(["healthy"]).run(timeout=60)
    at.button(key="nav_mealplan").click().run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    assert not at.exception
    assert st_plan_has_meals(at, 1)


def test_open_recipe_from_meal_plan():
    at = fresh_app()
    at.button(key="nav_mealplan").click().run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    view_buttons = [b for b in at.button if b.key and b.key.startswith("mp_view_")]
    assert view_buttons, "no View recipe buttons rendered on the meal plan"
    view_buttons[0].click().run(timeout=60)
    assert not at.exception
    assert at.session_state["viewing_recipe"] is not None


def test_swap_a_meal():
    at = fresh_app()
    at.button(key="nav_mealplan").click().run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    before = dict(at.session_state["meal_plan"][0])
    swap_buttons = [b for b in at.button if b.key and b.key.startswith("mp_swap_")]
    assert swap_buttons, "no Swap buttons rendered on the meal plan"
    swap_buttons[0].click().run(timeout=60)
    assert not at.exception
    after = dict(at.session_state["meal_plan"][0])
    assert before != after


def test_shopping_list():
    at = fresh_app()
    at.button(key="nav_mealplan").click().run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    at.button(key="mp_shopping_btn").click().run(timeout=60)
    assert not at.exception
    assert at.session_state["show_shopping"] is True
    boxes = [t for t in at.text_area if t.key == "mp_shop_box"]
    assert boxes and boxes[0].value.strip(), "shopping list text area is empty"


def test_build_plan_with_nut_avoided_and_vegetarian_required():
    at = fresh_app()
    at.button(key="nav_mealplan").click().run(timeout=60)
    at.text_input(key="flt_exclude").set_value("nut").run(timeout=60)
    at.multiselect(key="flt_diet").set_value(["vegetarian"]).run(timeout=60)
    at.button(key="mp_build").click().run(timeout=60)
    assert not at.exception


def st_plan_has_meals(at, n_days):
    plan = at.session_state.get("meal_plan")
    return bool(plan) and len(plan) == n_days and any(plan[0].values())


def test_recipe_details_csv_missing_still_works():
    """The app must still work (with a 'not available' message) if
    data/cleaned/recipe_details.csv has not been generated yet. This runs in
    a fresh subprocess: st.cache_resource is a process-wide cache, so a
    second AppTest in the *same* process would just reuse the already-loaded
    steps and silently pass even if the missing-file fallback were broken."""
    had_file = os.path.exists(RECIPE_DETAILS_PATH)
    tmp_backup = RECIPE_DETAILS_PATH + ".bak"
    if had_file:
        shutil.move(RECIPE_DETAILS_PATH, tmp_backup)
    try:
        script = (
            "from streamlit.testing.v1 import AppTest\n"
            f"at = AppTest.from_file(r'{APP_PATH}')\n"
            "at.run(timeout=120)\n"
            "assert not at.exception\n"
            "at.button(key='nav_explore').click().run(timeout=60)\n"
            "vb = [b for b in at.button if b.key and b.key.startswith('view_explore_')]\n"
            "assert vb, 'no View buttons on Explore'\n"
            "vb[0].click().run(timeout=60)\n"
            "assert not at.exception\n"
            "assert any('Cooking steps not available' in i.value for i in at.info)\n"
            "print('OK')\n"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                text=True, timeout=180, cwd=ROOT)
        assert "OK" in result.stdout, result.stdout + "\n" + result.stderr
    finally:
        if had_file:
            shutil.move(tmp_backup, RECIPE_DETAILS_PATH)
