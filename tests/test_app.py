"""End-to-end tests of the Streamlit interface (no browser needed).

Run:  python -m pytest tests/test_app.py
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 60


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def test_app_loads_without_errors(app):
    assert not app.exception
    assert app.title[0].value == "Course Advisor"


def test_all_tabs_render(app):
    labels = [t.label for t in app.tabs]
    assert labels == ["My plan", "Chat", "Course map", "Evaluation"]


def test_dashboard_shows_four_metrics_and_a_graduation_term(app):
    labels = [m.label for m in app.metric]
    for label in ("Credits done", "Courses passed", "Expected graduation"):
        assert label in labels
    graduation = next(m for m in app.metric if m.label == "Expected graduation").value
    assert graduation.split()[0] in ("Fall", "Spring")


def test_chat_answers_when_can_i_graduate(app):
    app.chat_input[0].set_value("When can I graduate?").run()
    assert not app.exception
    answers = [m.markdown[0].value for m in app.chat_message if m.name == "assistant"]
    assert answers and any(season in answers[-1] for season in ("Fall 20", "Spring 20"))


def test_newest_answer_is_shown_first(app):
    app.chat_input[0].set_value("Can I take Machine Learning?").run()
    app.chat_input[0].set_value("When can I graduate?").run()
    assert not app.exception
    users = [m.markdown[0].value for m in app.chat_message if m.name == "user"]
    assert users == ["When can I graduate?", "Can I take Machine Learning?"]


def test_what_if_button_shows_before_and_after(app):
    app.selectbox(key="wi_action").set_value("Fail a course")
    app.button(key="wi_run").click().run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Graduation now" in labels and "Graduation after" in labels


def test_part_time_switch_does_not_make_graduation_earlier(app):
    def term_index(label: str) -> int:
        season, year = label.split()
        return int(year) * 2 + (season == "Fall")

    full = next(m for m in app.metric if m.label == "Expected graduation").value
    box = next(c for c in app.checkbox if c.label == "Part-time student")
    box.check().run()
    part = next(m for m in app.metric if m.label == "Expected graduation").value
    assert not app.exception
    assert term_index(part) >= term_index(full)


def test_custom_profile_works(app):
    app.selectbox(key="student").set_value("Custom profile").run()
    assert not app.exception
    assert "Expected graduation" in [m.label for m in app.metric]

    
