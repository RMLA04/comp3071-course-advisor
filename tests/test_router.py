"""End-to-end tests: question in, explained answer out."""
from advisor import CourseAdvisor, Profile

advisor = CourseAdvisor()
student = Profile("Aida", "data analysis, statistics, prediction",
                  ["PROG1", "STAT1"], {"PROG1": 85, "STAT1": 92})


def test_demo_scenario_missing_prerequisite():
    r = advisor.answer("Can I take Machine Learning next term?", student)
    assert r.intent == "prereq_check"
    assert "No" in r.text and "Linear Algebra" in r.text
    assert any("LINALG" in line for line in r.trace["rule_trace"])


def test_completed_courses_mentioned_in_the_question_are_used():
    r = advisor.answer("I finished Programming, Statistics and Linear Algebra. "
                       "Can I take Machine Learning?", Profile())
    assert "Yes" in r.text
    assert "Linear Algebra" in r.trace["entities"]["mentioned_as_completed"]


def test_plan_path():
    r = advisor.answer("What do I need before Cybersecurity?", student)
    assert r.intent == "plan_path"
    assert "Term 3" in r.text and "Computer Networks" in r.text


def test_list_eligible():
    r = advisor.answer("What can I take now?", student)
    assert r.intent == "list_eligible"
    for name in ("Databases", "Linear Algebra", "Operating Systems"):
        assert name in r.text
    assert "Machine Learning" not in r.text


def test_recommend_is_explained():
    r = advisor.answer("Recommend me a course", student)
    assert r.intent == "recommend"
    assert r.trace["recommendations"][0]["matched_terms"]


def test_course_info():
    r = advisor.answer("What is Data Mining about?", student)
    assert r.intent == "course_info" and "Prerequisites: Databases, Statistics" in r.text


def test_low_confidence_asks_for_clarification():
    assert advisor.answer("hello there", student).intent == "clarify"


def test_missing_course_name_is_handled():
    assert "Which course" in advisor.answer("Can I take it?", student).text


def test_empty_message():
    assert advisor.answer("   ", student).intent == "none"
