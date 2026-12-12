"""End-to-end tests: question in, explained answer out."""
from advisor import CourseAdvisor, Profile

advisor = CourseAdvisor()
# A realistic second-year student: first year done, Statistics passed, no Linear Algebra yet.
student = Profile("Aida", "data analysis, statistics, prediction",
                  ["PROG1", "PROG2", "CALC1", "CALC2", "PHYS1", "PHYS2", "STAT1"],
                  {"PROG1": 85, "PROG2": 78, "CALC1": 74, "CALC2": 70, "PHYS1": 66,
                   "PHYS2": 68, "STAT1": 92})


def test_demo_scenario_missing_prerequisite():
    r = advisor.answer("Can I take Machine Learning next term?", student)
    assert r.intent == "prereq_check"
    assert "No" in r.text and "Linear Algebra" in r.text
    assert any("LINALG" in line for line in r.trace["rule_trace"])


def test_completed_courses_mentioned_in_the_question_are_used():
    r = advisor.answer("I finished Programming II, Statistics and Linear Algebra. "
                       "Can I take Machine Learning?", Profile())
    assert "Yes" in r.text
    assert "Linear Algebra" in r.trace["entities"]["mentioned_as_completed"]


def test_low_grade_is_explained_in_the_answer():
    weak = Profile("Timur", "", ["PROG1"], {"PROG1": 55})
    r = advisor.answer("Can I take Programming II?", weak)
    assert "No" in r.text and "at least 60%" in r.text and "55%" in r.text


def test_either_or_requirement_is_explained():
    r = advisor.answer("Can I take Computer Graphics?",
                       Profile("Dana", "", ["PROG1", "PROG2", "CALC1"], {}))
    assert "Linear Algebra" in r.text and " or " in r.text


def test_plan_path():
    r = advisor.answer("What do I need before Cybersecurity?", student)
    assert r.intent == "plan_path"
    assert "Term 2" in r.text and "Operating Systems" in r.text
    assert " or " in r.text                         # (Computer Networks or Operating Systems)


def test_list_eligible_splits_by_term():
    r = advisor.answer("What can I take now?", student)
    assert r.intent == "list_eligible"
    assert "Linear Algebra" in r.text and "Operating Systems" in r.text
    assert "Running in Spring 2027" in r.text
    assert "Machine Learning" not in r.text


def test_recommend_prefers_courses_open_next_term():
    r = advisor.answer("Recommend me a course", student)
    assert r.intent == "recommend"
    assert "You can take these in Spring 2027" in r.text
    recs = r.trace["recommendations"]
    assert recs[0]["matched_terms"] and recs[0]["reason"]


def test_course_info():
    r = advisor.answer("What is Data Mining about?", student)
    assert r.intent == "course_info"
    assert "COMP 4003" in r.text and "Database Management Systems" in r.text
    assert "Offered: Fall" in r.text


def test_plan_graduation_directly():
    plan = advisor.plan(student)
    assert plan.graduation_term and plan.terms and not plan.unreachable
    assert set(advisor.cat.core()) <= set(student.completed) | set(plan.needed)


def test_plan_follows_interests():
    plan = advisor.plan(student)
    assert {"DM", "ADVSTAT"} & set(plan.electives)             # data-related electives


def test_what_if_directly():
    w = advisor.what_if(student, "fail", "OS")
    assert w.after.term_of("OS") != w.before.term_of("OS")
    assert w.trace


def test_what_if_kind_from_words():
    k = advisor._what_if_kind
    assert k("what if I fail DSA") == "fail"
    assert k("what if I drop Operating Systems") == "drop"
    assert k("what if I take a semester off") == "skip_term"
    assert k("what if I go part-time") == "part_time"


def test_what_if_and_plan_handlers():
    trace = {}
    text = advisor._handle_what_if("what if I fail Operating Systems", type(
        "E", (), {"targets": ["OS"]})(), student.completed, student, trace)
    assert "Operating Systems" in text and trace["what_if"]["moved"]
    text = advisor._handle_plan_graduation("", None, student.completed, student, {})
    assert "graduate in" in text


def test_low_confidence_asks_for_clarification():
    assert advisor.answer("hello there", student).intent == "clarify"


def test_missing_course_name_is_handled():
    assert "Which course" in advisor.answer("Can I take it?", student).text


def test_empty_message():
    assert advisor.answer("   ", student).intent == "none"


def test_what_if_kind_covers_pass_add_and_lighter_load():
    k = advisor._what_if_kind
    assert k("If I pass Data Structures, what can I take next?") == "pass"
    assert k("Suppose I finish Databases this term") == "pass"
    assert k("what if i dont pass dsa") == "fail"
    assert k("What if I get below 50 in Calculus I?") == "fail"
    assert k("What if I add Computer Vision to my plan?") == "add"
    assert k("what if i take only two courses next term") == "part_time"


def test_what_if_pass_lists_what_opens_up():
    r = advisor.answer("If I pass Linear Algebra, what opens up?", student)
    assert r.intent == "what_if"
    assert "Machine Learning" in r.text and "Data Science" in r.text and "fail" not in r.text


def test_what_if_add_compares_plans():
    r = advisor.answer("What if I add Computer Vision to my plan?", student)
    assert "Computer Vision" in r.text and "graduate" in r.text and "fail" not in r.text


def test_what_if_with_a_second_course():
    r = advisor.answer("If I failed Machine Learning, could I still do NLP?", student)
    assert "Natural Language Processing" in r.text and "Machine Learning" in r.text


def test_what_if_on_a_passed_course_reads_well():
    r = advisor.answer("What if I get below 50 in Calculus I?", student)
    assert "had not passed Calculus I" in r.text


def test_interests_shape_the_electives_without_slowing_the_plan():
    early = ["PROG1", "CALC1", "PHYS1"]
    web = advisor.plan(Profile("A", "websites, apps, backend", early, {}))
    data = advisor.plan(Profile("B", "data mining, patterns in data, statistics", early, {}))
    plain = advisor.planner.plan(early)
    assert web.n_terms == data.n_terms == plain.n_terms          # interests never cost time
    assert "MOBILE" in web.electives and "DM" in data.electives
    assert web.elective_choice == "interests"


def test_plan_says_when_only_one_elective_set_is_fastest():
    p = Profile("C", "hacking", ["PROG1", "PROG2", "CALC1", "CALC2", "PHYS1", "PHYS2", "STAT1"], {})
    plan = advisor.plan(p)
    assert plan.elective_choice == "only_fastest"
    assert "only combination" in advisor.answer("When can I graduate?", p).text
