"""Tests for the graduation planner and the what-if simulator."""
import json
from pathlib import Path

import pytest

from advisor import Catalogue, Planner, RuleEngine
from advisor.planner import term_sequence

cat = Catalogue.load()
rules = RuleEngine(cat)
planner = Planner(cat, rules)
students = json.loads((Path(__file__).resolve().parent.parent / "data" / "students.json")
                      .read_text(encoding="utf-8"))

YEAR1 = ["PROG1", "PROG2", "CALC1", "CALC2", "PHYS1", "PHYS2"]
SECOND_YEAR = YEAR1 + ["MATH1", "WEB", "OOP", "DSA", "DB", "DLD", "LINALG"]


def assert_plan_is_legal(plan, completed, grades=None, part_time=False):
    """Offered in that term, requirements hold before the term, credit limit respected."""
    known = set(completed) - set(plan.retakes)
    g = {c: v for c, v in (grades or {}).items() if c in known}
    limit = planner.credit_limit(part_time)
    for term in plan.terms:
        season = term.label.split()[0]
        assert term.credits <= limit
        for c in term.courses:
            assert season in cat[c].terms, (c, term.label)
            assert rules.is_eligible(c, known, g), (c, term.label)
        known |= set(term.courses) - set(term.failed)
    assert set(plan.needed) <= known


def test_term_sequence():
    assert term_sequence("Spring 2027", 3) == ["Spring 2027", "Fall 2027", "Spring 2028"]
    assert term_sequence("Fall 2026", 2) == ["Fall 2026", "Spring 2027"]


def test_second_year_plan_is_legal_and_complete():
    plan = planner.plan(SECOND_YEAR)
    assert_plan_is_legal(plan, SECOND_YEAR)
    assert set(cat.core()) <= set(SECOND_YEAR) | set(plan.needed)
    assert len(plan.electives) >= cat.program.electives_required
    assert plan.graduation_term and plan.trace


def test_plan_is_at_least_the_lower_bound():
    plan = planner.plan(SECOND_YEAR)
    assert plan.n_terms >= plan.lower_bound > 0


def test_graduated_student_needs_nothing():
    everything = cat.core() + cat.electives()[:4]
    plan = planner.plan(everything)
    assert plan.terms == [] and plan.needed == [] and plan.lower_bound == 0


def test_part_time_takes_longer():
    assert planner.plan(SECOND_YEAR, part_time=True).n_terms > planner.plan(SECOND_YEAR).n_terms


def test_preferred_electives_are_used():
    plan = planner.plan(SECOND_YEAR, preferred_electives=["NLP", "CV", "DM"])
    assert {"NLP", "CV", "DM"} <= set(plan.electives)


def test_low_grade_forces_a_retake():
    plan = planner.plan(["PROG1", "CALC1", "PHYS1"], {"PROG1": 55})    # Programming II needs 60
    labels = [t.label for t in plan.terms]
    assert "PROG1" in plan.retakes
    assert labels.index(plan.term_of("PROG1")) < labels.index(plan.term_of("PROG2"))
    assert_plan_is_legal(plan, ["PROG1", "CALC1", "PHYS1"], {"PROG1": 55})


def test_new_student_starting_in_spring_waits_for_fall():
    plan = planner.plan([])
    assert plan.terms[0].courses == []                     # every first-year course is Fall only
    assert plan.terms[1].label == "Fall 2027" and "PROG1" in plan.terms[1].courses


@pytest.mark.parametrize("s", students[:40], ids=lambda s: s["id"])
def test_plans_for_generated_students_are_legal(s):
    plan = planner.plan(s["completed"], s["grades"], s["status"] == "part_time")
    assert not plan.unreachable
    assert_plan_is_legal(plan, s["completed"], s["grades"], s["status"] == "part_time")


def test_most_plans_are_provably_shortest():
    plans = [planner.plan(s["completed"], s["grades"], s["status"] == "part_time") for s in students]
    assert sum(p.optimal for p in plans) / len(plans) >= 0.9


def test_critical_path_beats_curriculum_order():
    base = Planner(cat, rules, priority="curriculum")
    sample = students[:60]
    smart = sum(planner.plan(s["completed"], s["grades"]).n_terms for s in sample)
    naive = sum(base.plan(s["completed"], s["grades"]).n_terms for s in sample)
    assert smart <= naive


# ---- what-if ---------------------------------------------------------------------
def test_failing_a_spring_only_course_moves_it_a_year():
    w = planner.what_if(SECOND_YEAR, kind="fail", course="OS")
    before, after = w.before.term_of("OS"), w.after.term_of("OS")
    assert before.startswith("Spring") and after.startswith("Spring")
    assert int(after.split()[1]) == int(before.split()[1]) + 1
    assert ("OS", before, after) in w.moved
    assert any("Spring only" in line for line in w.trace)


def test_failing_a_bottleneck_delays_graduation():
    s1 = YEAR1 + ["MATH1", "WEB", "OOP", "DB", "DLD", "LINALG"]
    w = planner.what_if(s1, kind="fail", course="DSA")
    assert w.delay_terms >= 1
    assert {c for c, _, _ in w.moved} >= {"DSA", "AI"}


def test_failed_attempt_uses_credits():
    w = planner.what_if(SECOND_YEAR, kind="fail", course="OS")
    t = next(t for t in w.after.terms if "OS" in t.failed)
    assert "OS" in t.courses and t.credits >= cat["OS"].credits
    assert_plan_is_legal(w.after, SECOND_YEAR)


def test_drop_and_skip_and_part_time():
    drop = planner.what_if(SECOND_YEAR, kind="drop", course="OS")
    assert drop.after.term_of("OS") != drop.before.term_of("OS")
    skip = planner.what_if(SECOND_YEAR, kind="skip_term")
    assert skip.after.terms[0].courses == [] and skip.delay_terms >= 1
    pt = planner.what_if(SECOND_YEAR, kind="part_time")
    assert pt.delay_terms > 0


def test_failing_a_passed_course_means_retaking_it():
    w = planner.what_if(SECOND_YEAR, kind="fail", course="PROG1")
    assert "PROG1" in w.after.needed and w.delay_terms >= 1


def test_course_not_in_plan_changes_nothing():
    w = planner.what_if(SECOND_YEAR, kind="drop", course="IOT")
    plan_has_iot = w.before.term_of("IOT") is not None
    assert plan_has_iot or (w.delay_terms == 0 and not w.moved)


def test_bad_what_if_input():
    with pytest.raises(KeyError):
        planner.what_if(SECOND_YEAR, kind="fail", course="NOPE")
    with pytest.raises(ValueError):
        planner.what_if(SECOND_YEAR, kind="explode")
