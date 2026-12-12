"""Checks that the catalogue and the synthetic students are realistic and consistent."""
import json
from collections import Counter
from pathlib import Path

import pytest

from advisor.catalogue import Catalogue, Course, course_from_dict

ROOT = Path(__file__).resolve().parent.parent
cat = Catalogue.load()
students = json.loads((ROOT / "data" / "students.json").read_text(encoding="utf-8"))
PASS = cat.program.pass_grade


# ---- catalogue ------------------------------------------------------------------
def test_catalogue_size_and_years():
    assert 25 <= len(cat) <= 35
    assert {c.level for c in cat} == {1, 2, 3, 4}


def test_every_course_has_the_new_fields():
    for c in cat:
        assert c.code and c.credits > 0 and c.terms and c.type in ("core", "elective")
        assert c.track and c.description and c.aliases


def test_catalogue_has_realistic_edge_cases():
    assert any(len(g) > 1 for c in cat for g in c.prereq_groups), "no either/or prerequisite"
    assert any(c.min_grade for c in cat), "no minimum grade"
    assert any(c.terms == ("Fall",) for c in cat) and any(c.terms == ("Spring",) for c in cat)
    assert cat.electives() and cat.core()


def test_either_or_group_is_parsed():
    graph = cat["GRAPH"]
    assert ("LINALG", "CALC2") in graph.prereq_groups
    assert set(graph.prerequisites) == {"PROG2", "LINALG", "CALC2"}
    assert "Linear Algebra or Calculus II" in cat.requirement_text("GRAPH")


def test_min_grade_lookup():
    assert cat["PROG2"].min_grade_for("PROG1") == 60
    assert cat["PROG2"].min_grade_for("CALC1", 50) == 50


def test_degree_can_be_completed_in_order():
    """Every core course is reachable: its prerequisites sit in earlier terms."""
    for c in cat:
        for group in c.prereq_groups:
            assert any(cat[p].level <= c.level for p in group), c.id


@pytest.mark.parametrize("bad, message", [
    ({"prerequisites": ["NOPE"]}, "unknown prerequisite"),
    ({"prerequisites": [[]]}, "empty either/or group"),
    ({"terms": ["Summer"]}, "unknown term"),
    ({"type": "optional"}, "unknown type"),
    ({"prerequisites": ["A"], "min_grade": {"X": 60}}, "not a prerequisite"),
])
def test_validation_rejects_bad_courses(bad, message):
    base = {"id": "B", "name": "B", "level": 2, "description": "b"}
    a = course_from_dict({"id": "A", "name": "A", "level": 1, "description": "a"})
    with pytest.raises(ValueError, match=message):
        Catalogue([a, course_from_dict({**base, **bad})])


def test_cycle_is_rejected():
    a = course_from_dict({"id": "A", "name": "A", "level": 1, "description": "a", "prerequisites": ["B"]})
    b = course_from_dict({"id": "B", "name": "B", "level": 1, "description": "b", "prerequisites": ["A"]})
    with pytest.raises(ValueError, match="cycle"):
        Catalogue([a, b])


def test_old_style_courses_still_work():
    a = Course("A", "A", 1, "a")
    b = Course("B", "B", 2, "b", prerequisites=("A",))
    c = Catalogue([a, b])
    assert c["B"].prereq_groups == (("A",),)


# ---- students -------------------------------------------------------------------
def test_student_ids_are_unique_and_known_courses_only():
    assert len({s["id"] for s in students}) == len(students) >= 80
    for s in students:
        for cid in s["completed"] + s["failed"] + s["relevant"]:
            assert cid in cat


def test_every_registration_was_allowed():
    """Each course in each term was offered then, and its prerequisites were already passed."""
    for s in students:
        best: dict[str, int] = {}
        for term in s["history"]:
            season = term["term"].split()[0]
            for cid in term["grades"]:
                c = cat[cid]
                assert season in c.terms, (s["id"], cid, season)
                for group in c.prereq_groups:
                    assert any(best.get(p, -1) >= max(PASS, c.min_grade_for(p, PASS))
                               for p in group), (s["id"], cid)
            for cid, g in term["grades"].items():
                if g >= PASS:
                    best[cid] = max(g, best.get(cid, 0))
        assert set(best) == set(s["completed"])
        assert all(s["grades"][c] == best[c] for c in best)


def test_credit_limits_are_respected():
    limit = cat.program.max_credits_per_term
    part = cat.program.part_time_max_credits_per_term
    for s in students:
        cap = part if s["status"] == "part_time" else limit
        for term in s["history"]:
            assert sum(cat[c].credits for c in term["grades"]) <= cap


def test_failed_and_completed_do_not_overlap():
    for s in students:
        assert not set(s["failed"]) & set(s["completed"])
        assert set(s["retaken"]) <= set(s["completed"])


def test_population_is_realistic():
    years = Counter(s["year"] for s in students)
    assert set(years) == {1, 2, 3, 4}
    assert any(s["status"] == "part_time" for s in students)
    attempts = [g for s in students for t in s["history"] for g in t["grades"].values()]
    fail_rate = sum(g < PASS for g in attempts) / len(attempts)
    assert 0.03 <= fail_rate <= 0.15
    assert sum(bool(s["failed"]) for s in students) >= 10
    assert sum(bool(s["retaken"]) for s in students) >= 5
