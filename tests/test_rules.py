"""Hand-written test cases for the rule engine (eligibility, plans, edge cases)."""
import pytest

from advisor import Catalogue, RuleEngine
from advisor.catalogue import Course

cat = Catalogue.load()
rules = RuleEngine(cat)

# (completed courses, course asked about, expected eligible, expected missing)
ELIGIBILITY_CASES = [
    ([], "PROG1", True, []),
    ([], "MATH1", True, []),
    ([], "STAT1", True, []),
    ([], "LINALG", True, []),
    ([], "DSA", False, ["PROG1", "MATH1"]),
    (["PROG1"], "DSA", False, ["MATH1"]),
    (["MATH1"], "DSA", False, ["PROG1"]),
    (["PROG1", "MATH1"], "DSA", True, []),
    ([], "DB", False, ["PROG1"]),
    (["PROG1"], "DB", True, []),
    (["PROG1"], "WEB", True, []),
    (["PROG1"], "OS", True, []),
    (["MATH1", "STAT1"], "OS", False, ["PROG1"]),
    (["PROG1", "MATH1"], "AI", False, ["DSA"]),
    (["PROG1", "MATH1", "DSA"], "AI", True, []),
    (["DSA"], "AI", True, []),                       # the rule only looks at direct prerequisites
    (["PROG1", "STAT1"], "ML", False, ["LINALG"]),
    (["PROG1", "LINALG"], "ML", False, ["STAT1"]),
    (["STAT1", "LINALG"], "ML", False, ["PROG1"]),
    (["PROG1", "STAT1", "LINALG"], "ML", True, []),
    (["PROG1", "DB"], "DM", False, ["STAT1"]),
    (["PROG1", "DB", "STAT1"], "DM", True, []),
    (["PROG1", "MATH1", "DSA"], "SE", False, ["DB"]),
    (["PROG1", "MATH1", "DSA", "DB"], "SE", True, []),
    (["PROG1"], "NET", False, ["OS"]),
    (["PROG1", "OS"], "NET", True, []),
    (["PROG1", "OS", "NET"], "SEC", False, ["MATH1"]),
    (["PROG1", "OS", "NET", "MATH1"], "SEC", True, []),
    (["PROG1", "STAT1", "LINALG", "ML"], "NLP", False, ["AI"]),
    (["PROG1", "STAT1", "LINALG", "ML", "MATH1", "DSA", "AI"], "NLP", True, []),
    (["PROG1", "STAT1", "LINALG", "ML"], "CV", True, []),
    (["PROG1", "STAT1", "LINALG"], "CV", False, ["ML"]),
]


@pytest.mark.parametrize("completed,course,eligible,missing", ELIGIBILITY_CASES)
def test_eligibility(completed, course, eligible, missing):
    res = rules.check_eligibility(completed, course)
    assert res.eligible is eligible
    assert res.missing == missing
    assert res.trace, "every answer must come with an explanation"


def test_completed_course_is_not_eligible_again():
    res = rules.check_eligibility(["PROG1"], "PROG1")
    assert res.already_completed and not res.eligible


def test_unknown_completed_ids_are_ignored():
    assert rules.check_eligibility(["PROG1", "NOT_A_COURSE", ""], "DB").eligible
    assert rules.check_eligibility(None, "PROG1").eligible


def test_unknown_target_raises():
    with pytest.raises(KeyError):
        rules.check_eligibility([], "XYZ")


def test_eligible_courses_for_new_student_are_the_level_one_courses():
    assert set(rules.eligible_courses([])) == {"PROG1", "MATH1", "STAT1", "LINALG"}


def test_missing_courses_is_the_full_backward_closure():
    assert rules.missing_courses([], "SEC") == {"NET", "OS", "PROG1", "MATH1"}
    assert rules.missing_courses(["PROG1", "OS"], "SEC") == {"NET", "MATH1"}
    assert rules.missing_courses(["PROG1", "STAT1", "LINALG"], "ML") == set()


# (completed, target, expected number of terms)
PLAN_CASES = [
    ([], "PROG1", 1),
    ([], "DSA", 2),
    ([], "AI", 3),
    ([], "SEC", 4),
    ([], "NLP", 4),
    (["PROG1", "STAT1"], "ML", 2),
    (["PROG1", "STAT1", "LINALG"], "ML", 1),
    (["PROG1", "OS", "NET"], "SEC", 2),
    (["PROG1", "MATH1", "DSA", "STAT1", "LINALG"], "NLP", 2),
]


@pytest.mark.parametrize("completed,target,n_terms", PLAN_CASES)
def test_plan_is_valid_and_shortest(completed, target, n_terms):
    plan = rules.plan_path(completed, target)
    assert plan.n_terms == n_terms
    assert plan.terms[-1] == [target]
    known = set(completed)
    for term in plan.terms:                      # prerequisites always come in an earlier term
        for c in term:
            assert set(cat[c].prerequisites) <= known
        known |= set(term)
    planned = {c for term in plan.terms for c in term}
    assert planned == rules.missing_courses(completed, target) | {target}   # nothing extra


def test_plan_for_completed_course_is_empty():
    plan = rules.plan_path(["PROG1"], "PROG1")
    assert plan.already_completed and plan.terms == []


def test_unlocks():
    assert set(rules.unlocks("PROG1")) == {"DSA", "DB", "WEB", "OS", "ML"}
    assert rules.unlocks("NLP") == []


def test_catalogue_rejects_cycles_and_unknown_prerequisites():
    a = Course("A", "A", 1, "a", ("B",))
    b = Course("B", "B", 1, "b", ("A",))
    with pytest.raises(ValueError):
        Catalogue([a, b])
    with pytest.raises(ValueError):
        Catalogue([Course("A", "A", 1, "a", ("MISSING",))])


def test_catalogue_has_at_least_three_levels():
    assert len(cat) >= 12
    assert rules.plan_path([], "NLP").n_terms >= 3
