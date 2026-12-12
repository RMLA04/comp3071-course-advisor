"""Hand-written test cases for the rule engine (eligibility, plans, edge cases).

The cases use the realistic catalogue: either/or prerequisites, minimum
grades and grades that are too low to count.
"""
import pytest

from advisor import Catalogue, RuleEngine
from advisor.catalogue import Course

cat = Catalogue.load()
rules = RuleEngine(cat)

YEAR1 = ["PROG1", "PROG2", "CALC1", "CALC2", "PHYS1", "PHYS2"]

# (completed courses, grades, course asked about, expected eligible, expected missing)
ELIGIBILITY_CASES = [
    # no prerequisites
    ([], {}, "PROG1", True, []),
    ([], {}, "CALC1", True, []),
    ([], {}, "MATH1", True, []),
    # one prerequisite, chains
    ([], {}, "PROG2", False, ["PROG1"]),
    (["PROG1"], {}, "PROG2", True, []),                       # grade unknown: assumed enough
    (["CALC1"], {}, "STAT1", False, ["CALC2"]),
    (["CALC1", "CALC2"], {}, "STAT1", True, []),
    (["PHYS1"], {}, "DLD", False, ["PHYS2"]),
    (["PHYS1", "PHYS2", "DLD"], {}, "ARCH", True, []),
    (["PROG1"], {}, "OS", False, ["PROG2"]),
    (["ML"], {}, "NLP", False, ["AI"]),
    (["MOBILE"], {}, "IOT", False, ["NET"]),
    (["DB"], {}, "DM", False, ["STAT1"]),
    (["CALC1", "STAT1"], {}, "DS", False, ["LINALG"]),
    (["OOP"], {}, "SE", False, ["WEB"]),
    (["OOP", "WEB"], {}, "SE", True, []),
    (["PROG1", "PROG2", "MATH1", "DSA"], {}, "CV", False, ["LINALG"]),
    # several prerequisites
    (["PROG1", "PROG2"], {}, "DSA", False, ["MATH1"]),
    (["PROG1", "PROG2", "MATH1"], {}, "DSA", True, []),
    (["DSA"], {}, "AI", True, []),                             # only direct prerequisites are checked
    # the demo: Machine Learning needs Statistics (60+), Linear Algebra and Programming II
    (YEAR1 + ["STAT1"], {}, "ML", False, ["LINALG"]),
    (YEAR1 + ["STAT1", "LINALG"], {}, "ML", True, []),
    # either/or groups
    (["CALC1", "CALC2", "STAT1"], {}, "ADVSTAT", True, []),            # via Calculus II
    (["CALC1", "LINALG", "STAT1"], {}, "ADVSTAT", True, []),           # via Linear Algebra
    (["STAT1"], {}, "ADVSTAT", False, ["CALC2"]),                      # tie: the earlier course
    (["PROG1", "PROG2", "LINALG"], {}, "GRAPH", True, []),
    (["PROG1", "PROG2", "CALC1"], {}, "GRAPH", False, ["CALC2"]),
    (["MATH1"], {}, "SEC", False, ["OS"]),                             # OS is closer than Networks
    (["MATH1", "PROG1", "PROG2", "OS"], {}, "SEC", True, []),
    (["MATH1", "NET"], {}, "SEC", True, []),
    (["OS"], {}, "SEC", False, ["MATH1"]),
    # minimum grades
    (["PROG1"], {"PROG1": 55}, "PROG2", False, ["PROG1"]),            # passed, but below 60
    (["PROG1"], {"PROG1": 60}, "PROG2", True, []),                     # exactly the minimum
    (["PROG1"], {"PROG1": 55}, "WEB", True, []),                       # 55 is enough for Web
    (YEAR1 + ["STAT1", "LINALG"], {"STAT1": 52}, "ML", False, ["STAT1"]),
    (["SE"], {"SE": 58}, "FYP1", False, ["SE"]),
    (["SE"], {"SE": 75}, "FYP1", True, []),
]


@pytest.mark.parametrize("completed,grades,course,eligible,missing", ELIGIBILITY_CASES)
def test_eligibility(completed, grades, course, eligible, missing):
    res = rules.check_eligibility(completed, course, grades)
    assert res.eligible is eligible
    assert res.missing == missing
    assert res.trace, "every answer must come with an explanation"


def test_low_grade_is_explained():
    res = rules.check_eligibility(["PROG1"], "PROG2", {"PROG1": 55})
    assert res.low_grades == [("PROG1", 55, 60)]
    assert any("55" in line and "60" in line for line in res.trace)


def test_either_or_group_is_reported_whole():
    res = rules.check_eligibility(["PROG1", "PROG2"], "GRAPH")
    assert res.missing_groups == [("LINALG", "CALC2")]
    assert any("or" in line for line in res.trace)


def test_completed_course_is_not_eligible_again():
    res = rules.check_eligibility(["PROG1"], "PROG1")
    assert res.already_completed and not res.eligible


def test_unknown_completed_ids_are_ignored():
    assert rules.check_eligibility(["PROG1", "NOT_A_COURSE", ""], "DB").eligible
    assert rules.check_eligibility(None, "PROG1").eligible


def test_unknown_target_raises():
    with pytest.raises(KeyError):
        rules.check_eligibility([], "XYZ")


def test_new_student_can_start_with_the_first_year_courses():
    assert set(rules.eligible_courses([])) == {"PROG1", "CALC1", "PHYS1", "MATH1"}


def test_term_offerings_matter():
    # Every first course is offered in Fall only, so a new student has nothing to take in Spring.
    assert rules.eligible_courses([], term="Spring") == []
    assert "PROG2" in rules.eligible_courses(["PROG1"], term="Spring")
    assert "PROG2" not in rules.eligible_courses(["PROG1"], term="Fall")


def test_missing_courses_is_the_backward_closure():
    assert rules.missing_courses([], "SEC") == {"OS", "PROG2", "PROG1", "MATH1"}
    assert rules.missing_courses(["PROG1", "PROG2", "OS"], "SEC") == {"MATH1"}
    assert rules.missing_courses(YEAR1 + ["STAT1", "LINALG"], "ML") == set()


def test_missing_courses_includes_a_retake():
    assert rules.missing_courses(["PROG1"], "OS", {"PROG1": 55}) == {"PROG1", "PROG2"}


# (completed, grades, target, expected number of terms, ignoring offerings and credits)
PLAN_CASES = [
    ([], {}, "PROG1", 1),
    ([], {}, "DSA", 3),
    ([], {}, "AI", 4),
    ([], {}, "SEC", 4),
    ([], {}, "NLP", 5),
    (YEAR1 + ["STAT1"], {}, "ML", 2),
    (YEAR1 + ["STAT1", "LINALG"], {}, "ML", 1),
    (["PROG1"], {"PROG1": 55}, "OS", 3),                   # Programming I has to be retaken first
    (["MATH1", "NET"], {}, "SEC", 1),
]


@pytest.mark.parametrize("completed,grades,target,n_terms", PLAN_CASES)
def test_plan_is_valid_and_shortest(completed, grades, target, n_terms):
    plan = rules.plan_path(completed, target, grades)
    assert plan.n_terms == n_terms
    assert plan.terms[-1] == [target]
    needed = rules.missing_courses(completed, target, grades)
    known = set(completed) - needed                 # retakes no longer count
    for term in plan.terms:                         # requirements always hold in an earlier term
        for c in term:
            assert rules.is_eligible(c, known)
        known |= set(term)
    planned = {c for term in plan.terms for c in term}
    assert planned == needed | {target}             # nothing extra


def test_plan_explains_a_retake():
    plan = rules.plan_path(["PROG1"], "OS", {"PROG1": 55})
    assert any("retaken" in line for line in plan.trace)


def test_plan_for_completed_course_is_empty():
    plan = rules.plan_path(["PROG1"], "PROG1")
    assert plan.already_completed and plan.terms == []


def test_unlocks_and_bottlenecks():
    assert set(rules.unlocks("PROG1")) == {"PROG2", "WEB", "DB"}
    assert rules.unlocks("NLP") == []
    assert rules.bottleneck_score("PROG1") > rules.bottleneck_score("WEB") > 0
    assert rules.bottleneck_score("FYP2") == 0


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
