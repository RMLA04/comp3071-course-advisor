import pytest

from advisor import Catalogue, Recommender

cat = Catalogue.load()
rec = Recommender(cat)


def top(interests, **kw):
    return [r.course for r in rec.recommend(interests, **kw)]


def test_security_interests_give_cybersecurity_first():
    assert top("hacking, privacy, cryptography")[0] == "SEC"


def test_web_interests_give_web_development_first():
    assert top("websites, frontend, javascript")[0] == "WEB"


def test_completed_courses_are_never_recommended():
    recs = top("machine learning, neural networks", completed=["ML"])
    assert "ML" not in recs and recs


def test_threshold_blocks_unrelated_interests():
    assert top("cooking, football, travel") == []
    assert len(top("cooking, football, travel", use_threshold=False)) == 3


def test_empty_interests_give_no_recommendation():
    assert top("") == []


def test_every_recommendation_is_explained():
    for r in rec.recommend("data analysis, statistics"):
        assert r.matched_terms and 0 < r.score <= 1


def test_good_grades_shift_the_ranking():
    base = rec.scores("networks", use_history=False)
    with_history = rec.scores("networks", completed=["ML"], grades={"ML": 95})
    assert with_history["CV"] > base["CV"]        # CV is similar to the well-liked ML course


def test_candidates_filter():
    recs = top("machine learning, images", candidates={"STAT1", "LINALG"})
    assert set(recs) <= {"STAT1", "LINALG"}


# ---- hybrid part (similar students) ----------------------------------------------
STUDENTS = [
    {"id": "X1", "name": "Ana", "interests": "hacking, privacy", "completed": ["SEC", "NET"],
     "grades": {"SEC": 95, "NET": 70}},
    {"id": "X2", "name": "Bek", "interests": "hacking, networks", "completed": ["SEC", "IOT"],
     "grades": {"SEC": 90, "IOT": 88}},
    {"id": "X3", "name": "Cai", "interests": "websites, javascript", "completed": ["WEB", "MOBILE"],
     "grades": {"WEB": 92, "MOBILE": 85}},
]
small = Recommender(cat, students=STUDENTS, k_neighbours=2)


def test_neighbours_are_students_with_similar_interests():
    names = [small.students[i]["name"] for _, i in small.neighbours("hacking and cryptography")]
    assert set(names) == {"Ana", "Bek"}


def test_a_student_is_never_their_own_neighbour():
    assert all(small.students[i]["id"] != "X1"
               for _, i in small.neighbours("hacking, privacy", exclude="X1"))


def test_collaborative_scores_come_from_what_neighbours_liked():
    scores, counts, _, n = small.collaborative_scores("hacking")
    assert n == 2 and counts["SEC"] == 2 and scores["SEC"] > scores["WEB"] == 0


def test_hybrid_recommendation_is_explained_by_both_parts():
    r = small.recommend("hacking, privacy", completed=[], k=1)[0]
    assert r.course == "SEC" and r.content_score > 0 and r.similar_students == 2
    assert "similar interests" in r.reason and r.score <= 1


def test_methods_and_unknown_method():
    assert all(r.collab_score == 0 for r in small.recommend("hacking", method="content"))
    assert [r.course for r in small.recommend("hacking", method="collaborative", k=1)] == ["SEC"]
    with pytest.raises(ValueError):
        small.recommend("hacking", method="magic")


def test_no_students_means_content_only():
    empty = Recommender(cat, students=[])
    assert empty.collaborative_scores("hacking")[3] == 0
    assert top("hacking, privacy, cryptography")[0] == empty.recommend("hacking, privacy, cryptography")[0].course


def test_loads_the_real_population_by_default():
    assert len(rec.students) >= 80
