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
