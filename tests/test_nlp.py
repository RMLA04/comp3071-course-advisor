import pytest

from advisor import Catalogue, EntityExtractor, IntentClassifier

cat = Catalogue.load()
extractor = EntityExtractor(cat)
classifier = IntentClassifier.from_file(extractor)


@pytest.mark.parametrize("text,targets,completed", [
    ("Can I take Machine Learning?", ["ML"], []),
    ("I finished Programming and Statistics, can I take ML?", ["ML"], ["PROG1", "STAT1"]),
    ("Can I take Web Development after Programming?", ["WEB"], ["PROG1"]),
    ("What is the Data Structures and Algorithms course about?", ["DSA"], []),
    ("can i take machne learning", ["ML"], []),            # typo
    ("What can I take now?", [], []),
])
def test_entities(text, targets, completed):
    e = extractor.extract(text)
    assert e.targets == targets
    assert sorted(e.completed) == sorted(completed)


def test_longest_alias_wins():
    # "algorithms" alone is an alias of DSA, and must not produce a second mention.
    assert extractor.extract("Tell me about data structures and algorithms").targets == ["DSA"]


def test_short_alias_needs_word_boundary():
    # "os" inside "possible" and "ai" inside "explain" are not course mentions.
    assert extractor.extract("Is it possible to explain this?").targets == []


def test_course_names_are_masked():
    assert extractor.extract("Can I take Machine Learning?").masked_text == "Can I take COURSE?"


@pytest.mark.parametrize("text,intent", [
    ("Can I take Machine Learning?", "prereq_check"),
    ("What do I need before Cybersecurity?", "plan_path"),
    ("What can I take now?", "list_eligible"),
    ("Recommend me a course", "recommend"),
    ("What is Data Mining about?", "course_info"),
])
def test_intents_on_clear_questions(text, intent):
    pred = classifier.predict(text)
    assert pred.intent == intent
    assert pred.confidence > 0.5
    assert abs(sum(pred.probabilities.values()) - 1) < 0.01


def test_unrelated_text_has_low_confidence():
    assert classifier.predict("hello there").confidence < 0.4
