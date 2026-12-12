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


# ---- added: out-of-scope detection, data hygiene, robustness ------------------
import json
from pathlib import Path

from advisor.nlp import INTENTS, load_phrases

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize("text", [
    "what's the weather", "how are you today", "tell me a joke", "who won the football match",
])
def test_off_topic_messages_have_low_confidence(text):
    # Below the router's 0.40 threshold, so the advisor asks for clarification.
    assert classifier.predict(text).confidence < 0.4


def test_almost_every_test_phrase_is_confident_enough():
    # At least 90% of the held-out questions must pass the router's 0.40 threshold (now 65/70 = 93%).
    # A few informal ones may fall just below it: the advisor then asks to rephrase,
    # which is safe. 100% would force us to tune the model on the test set.
    texts, _ = load_phrases(DATA / "intents_test.json")
    accepted = sum(classifier.predict(t).confidence >= 0.4 for t in texts)
    assert accepted / len(texts) >= 0.90


def test_train_and_test_phrases_do_not_overlap():
    def norm(s):
        return "".join(ch for ch in s.lower() if ch.isalnum() or ch == " ").strip()
    train, _ = load_phrases(DATA / "intents_train.json")
    test, _ = load_phrases(DATA / "intents_test.json")
    assert not {norm(t) for t in train} & {norm(t) for t in test}


def test_training_data_is_balanced():
    data = json.loads((DATA / "intents_train.json").read_text(encoding="utf-8"))
    assert set(data) == set(INTENTS)
    assert len({len(v) for v in data.values()}) == 1


@pytest.mark.parametrize("text,intent", [
    # None of these phrases is in the training data.
    ("nlp prereqs pls", "plan_path"),
    ("r u sure i can take databases now?", "prereq_check"),
    ("suggst me smth to study", "recommend"),          # typo
    ("whats open for me rn", "list_eligible"),
    ("plz explain what os is", "course_info"),
])
def test_intents_on_informal_questions(text, intent):
    assert classifier.predict(text).intent == intent


@pytest.mark.parametrize("text,intent", [
    # New intents. None of these phrases is in the training data.
    ("when do i finish my bachelor if i keep this pace", "plan_graduation"),
    ("plan the semesters I have left", "plan_graduation"),
    ("what if i fail linear algebra this spring", "what_if"),
    ("suppose I drop OOP, what breaks?", "what_if"),
])
def test_new_intents(text, intent):
    assert classifier.predict(text).intent == intent


def test_top_features_are_readable_words():
    feats = classifier.top_features("plan_path")
    assert feats and all("__" not in f for f in feats)
    