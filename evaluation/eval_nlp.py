"""Evaluation of the language-understanding part (advisor/nlp.py).

Run alone:   python -m evaluation.eval_nlp
Or all:      python evaluate.py

Measures
    1. Intent classifier on the held-out test phrases, against baselines.
    2. Model comparison: four classifiers, with and without character n-grams,
       by 5-fold cross-validation on the training phrases.
    3. Ablations: what course masking and character n-grams each add.
    4. Out-of-scope detection: off-topic messages must fall below the
       router's confidence threshold, real questions must stay above it.
    5. Entity extraction on hand-labelled sentences.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from advisor import Catalogue, EntityExtractor, IntentClassifier
from advisor.nlp import INTENTS, keyword_baseline, load_phrases

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.40          # same value as CONFIDENCE_THRESHOLD in advisor/router.py
CV = StratifiedKFold(5, shuffle=True, random_state=0)

# Messages the advisor should NOT try to answer.
OFF_TOPIC = [
    "hello there", "hi", "what's the weather", "how are you today", "tell me a joke",
    "who won the football match", "what time is it", "I am hungry",
    "thanks, bye", "what is your name", "play some music", "lol",
]

ENTITY_CASES = [
    ("Can I take Machine Learning?", ["ML"], []),
    ("I finished Programming and Statistics, can I take ML?", ["ML"], ["PROG1", "STAT1"]),
    ("What do I need before Cybersecurity?", ["SEC"], []),
    ("Can I take Web Development after Programming?", ["WEB"], ["PROG1"]),
    ("Tell me about NLP", ["NLP"], []),
    ("I passed Linear Algebra, can I take Computer Vision?", ["CV"], ["LINALG"]),
    ("can i take machne learning", ["ML"], []),
    ("What is the Data Structures and Algorithms course about?", ["DSA"], []),
    ("Having completed Databases, am I eligible for Data Mining?", ["DM"], ["DB"]),
    ("What can I take now?", [], []),
    ("How do I reach natural language processing?", ["NLP"], []),
    ("I took Operating Systems. Can I enrol in Computer Networks?", ["NET"], ["OS"]),
    ("Is the AI course open to me?", ["AI"], []),
    ("describe cyber security", ["SEC"], []),
    ("What comes before Software Engineering?", ["SE"], []),
    ("Can I take AI and ML together?", ["AI", "ML"], []),
    ("I did Statistics, can I take Data Mining?", ["DM"], ["STAT1"]),
    ("what is web dev about", ["WEB"], []),
    ("prereqs for cyber security", ["SEC"], []),
    ("I finished Discrete Maths, what can I take?", [], ["MATH1"]),
]


def _score(y_true, y_pred) -> dict:
    return {"accuracy": round(accuracy_score(y_true, y_pred), 3),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3)}


def _features(chars: bool):
    word = ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))
    if not chars:
        return FeatureUnion([word])
    return FeatureUnion([word, ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                                        sublinear_tf=True))])


CLASSIFIERS = {
    "Logistic regression": lambda: LogisticRegression(C=10, max_iter=2000),
    "Linear SVM": lambda: LinearSVC(),
    "Naive Bayes": lambda: ComplementNB(),
}


def evaluate_intents(cat: Catalogue) -> dict:
    extractor = EntityExtractor(cat)
    x_train, y_train = load_phrases(ROOT / "data" / "intents_train.json")
    x_test, y_test = load_phrases(ROOT / "data" / "intents_test.json")
    clf = IntentClassifier(extractor).fit(x_train, y_train)
    pred = clf.predict_many(x_test)
    majority = Counter(y_train).most_common(1)[0][0]
    prepared_train = clf._prepare(x_train)
    prepared_test = clf._prepare(x_test)

    # 1. Model comparison (cross-validation on train, then accuracy on test).
    models = []
    for name, make in CLASSIFIERS.items():
        for chars in (False, True):
            pipe = Pipeline([("f", _features(chars)), ("c", make())])
            cv = cross_val_score(pipe, prepared_train, y_train, cv=CV, scoring="accuracy")
            pipe.fit(prepared_train, y_train)
            models.append({"model": name, "features": "word + char" if chars else "word",
                           "cv5_accuracy": round(float(cv.mean()), 3),
                           "test_accuracy": round(accuracy_score(y_test, pipe.predict(prepared_test)), 3)})

    # 2. Ablations of our own model.
    no_mask = IntentClassifier(extractor)
    no_mask._prepare = lambda texts: list(texts)
    no_mask.fit(x_train, y_train)
    no_chars = IntentClassifier(extractor, use_chars=False).fit(x_train, y_train)
    cv_ours = cross_val_score(clf.model, prepared_train, y_train, cv=CV, scoring="accuracy")

    # 3. Out-of-scope detection.
    off_conf = {t: round(clf.predict(t).confidence, 3) for t in OFF_TOPIC}
    in_conf = [clf.predict(t).confidence for t in x_test]
    out_of_scope = {
        "threshold": THRESHOLD,
        "off_topic_rejected": sum(c < THRESHOLD for c in off_conf.values()),
        "off_topic_total": len(OFF_TOPIC),
        "real_questions_accepted": sum(c >= THRESHOLD for c in in_conf),
        "real_questions_total": len(x_test),
        "off_topic_confidence": off_conf,
    }

    errors = [{"text": t, "true": y, "predicted": p}
              for t, y, p in zip(x_test, y_test, pred) if y != p]
    return {
        "n_train": len(x_train), "n_test": len(x_test),
        "logistic_regression": _score(y_test, pred),
        "without_course_masking": _score(y_test, no_mask.predict_many(x_test)),
        "without_char_ngrams": _score(y_test, no_chars.predict_many(x_test)),
        "keyword_baseline": _score(y_test, [keyword_baseline(t) for t in x_test]),
        "majority_baseline": _score(y_test, [majority] * len(x_test)),
        "cv5_accuracy_train": round(float(cv_ours.mean()), 3),
        "model_comparison": models,
        "out_of_scope": out_of_scope,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=INTENTS).tolist(),
        "labels": INTENTS,
        "top_features": {i: clf.top_features(i, 6) for i in INTENTS},
        "errors": errors,
    }


def evaluate_entities(cat: Catalogue) -> dict:
    ex = EntityExtractor(cat)
    failures = []
    for text, targets, completed in ENTITY_CASES:
        e = ex.extract(text)
        if e.targets != targets or sorted(e.completed) != sorted(completed):
            failures.append({"text": text, "expected_targets": targets, "got_targets": e.targets,
                             "expected_completed": completed, "got_completed": e.completed})
    n = len(ENTITY_CASES)
    return {"cases": n, "correct": n - len(failures),
            "accuracy": round((n - len(failures)) / n, 3), "failures": failures}


# ---- the three functions the runner (evaluate.py) calls ----------------------
def run(cat: Catalogue) -> dict:
    return {"intents": evaluate_intents(cat), "entities": evaluate_entities(cat)}


def report(res: dict) -> None:
    i, e = res["intents"], res["entities"]
    print(f"INTENT CLASSIFIER  (train {i['n_train']} phrases, test {i['n_test']} phrases)")
    for k in ("logistic_regression", "without_char_ngrams", "without_course_masking",
              "keyword_baseline", "majority_baseline"):
        print(f"  {k:24s} accuracy {i[k]['accuracy']:.3f}   macro-F1 {i[k]['macro_f1']:.3f}")
    print(f"  5-fold CV accuracy on the training phrases: {i['cv5_accuracy_train']:.3f}")
    print("  Model comparison (5-fold CV on train / accuracy on test):")
    for m in i["model_comparison"]:
        print(f"    {m['model']:20s} {m['features']:12s} CV {m['cv5_accuracy']:.3f}   test {m['test_accuracy']:.3f}")
    o = i["out_of_scope"]
    print(f"  Out-of-scope: {o['off_topic_rejected']}/{o['off_topic_total']} off-topic messages rejected, "
          f"{o['real_questions_accepted']}/{o['real_questions_total']} real questions accepted "
          f"(threshold {o['threshold']})")
    for err in i["errors"]:
        print(f"  error: '{err['text']}'  true={err['true']}  predicted={err['predicted']}")
    print(f"ENTITY EXTRACTION  {e['correct']}/{e['cases']} cases correct")
    for f in e["failures"]:
        print("  failure:", f)


def make_figures(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    i = res["intents"]
    blue, grey = "#2f6fb3", "#b8bfc8"

    # Confusion matrix.
    cm = np.array(i["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(INTENTS)), INTENTS, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
    for a in range(len(INTENTS)):
        for b in range(len(INTENTS)):
            ax.text(b, a, cm[a, b], ha="center", va="center",
                    color="white" if cm[a, b] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title("Intent confusion matrix (test set)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Model comparison (cross-validated accuracy).
    models = i["model_comparison"]
    labels = [f"{m['model']}\n{m['features']}" for m in models]
    vals = [m["cv5_accuracy"] for m in models]
    colors = [blue if (m["model"] == "Logistic regression" and m["features"] == "word + char")
              else grey for m in models]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bars = ax.bar(labels, vals, color=colors)
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_title("Intent classifier: model comparison (blue = used in the app)", fontsize=10)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "nlp_models.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    res = run(Catalogue.load())
    report(res)
    try:
        make_figures(res, out)
    except ImportError:
        print("matplotlib not installed: figures skipped")
        