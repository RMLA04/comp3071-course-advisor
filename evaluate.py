"""Evaluate every AI component against simple baselines.

Run:  python evaluate.py
Prints the results and saves them to results/results.json, together with
two figures used in the report.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from advisor import Catalogue, EntityExtractor, IntentClassifier, Recommender, RuleEngine
from advisor.nlp import INTENTS, keyword_baseline, load_phrases

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
K = 3


# ---- 1. intent classifier ---------------------------------------------------
def evaluate_intents(cat: Catalogue) -> dict:
    extractor = EntityExtractor(cat)
    x_train, y_train = load_phrases(ROOT / "data" / "intents_train.json")
    x_test, y_test = load_phrases(ROOT / "data" / "intents_test.json")
    clf = IntentClassifier(extractor).fit(x_train, y_train)

    def score(pred):
        return {"accuracy": round(accuracy_score(y_test, pred), 3),
                "macro_f1": round(f1_score(y_test, pred, average="macro", zero_division=0), 3)}

    pred = clf.predict_many(x_test)
    majority = Counter(y_train).most_common(1)[0][0]
    cv = cross_val_score(clf.model, clf._prepare(x_train), y_train, scoring="accuracy",
                         cv=StratifiedKFold(5, shuffle=True, random_state=0))
    # Ablation: the same model without replacing course names by the COURSE token.
    raw = IntentClassifier(extractor)
    raw._prepare = lambda texts: list(texts)
    raw.fit(x_train, y_train)

    errors = [{"text": t, "true": y, "predicted": p}
              for t, y, p in zip(x_test, y_test, pred) if y != p]
    return {
        "n_train": len(x_train), "n_test": len(x_test),
        "logistic_regression": score(pred),
        "without_course_masking": score(raw.predict_many(x_test)),
        "keyword_baseline": score([keyword_baseline(t) for t in x_test]),
        "majority_baseline": score([majority] * len(x_test)),
        "cv5_accuracy_train": round(float(cv.mean()), 3),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=INTENTS).tolist(),
        "labels": INTENTS,
        "errors": errors,
    }


# ---- 2. entity extraction ------------------------------------------------------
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
]


def evaluate_entities(cat: Catalogue) -> dict:
    ex = EntityExtractor(cat)
    failures = []
    for text, targets, completed in ENTITY_CASES:
        e = ex.extract(text)
        if e.targets != targets or sorted(e.completed) != sorted(completed):
            failures.append({"text": text, "got_targets": e.targets, "got_completed": e.completed})
    n = len(ENTITY_CASES)
    return {"cases": n, "correct": n - len(failures),
            "accuracy": round((n - len(failures)) / n, 3), "failures": failures}


# ---- 3. rule engine ---------------------------------------------------------------
def evaluate_rules(cat: Catalogue) -> dict:
    """Check the engine against an independent brute-force oracle on random states."""
    rules = RuleEngine(cat)
    rng = random.Random(1)
    ids = cat.ids()
    checks = wrong = 0
    for _ in range(300):
        completed = set(rng.sample(ids, rng.randint(0, len(ids))))
        for cid in ids:
            # Oracle for eligibility, written directly from the definition.
            expected = cid not in completed and set(cat[cid].prerequisites) <= completed
            checks += 1
            wrong += rules.check_eligibility(completed, cid).eligible != expected
        # Oracle for plans: a plan is valid if every course is taken after its prerequisites.
        target = rng.choice(ids)
        plan = rules.plan_path(completed, target)
        known = set(completed)
        valid = True
        for term in plan.terms:
            valid &= all(set(cat[c].prerequisites) <= known for c in term)
            known |= set(term)
        valid &= target in known
        checks += 1
        wrong += not valid
    return {"random_checks": checks, "wrong": wrong,
            "correctness": round(1 - wrong / checks, 4)}


# ---- 4. recommender ------------------------------------------------------------------
def precision_recall(recommended: list[str], relevant: set[str]) -> tuple[float, float]:
    hits = len(set(recommended) & relevant)
    return hits / K, hits / min(K, len(relevant))      # recall@K is capped at 1.0


def evaluate_recommender(cat: Catalogue) -> dict:
    students = json.loads((ROOT / "data" / "students.json").read_text(encoding="utf-8"))
    students = [s for s in students if s["relevant"]]
    rec = Recommender(cat)
    popularity = [c for c, _ in Counter(c for s in students for c in s["completed"]).most_common()]
    popularity += [c for c in cat.ids() if c not in popularity]
    rng = random.Random(0)

    def run(method) -> dict:
        ps, rs = [], []
        for s in students:
            p, r = precision_recall(method(s), set(s["relevant"]))
            ps.append(p)
            rs.append(r)
        return {"precision_at_3": round(float(np.mean(ps)), 3),
                "recall_at_3": round(float(np.mean(rs)), 3)}

    def content(use_history: bool):
        return lambda s: [r.course for r in rec.recommend(
            s["interests"], s["completed"], s["grades"], k=K,
            use_threshold=False, use_history=use_history)]

    def pop(s):
        return [c for c in popularity if c not in s["completed"]][:K]

    def rand(s):
        return rng.sample([c for c in cat.ids() if c not in s["completed"]], K)

    random_runs = [run(rand) for _ in range(200)]
    results = {
        "n_students": len(students),
        "content_based_with_history": run(content(True)),
        "content_based_interests_only": run(content(False)),
        "popularity_baseline": run(pop),
        "random_baseline": {
            "precision_at_3": round(float(np.mean([r["precision_at_3"] for r in random_runs])), 3),
            "recall_at_3": round(float(np.mean([r["recall_at_3"] for r in random_runs])), 3)},
    }

    # Threshold ablation: precision of the courses actually shown to the student.
    def shown_precision(use_threshold: bool) -> dict:
        shown = hits = 0
        for s in students:
            recs = rec.recommend(s["interests"], s["completed"], s["grades"], k=K,
                                 use_threshold=use_threshold)
            shown += len(recs)
            hits += len({r.course for r in recs} & set(s["relevant"]))
        return {"courses_shown": shown, "relevant_shown": hits,
                "precision_of_shown": round(hits / shown, 3)}

    results["threshold_ablation"] = {"threshold": rec.threshold,
                                     "with_threshold": shown_precision(True),
                                     "without_threshold": shown_precision(False)}
    by_type = {}
    for t in sorted({s["profile_type"] for s in students}):
        sub = [s for s in students if s["profile_type"] == t]
        ps = [precision_recall(content(True)(s), set(s["relevant"]))[0] for s in sub]
        by_type[t] = {"students": len(sub), "precision_at_3": round(float(np.mean(ps)), 3)}
    results["by_profile_type"] = by_type
    return results


# ---- figures -------------------------------------------------------------------------
def make_figures(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, grey = "#2f6fb3", "#b8bfc8"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    i = res["intents"]
    names = ["Majority\nclass", "Keyword\nrules", "TF-IDF + LR\n(no masking)", "TF-IDF + LR\n(ours)"]
    keys = ["majority_baseline", "keyword_baseline", "without_course_masking", "logistic_regression"]
    vals = [i[k]["accuracy"] for k in keys]
    bars = axes[0].bar(names, vals, color=[grey, grey, grey, blue])
    axes[0].bar_label(bars, fmt="%.2f")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Intent classification: accuracy on 50 held-out phrases", fontsize=10)

    r = res["recommender"]
    names = ["Random", "Popularity", "Content-based\n(interests only)", "Content-based\n+ grade history"]
    keys = ["random_baseline", "popularity_baseline", "content_based_interests_only",
            "content_based_with_history"]
    vals = [r[k]["precision_at_3"] for k in keys]
    bars = axes[1].bar(names, vals, color=[grey, grey, blue, blue])
    axes[1].bar_label(bars, fmt="%.2f")
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title(f"Recommender: precision@3 on {r['n_students']} synthetic students", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=200)
    plt.close(fig)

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
    fig.savefig(OUT / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cat = Catalogue.load()
    res = {"intents": evaluate_intents(cat), "entities": evaluate_entities(cat),
           "rules": evaluate_rules(cat), "recommender": evaluate_recommender(cat)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    try:
        make_figures(res)
    except ImportError:
        print("matplotlib not installed: figures skipped")

    i, r = res["intents"], res["recommender"]
    print("INTENT CLASSIFIER (test phrases: %d)" % i["n_test"])
    for k in ("logistic_regression", "without_course_masking", "keyword_baseline", "majority_baseline"):
        print(f"  {k:26s} accuracy {i[k]['accuracy']:.3f}   macro-F1 {i[k]['macro_f1']:.3f}")
    print(f"  5-fold CV accuracy on the training phrases: {i['cv5_accuracy_train']:.3f}")
    for e in i["errors"]:
        print(f"  error: '{e['text']}'  true={e['true']}  predicted={e['predicted']}")
    e = res["entities"]
    print(f"ENTITY EXTRACTION  {e['correct']}/{e['cases']} cases correct")
    for f in e["failures"]:
        print("  failure:", f)
    ru = res["rules"]
    print(f"RULE ENGINE  {ru['random_checks']} randomised checks, {ru['wrong']} wrong")
    print("RECOMMENDER (students: %d)" % r["n_students"])
    for k in ("content_based_with_history", "content_based_interests_only",
              "popularity_baseline", "random_baseline"):
        print(f"  {k:30s} P@3 {r[k]['precision_at_3']:.3f}   R@3 {r[k]['recall_at_3']:.3f}")
    print("  threshold ablation:", r["threshold_ablation"])
    print("  by profile type:", r["by_profile_type"])
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
