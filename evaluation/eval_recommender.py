"""Evaluation of the recommender (advisor/recommender.py).

Run alone:   python -m evaluation.eval_recommender
Or all:      python evaluate.py

Ground truth: for every synthetic student, the courses of their hidden
profile type that they have not completed yet ("relevant" in students.json).
The recommender never sees the profile type: it only sees the interests the
student wrote, the courses they completed and their grades.

Leave-one-out: when a student is evaluated, they are removed from the
population the collaborative part searches, so a student can never be their
own "similar student".

Measures
    1. Precision@3 and recall@3 of the hybrid, content-only, collaborative-only
       and interests-only recommenders against popularity and random baselines.
    2. Threshold ablation: precision of the courses actually shown.
    3. Weight sweep: how much the collaborative part should count.
    4. Results by profile type and by year of study (cold start: first-years
       have almost no history).
    5. How many recommendations the student could take next term.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from advisor import Catalogue, Recommender

ROOT = Path(__file__).resolve().parent.parent
K = 3


def load_students() -> list[dict]:
    students = json.loads((ROOT / "data" / "students.json").read_text(encoding="utf-8"))
    return [s for s in students if s["relevant"]]


def precision_recall(recommended: list[str], relevant: set[str]) -> tuple[float, float]:
    hits = len(set(recommended) & relevant)
    return hits / K, hits / min(K, len(relevant))      # recall@K is capped at 1.0


def eligible_next_term(cat: Catalogue, s: dict, term: str = "Spring") -> set[str]:
    """Courses the student could register for next term (AND of either/or groups, minimum grades)."""
    best, pass_grade = s["grades"], cat.program.pass_grade
    out = set()
    for c in cat:
        if c.id in best or term not in c.terms:
            continue
        if all(any(best.get(p, -1) >= max(pass_grade, c.min_grade_for(p, pass_grade)) for p in g)
               for g in c.prereq_groups):
            out.add(c.id)
    return out


def _mean(xs) -> float:
    return round(float(np.mean(xs)), 3) if xs else 0.0


def run(cat: Catalogue) -> dict:
    students = load_students()
    rec = Recommender(cat)
    popularity = [c for c, _ in Counter(c for s in students for c in s["completed"]).most_common()]
    popularity += [c for c in cat.ids() if c not in popularity]
    rng = random.Random(0)

    def method(name: str, **kw):
        def f(s):
            return [r.course for r in rec.recommend(
                s["interests"], s["completed"], s["grades"], k=K, use_threshold=False,
                method=name, exclude_student=s["id"], **kw)]
        return f

    def pop(s):
        return [c for c in popularity if c not in s["completed"]][:K]

    def rand(s):
        return rng.sample([c for c in cat.ids() if c not in s["completed"]], K)

    def score(f, subset=None) -> dict:
        ps, rs = [], []
        for s in subset or students:
            p, r = precision_recall(f(s), set(s["relevant"]))
            ps.append(p)
            rs.append(r)
        return {"precision_at_3": _mean(ps), "recall_at_3": _mean(rs)}

    random_runs = [score(rand) for _ in range(200)]
    res = {
        "n_students": len(students),
        "hybrid": score(method("hybrid")),
        "content_based_with_history": score(method("content")),
        "content_based_interests_only": score(method("content", use_history=False)),
        "collaborative_only": score(method("collaborative")),
        "popularity_baseline": score(pop),
        "random_baseline": {"precision_at_3": _mean([r["precision_at_3"] for r in random_runs]),
                            "recall_at_3": _mean([r["recall_at_3"] for r in random_runs])},
        "settings": {"k_neighbours": rec.k_neighbours, "collab_weight": rec.collab_weight,
                     "interest_share": rec.interest_share, "threshold": rec.threshold},
    }

    # Threshold ablation: precision of the courses actually shown to the student.
    def shown(use_threshold: bool) -> dict:
        n = hits = 0
        for s in students:
            recs = rec.recommend(s["interests"], s["completed"], s["grades"], k=K,
                                 use_threshold=use_threshold, exclude_student=s["id"])
            n += len(recs)
            hits += len({r.course for r in recs} & set(s["relevant"]))
        return {"courses_shown": n, "relevant_shown": hits,
                "precision_of_shown": round(hits / n, 3) if n else 0.0}

    res["threshold_ablation"] = {"threshold": rec.threshold,
                                 "with_threshold": shown(True), "without_threshold": shown(False)}

    # Weight sweep for the collaborative part (0 = content only).
    sweep = []
    original = rec.collab_weight
    for w in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        rec.collab_weight = w
        sweep.append({"collab_weight": w, **score(method("hybrid"))})
    rec.collab_weight = original
    res["weight_sweep"] = sweep

    # By profile type and by year of study.
    res["by_profile_type"] = {
        t: {"students": len(sub := [s for s in students if s["profile_type"] == t]),
            "hybrid": score(method("hybrid"), sub)["precision_at_3"],
            "content": score(method("content"), sub)["precision_at_3"]}
        for t in sorted({s["profile_type"] for s in students})}
    res["by_year"] = {
        str(y): {"students": len(sub := [s for s in students if s.get("year") == y]),
                 "hybrid": score(method("hybrid"), sub)["precision_at_3"],
                 "content": score(method("content"), sub)["precision_at_3"]}
        for y in sorted({s.get("year") for s in students if s.get("year")})}

    # How useful are the recommendations right now: can the student take them next term?
    take_now = total = 0
    filtered_hits = []
    for s in students:
        ok = eligible_next_term(cat, s)
        recs = method("hybrid")(s)
        take_now += sum(c in ok for c in recs)
        total += len(recs)
        if ok:
            only_ok = [r.course for r in rec.recommend(
                s["interests"], s["completed"], s["grades"], k=K, use_threshold=False,
                candidates=ok, exclude_student=s["id"])]
            relevant_ok = set(s["relevant"]) & ok
            if relevant_ok:
                filtered_hits.append(len(set(only_ok) & relevant_ok) / min(K, len(relevant_ok)))
    res["next_term"] = {
        "share_of_recommendations_open_next_term": round(take_now / total, 3) if total else 0.0,
        "recall_at_3_when_limited_to_open_courses": _mean(filtered_hits),
        "students_with_a_relevant_open_course": len(filtered_hits)}
    return {"recommender": res}


def report(res: dict) -> None:
    r = res["recommender"]
    print(f"RECOMMENDER  ({r['n_students']} students, leave-one-out, k={K})")
    for k in ("hybrid", "content_based_with_history", "content_based_interests_only",
              "collaborative_only", "popularity_baseline", "random_baseline"):
        print(f"  {k:30s} P@3 {r[k]['precision_at_3']:.3f}   R@3 {r[k]['recall_at_3']:.3f}")
    t = r["threshold_ablation"]
    print(f"  Threshold {t['threshold']}: precision of shown courses "
          f"{t['with_threshold']['precision_of_shown']:.3f} ({t['with_threshold']['courses_shown']} shown) vs "
          f"{t['without_threshold']['precision_of_shown']:.3f} without ({t['without_threshold']['courses_shown']} shown)")
    print("  Collaborative weight sweep (P@3): " +
          ", ".join(f"{w['collab_weight']}: {w['precision_at_3']:.3f}" for w in r["weight_sweep"]))
    print("  By year (hybrid / content P@3): " +
          ", ".join(f"year {y}: {v['hybrid']:.3f}/{v['content']:.3f}" for y, v in r["by_year"].items()))
    n = r["next_term"]
    print(f"  {n['share_of_recommendations_open_next_term']:.0%} of recommendations can be taken next term; "
          f"recall@3 when limited to open courses {n['recall_at_3_when_limited_to_open_courses']:.3f}")


def make_figures(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = res["recommender"]
    blue, grey = "#2f6fb3", "#b8bfc8"
    names = [("hybrid", "Hybrid"), ("content_based_with_history", "Content +\nhistory"),
             ("content_based_interests_only", "Content,\ninterests only"),
             ("collaborative_only", "Similar\nstudents only"),
             ("popularity_baseline", "Popularity"), ("random_baseline", "Random")]
    vals = [r[k]["precision_at_3"] for k, _ in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.bar([n for _, n in names], vals, color=[blue] + [grey] * (len(names) - 1))
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Precision@3")
    ax.set_title(f"Recommender on {r['n_students']} students (leave-one-out, blue = used in the app)",
                 fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "recommender.png", dpi=200)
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
