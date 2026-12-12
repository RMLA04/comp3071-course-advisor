"""Run every evaluation and save the results.

Run:  python evaluate.py
Writes results/results.json and the figures in results/.

Each part of the project has its own evaluation file in evaluation/:
    evaluation/eval_nlp.py          intents, entities      (Farahnoz)
    evaluation/eval_rules.py        rule engine            (Ailin)
    evaluation/eval_recommender.py  recommender            (Adolat)

Every evaluation file provides:
    run(cat) -> dict              its own section(s) of results.json
    report(res)                   optional: print a summary
    make_figures(res, out_dir)    optional: save its figures

Until eval_rules.py and eval_recommender.py exist, the prototype versions
below are used, so results.json always has the "rules" and "recommender"
sections that app.py reads.
"""
from __future__ import annotations

import importlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from advisor import Catalogue, Recommender, RuleEngine

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
K = 3

MODULES = ["evaluation.eval_nlp", "evaluation.eval_rules", "evaluation.eval_recommender"]


# ---- prototype fallbacks (delete once eval_rules / eval_recommender exist) ----
# ---- rule engine ---------------------------------------------------------------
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


# ---- summary figure shown in the app's Evaluation tab -------------------------------
def make_summary_figure(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "intents" not in res or "recommender" not in res:
        return
    blue, grey = "#2f6fb3", "#b8bfc8"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    i = res["intents"]
    names = ["Majority\nclass", "Keyword\nrules", "TF-IDF + LR\n(no masking)", "TF-IDF + LR\n(ours)"]
    keys = ["majority_baseline", "keyword_baseline", "without_course_masking", "logistic_regression"]
    bars = axes[0].bar(names, [i[k]["accuracy"] for k in keys], color=[grey, grey, grey, blue])
    axes[0].bar_label(bars, fmt="%.2f")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title(f"Intent classification: accuracy on {i['n_test']} held-out phrases", fontsize=10)

    r = res["recommender"]
    names = ["Random", "Popularity", "Content-based\n(interests only)", "Content-based\n+ grade history"]
    keys = ["random_baseline", "popularity_baseline", "content_based_interests_only",
            "content_based_with_history"]
    if all(k in r for k in keys):
        bars = axes[1].bar(names, [r[k]["precision_at_3"] for k in keys], color=[grey, grey, blue, blue])
        axes[1].bar_label(bars, fmt="%.2f")
        axes[1].set_ylim(0, 1.1)
        axes[1].set_title(f"Recommender: precision@3 on {r['n_students']} synthetic students", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=200)
    plt.close(fig)


def print_fallback(res: dict) -> None:
    ru = res.get("rules")
    if ru and "random_checks" in ru:
        print(f"RULE ENGINE  {ru['random_checks']} randomised checks, {ru['wrong']} wrong")
    r = res.get("recommender")
    if r and "content_based_with_history" in r:
        print("RECOMMENDER (students: %d)" % r["n_students"])
        for k in ("content_based_with_history", "content_based_interests_only",
                  "popularity_baseline", "random_baseline"):
            print(f"  {k:30s} P@3 {r[k]['precision_at_3']:.3f}   R@3 {r[k]['recall_at_3']:.3f}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cat = Catalogue.load()
    res: dict = {}
    loaded = []
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise                    # a missing package inside the file: show the real error
            print(f"({name} not written yet: using the prototype version)")
            continue
        res.update(module.run(cat))
        loaded.append(module)

    used_fallback = []
    if "rules" not in res:
        res["rules"] = evaluate_rules(cat)
        used_fallback.append("rules")
    if "recommender" not in res:
        res["recommender"] = evaluate_recommender(cat)
        used_fallback.append("recommender")

    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    for module in loaded:
        if hasattr(module, "report"):
            module.report(res)
    if used_fallback:
        print_fallback(res)

    try:
        for module in loaded:
            if hasattr(module, "make_figures"):
                module.make_figures(res, OUT)
        make_summary_figure(res)
    except ImportError:
        print("matplotlib not installed: figures skipped")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
    