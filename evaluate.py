"""Run every evaluation and save the results.

Run:  python evaluate.py
Writes results/results.json and the figures in results/.

Each part of the project has its own evaluation file in evaluation/:
    evaluation/eval_nlp.py          intents, entities, out-of-scope    (Farahnoz)
    evaluation/eval_rules.py        rule engine, planner, what-if      (Ailin)
    evaluation/eval_recommender.py  hybrid recommender                 (Adolat)

Every evaluation file provides:
    run(cat) -> dict              its own section(s) of results.json
    report(res)                   optional: print a summary
    make_figures(res, out_dir)    optional: save its figures
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from advisor import Catalogue

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

MODULES = ["evaluation.eval_nlp", "evaluation.eval_rules", "evaluation.eval_recommender"]


def make_summary_figure(res: dict) -> None:
    """One overview figure: each AI component against its strongest simple baseline."""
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
    names = ["Random", "Popularity", "Content-based", "Hybrid\n(ours)"]
    keys = ["random_baseline", "popularity_baseline", "content_based_with_history", "hybrid"]
    if all(k in r for k in keys):
        bars = axes[1].bar(names, [r[k]["precision_at_3"] for k in keys], color=[grey, grey, grey, blue])
        axes[1].bar_label(bars, fmt="%.2f")
        axes[1].set_ylim(0, 1.1)
        axes[1].set_title(f"Recommender: precision@3 on {r['n_students']} students", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cat = Catalogue.load()
    modules = [importlib.import_module(name) for name in MODULES]
    res: dict = {}
    for module in modules:
        res.update(module.run(cat))

    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for module in modules:
        if hasattr(module, "report"):
            module.report(res)

    try:
        for module in modules:
            if hasattr(module, "make_figures"):
                module.make_figures(res, OUT)
        make_summary_figure(res)
    except ImportError:
        print("matplotlib not installed: figures skipped")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
    