"""Evaluation of the reasoning part (advisor/rules.py and advisor/planner.py).

Run alone:   python -m evaluation.eval_rules
Or all:      python evaluate.py

Measures
    1. Rule engine against an independent brute-force oracle on random
       student states (random passed courses and random grades), including
       either/or groups and minimum grades. Target: 100%.
    2. Shortest-path plans (plan_path): every plan must be valid and reach
       the goal.
    3. Graduation planner on every synthetic student: legal plans (term
       offerings, prerequisites, credit limits), share of plans that equal
       the lower bound (provably shortest), and comparison with a baseline
       that schedules courses in plain curriculum order.
    4. What-if: for every student, fail each course of their next term and
       measure how much graduation moves. Gives the courses whose failure
       costs most, which is exactly what a student should be warned about.
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from advisor import Catalogue, Planner, RuleEngine

ROOT = Path(__file__).resolve().parent.parent


def oracle_eligible(cat: Catalogue, passed: dict[str, int], cid: str) -> bool:
    """Eligibility written directly from the catalogue definition, independent of RuleEngine."""
    if cid in passed:
        return False
    pass_grade = cat.program.pass_grade
    c = cat[cid]
    for group in c.prereq_groups:
        ok = False
        for p in group:
            need = max(pass_grade, dict(c.min_grade).get(p, pass_grade))
            if p in passed and passed[p] >= need:
                ok = True
        if not ok:
            return False
    return True


def check_rules(cat: Catalogue, rules: RuleEngine, n_states: int = 300) -> dict:
    rng = random.Random(1)
    ids = cat.ids()
    checks = wrong = 0
    either_or = min_grade_cases = 0
    for _ in range(n_states):
        passed = {c: rng.randint(50, 100) for c in rng.sample(ids, rng.randint(0, len(ids)))}
        for cid in ids:
            expected = oracle_eligible(cat, passed, cid)
            got = rules.check_eligibility(list(passed), cid, passed).eligible
            checks += 1
            wrong += got != expected
            either_or += any(len(g) > 1 for g in cat[cid].prereq_groups)
            min_grade_cases += bool(cat[cid].min_grade)
        # plans: valid order, goal reached
        target = rng.choice(ids)
        plan = rules.plan_path(list(passed), target, passed)
        known = {c: g for c, g in passed.items()
                 if c not in rules.missing_courses(list(passed), target, passed)}
        valid = True
        for term in plan.terms:
            valid &= all(oracle_eligible(cat, known, c) for c in term)
            known.update({c: 100 for c in term})
        valid &= target in known
        checks += 1
        wrong += not valid
    return {"random_checks": checks, "wrong": wrong, "correctness": round(1 - wrong / checks, 4),
            "checks_with_either_or": either_or, "checks_with_min_grade": min_grade_cases}


def plan_is_legal(cat: Catalogue, rules: RuleEngine, planner: Planner, s: dict, plan) -> bool:
    known = set(s["completed"]) - set(plan.retakes)
    grades = {c: g for c, g in s["grades"].items() if c in known}
    limit = planner.credit_limit(s["status"] == "part_time")
    for term in plan.terms:
        season = term.label.split()[0]
        if term.credits > limit:
            return False
        for c in term.courses:
            if season not in cat[c].terms or not rules.is_eligible(c, known, grades):
                return False
        known |= set(term.courses) - set(term.failed)
    return set(plan.needed) <= known and not plan.unreachable


def check_planner(cat: Catalogue, rules: RuleEngine, students: list[dict]) -> dict:
    smart = Planner(cat, rules)
    naive = Planner(cat, rules, priority="curriculum")
    legal = optimal = 0
    terms_smart, terms_naive, gaps = [], [], []
    t0 = time.perf_counter()
    for s in students:
        pt = s["status"] == "part_time"
        p = smart.plan(s["completed"], s["grades"], pt)
        legal += plan_is_legal(cat, rules, smart, s, p)
        optimal += p.optimal
        gaps.append(p.n_terms - p.lower_bound)
        terms_smart.append(p.n_terms)
        terms_naive.append(naive.plan(s["completed"], s["grades"], pt).n_terms)
    ms = (time.perf_counter() - t0) / len(students) * 1000
    n = len(students)
    return {"students": n, "legal_plans": legal, "provably_shortest": optimal,
            "share_provably_shortest": round(optimal / n, 3),
            "mean_gap_to_lower_bound": round(float(np.mean(gaps)), 3),
            "mean_terms_critical_path": round(float(np.mean(terms_smart)), 2),
            "mean_terms_curriculum_order": round(float(np.mean(terms_naive)), 2),
            "students_faster_with_critical_path": int(sum(a < b for a, b in zip(terms_smart, terms_naive))),
            "students_slower_with_critical_path": int(sum(a > b for a, b in zip(terms_smart, terms_naive))),
            "ms_per_plan_both_planners": round(ms, 1)}


def check_what_if(cat: Catalogue, rules: RuleEngine, students: list[dict]) -> dict:
    planner = Planner(cat, rules)
    delays: dict[str, list[int]] = defaultdict(list)
    scenarios = delayed = 0
    for s in students:
        pt = s["status"] == "part_time"
        base = planner.plan(s["completed"], s["grades"], pt)
        if not base.terms:
            continue
        for c in base.terms[0].courses:
            w = planner.what_if(s["completed"], s["grades"], "fail", c, pt)
            delays[c].append(w.delay_terms)
            scenarios += 1
            delayed += w.delay_terms > 0
    by_course = sorted(((c, float(np.mean(d)), len(d)) for c, d in delays.items() if len(d) >= 5),
                       key=lambda t: -t[1])
    return {"scenarios": scenarios, "share_that_delay_graduation": round(delayed / scenarios, 3),
            "most_costly_to_fail": [{"course": c, "name": cat.name(c), "mean_delay_terms": round(m, 2),
                                     "students": n} for c, m, n in by_course[:6]],
            "least_costly_to_fail": [{"course": c, "name": cat.name(c), "mean_delay_terms": round(m, 2),
                                      "students": n} for c, m, n in by_course[-3:]]}


def run(cat: Catalogue) -> dict:
    rules = RuleEngine(cat)
    students = json.loads((ROOT / "data" / "students.json").read_text(encoding="utf-8"))
    res = check_rules(cat, rules)
    res["planner"] = check_planner(cat, rules, students)
    res["what_if"] = check_what_if(cat, rules, students)
    return {"rules": res}


def report(res: dict) -> None:
    r = res["rules"]
    print(f"RULE ENGINE  {r['random_checks']} randomised checks against an oracle, {r['wrong']} wrong "
          f"({r['checks_with_either_or']} with either/or groups, {r['checks_with_min_grade']} with minimum grades)")
    p = r["planner"]
    print(f"PLANNER  {p['legal_plans']}/{p['students']} legal plans, {p['provably_shortest']} provably shortest "
          f"(mean gap to lower bound {p['mean_gap_to_lower_bound']} terms)")
    print(f"  mean terms to graduate: critical path {p['mean_terms_critical_path']} vs curriculum order "
          f"{p['mean_terms_curriculum_order']} (faster for {p['students_faster_with_critical_path']} students, "
          f"slower for {p['students_slower_with_critical_path']})")
    w = r["what_if"]
    print(f"WHAT-IF  {w['scenarios']} 'fail one course next term' scenarios, "
          f"{w['share_that_delay_graduation']:.0%} delay graduation")
    print("  most costly to fail: " + ", ".join(f"{x['name']} (+{x['mean_delay_terms']} terms)"
                                               for x in w["most_costly_to_fail"]))


def make_figures(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = res["rules"]["what_if"]["most_costly_to_fail"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names = [x["name"] for x in w][::-1]
    vals = [x["mean_delay_terms"] for x in w][::-1]
    bars = ax.barh(names, vals, color="#2f6fb3")
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xlabel("Mean delay to graduation (terms)")
    ax.set_title("What-if: failing which course next term costs most", fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "what_if.png", dpi=200)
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
