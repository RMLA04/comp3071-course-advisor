"""Logical reasoning about prerequisites.

Knowledge is stored as facts and one Horn rule:

    completed(c)                       fact, from the student profile
    prereq(c, p)                       fact, from the catalogue
    eligible(c) :- for every p with prereq(c, p): completed(p)

Three kinds of inference are implemented on top of this:

* check_eligibility  - applies the rule once and returns the proof
                       (which premises hold, which are missing).
* missing_courses    - backward chaining from a goal course: collects every
                       not-yet-completed ancestor the goal depends on.
* plan_path          - forward chaining to a fixpoint: term by term, derive
                       every course whose prerequisites are already known,
                       until the goal is derived. Because every derivable
                       course is taken as early as possible, the plan uses
                       the minimum number of terms.

Every result carries a human-readable trace, which the interface shows in
the "Why?" panel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalogue import Catalogue


@dataclass
class EligibilityResult:
    course: str
    eligible: bool
    already_completed: bool
    satisfied: list[str]
    missing: list[str]
    trace: list[str] = field(default_factory=list)


@dataclass
class PlanResult:
    target: str
    terms: list[list[str]]          # courses to take in term 1, 2, ...
    already_completed: bool
    trace: list[str] = field(default_factory=list)

    @property
    def n_terms(self) -> int:
        return len(self.terms)


class RuleEngine:
    def __init__(self, catalogue: Catalogue):
        self.cat = catalogue

    # ---- helpers ---------------------------------------------------------
    def _clean(self, completed) -> set[str]:
        """Ignore unknown ids so that bad input cannot break the reasoning."""
        return {c for c in (completed or []) if c in self.cat}

    def _require(self, course: str) -> None:
        if course not in self.cat:
            raise KeyError(f"Unknown course: {course}")

    # ---- single rule application ------------------------------------------
    def check_eligibility(self, completed, course: str) -> EligibilityResult:
        self._require(course)
        done = self._clean(completed)
        prereqs = list(self.cat[course].prerequisites)
        satisfied = [p for p in prereqs if p in done]
        missing = [p for p in prereqs if p not in done]
        name = self.cat.name

        trace = [f"Goal: eligible({course})"]
        if not prereqs:
            trace.append(f"prereq({course}, _) has no facts: the rule body is empty, so it holds")
        for p in prereqs:
            mark = "holds" if p in done else "NOT in the knowledge base"
            trace.append(f"prereq({course}, {p}) -> need completed({p}): {mark}")
        already = course in done
        if already:
            trace.append(f"completed({course}) is already a fact: nothing to enrol in")
        eligible = not missing and not already
        if missing:
            trace.append("Conclusion: NOT eligible, missing " + ", ".join(name(m) for m in missing))
        elif not already:
            trace.append(f"Conclusion: eligible({course}) is derived")
        return EligibilityResult(course, eligible, already, satisfied, missing, trace)

    def eligible_courses(self, completed) -> list[str]:
        done = self._clean(completed)
        return [c.id for c in self.cat
                if c.id not in done and all(p in done for p in c.prerequisites)]

    def unlocks(self, course: str) -> list[str]:
        """Courses that list `course` as a direct prerequisite."""
        self._require(course)
        return [c.id for c in self.cat if course in c.prerequisites]

    # ---- backward chaining ------------------------------------------------
    def missing_courses(self, completed, target: str) -> set[str]:
        """All not-completed courses the target depends on (target excluded)."""
        self._require(target)
        done = self._clean(completed)
        needed: set[str] = set()
        stack = [target]
        while stack:
            goal = stack.pop()
            for p in self.cat[goal].prerequisites:   # sub-goals of this goal
                if p not in done and p not in needed:
                    needed.add(p)
                    stack.append(p)
        return needed

    # ---- forward chaining ---------------------------------------------------
    def plan_path(self, completed, target: str) -> PlanResult:
        self._require(target)
        done = self._clean(completed)
        name = self.cat.name
        if target in done:
            return PlanResult(target, [], True,
                              [f"completed({target}) is already a fact"])

        goals = self.missing_courses(done, target) | {target}
        trace = ["Backward chaining from the goal found the missing courses: "
                 + ", ".join(sorted(name(g) for g in goals))]
        known = set(done)
        terms: list[list[str]] = []
        while target not in known:
            # One forward-chaining round: fire the rule for every goal course
            # whose premises are all known.
            fired = sorted(g for g in goals
                           if g not in known
                           and all(p in known for p in self.cat[g].prerequisites))
            if not fired:       # cannot happen in a validated (acyclic) catalogue
                raise RuntimeError("No rule can fire: the catalogue is inconsistent")
            for g in fired:
                pre = ", ".join(self.cat[g].prerequisites) or "no prerequisites"
                trace.append(f"Term {len(terms) + 1}: derive eligible({g}) from [{pre}]")
            known.update(fired)
            terms.append(fired)
        trace.append(f"Goal {target} reached after {len(terms)} term(s): fixpoint for this goal")
        return PlanResult(target, terms, False, trace)
