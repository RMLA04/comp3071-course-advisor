"""Logical reasoning about prerequisites.

Knowledge is stored as facts and one Horn-style rule per course:

    passed(p, g)                        fact, from the student profile (grade g)
    requires(c, [p1, p2, ...])          fact, from the catalogue: one either/or
                                        group of course c (any one is enough)
    min_grade(c, p, m)                  fact, from the catalogue (default: pass grade)

    eligible(c) :- for every group of c: some p in the group with
                   passed(p, g) and g >= min_grade(c, p)

A course passed with a grade below the minimum for c does not count for c:
the student has to retake it (or pick another option of the group).

Three kinds of inference are implemented on top of this:

* check_eligibility  - applies the rule once and returns the proof: which
                       groups hold, which are missing, which grades are too low.
* missing_courses    - backward chaining from a goal course: collects every
                       course the goal still depends on. For an either/or
                       group it follows the option that needs the fewest
                       extra courses.
* plan_path          - forward chaining to a fixpoint: term by term, derive
                       every needed course whose premises are already known,
                       until the goal is derived. This gives the minimum
                       number of terms when credit limits and term offerings
                       are ignored. advisor/planner.py adds both.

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
    satisfied: list[str]                      # courses that satisfied a requirement
    missing: list[str]                        # one course per unmet requirement (the easiest option)
    trace: list[str] = field(default_factory=list)
    missing_groups: list[tuple] = field(default_factory=list)    # every unmet either/or group
    low_grades: list[tuple] = field(default_factory=list)        # (course, grade, needed)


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
        self.pass_grade = catalogue.program.pass_grade

    # ---- helpers ---------------------------------------------------------
    def _clean(self, completed) -> set[str]:
        """Ignore unknown ids so that bad input cannot break the reasoning."""
        return {c for c in (completed or []) if c in self.cat}

    def _require(self, course: str) -> None:
        if course not in self.cat:
            raise KeyError(f"Unknown course: {course}")

    def needed_grade(self, course: str, prereq: str) -> int:
        return max(self.pass_grade, self.cat[course].min_grade_for(prereq, self.pass_grade))

    def counts_for(self, course: str, prereq: str, done: set[str], grades: dict) -> bool:
        """passed(prereq) with a high enough grade for `course`. Unknown grade = assume enough."""
        if prereq not in done:
            return False
        g = grades.get(prereq)
        return g is None or g >= self.needed_grade(course, prereq)

    def group_holds(self, course: str, group: tuple, done: set[str], grades: dict) -> bool:
        return any(self.counts_for(course, p, done, grades) for p in group)

    def is_eligible(self, course: str, done: set[str], grades: dict | None = None) -> bool:
        """Fast check used by the planner (no trace)."""
        grades = grades or {}
        return all(self.group_holds(course, g, done, grades) for g in self.cat[course].prereq_groups)

    def _option_cost(self, course: str, prereq: str, done: set[str], grades: dict) -> int:
        """How many courses the student still needs before `prereq` counts for `course`."""
        if self.counts_for(course, prereq, done, grades):
            return 0
        return 1 + len(self._closure(prereq, done, grades))

    def best_option(self, course: str, group: tuple, done: set[str], grades: dict) -> str:
        """The option of an either/or group that needs the fewest extra courses."""
        return min(group, key=lambda p: (self._option_cost(course, p, done, grades),
                                         self.cat[p].level, group.index(p)))

    def _closure(self, target: str, done: set[str], grades: dict) -> set[str]:
        needed: set[str] = set()
        stack = [target]
        while stack:
            goal = stack.pop()
            for group in self.cat[goal].prereq_groups:
                if self.group_holds(goal, group, done, grades):
                    continue
                p = self.best_option(goal, group, done, grades)
                if p not in needed:
                    needed.add(p)
                    stack.append(p)
        return needed

    # ---- single rule application ------------------------------------------
    def check_eligibility(self, completed, course: str, grades: dict | None = None) -> EligibilityResult:
        self._require(course)
        done = self._clean(completed)
        grades = grades or {}
        c = self.cat[course]
        name = self.cat.name
        satisfied, missing, missing_groups, low = [], [], [], []

        trace = [f"Goal: eligible({course})"]
        if not c.prereq_groups:
            trace.append(f"{course} has no prerequisites: the rule body is empty, so it holds")
        for group in c.prereq_groups:
            label = group[0] if len(group) == 1 else "(" + " or ".join(group) + ")"
            ok = [p for p in group if self.counts_for(course, p, done, grades)]
            if ok:
                satisfied.append(ok[0])
                detail = f"passed({ok[0]}" + (f", {grades[ok[0]]}" if ok[0] in grades else "") + ")"
                trace.append(f"requires {label}: holds by {detail}")
                continue
            for p in group:
                if p in done and grades.get(p) is not None:
                    need = self.needed_grade(course, p)
                    low.append((p, grades[p], need))
                    trace.append(f"requires {label}: {p} was passed with {grades[p]}, "
                                 f"but {course} needs at least {need}")
            best = self.best_option(course, group, done, grades)
            missing.append(best)
            missing_groups.append(group)
            if len(group) > 1:
                trace.append(f"requires {label}: none holds; easiest option is {best}")
            elif not any(p == best for p, _, _ in low):
                trace.append(f"requires {label}: passed({best}) is NOT in the knowledge base")

        already = course in done
        if already:
            trace.append(f"passed({course}) is already a fact: nothing to enrol in")
        eligible = not missing and not already
        if missing:
            trace.append("Conclusion: NOT eligible, missing " + ", ".join(name(m) for m in missing))
        elif not already:
            trace.append(f"Conclusion: eligible({course}) is derived")
        return EligibilityResult(course, eligible, already, satisfied, missing, trace,
                                 missing_groups, low)

    def eligible_courses(self, completed, grades: dict | None = None, term: str | None = None) -> list[str]:
        """Courses the student can take now (optionally only those offered in `term`)."""
        done = self._clean(completed)
        grades = grades or {}
        return [c.id for c in self.cat
                if c.id not in done and (term is None or term in c.terms)
                and self.is_eligible(c.id, done, grades)]

    def unlocks(self, course: str) -> list[str]:
        """Courses that list `course` as a direct prerequisite (in any either/or group)."""
        self._require(course)
        return self.cat.unlocks(course)

    def bottleneck_score(self, course: str) -> int:
        """How many courses depend on `course`, directly or indirectly."""
        self._require(course)
        seen: set[str] = set()
        stack = [course]
        while stack:
            for d in self.cat.unlocks(stack.pop()):
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return len(seen)

    # ---- backward chaining ------------------------------------------------
    def missing_courses(self, completed, target: str, grades: dict | None = None) -> set[str]:
        """All courses the target still depends on (target excluded).

        Includes completed courses whose grade is too low for the course that
        needs them (they must be retaken)."""
        self._require(target)
        return self._closure(target, self._clean(completed), grades or {})

    # ---- forward chaining ---------------------------------------------------
    def plan_path(self, completed, target: str, grades: dict | None = None) -> PlanResult:
        self._require(target)
        done = self._clean(completed)
        grades = dict(grades or {})
        name = self.cat.name
        if target in done:
            return PlanResult(target, [], True, [f"passed({target}) is already a fact"])

        goals = self.missing_courses(done, target, grades) | {target}
        trace = ["Backward chaining from the goal found the missing courses: "
                 + ", ".join(sorted(name(g) for g in goals))]
        # A course that must be retaken is no longer known as passed.
        retake = goals & done
        known = done - retake
        for r in retake:
            grades.pop(r, None)
            trace.append(f"{name(r)} must be retaken: its grade is too low for the course that needs it")
        terms: list[list[str]] = []
        while target not in known:
            fired = sorted(g for g in goals
                           if g not in known and self.is_eligible(g, known, grades))
            if not fired:       # cannot happen in a validated (acyclic) catalogue
                raise RuntimeError("No rule can fire: the catalogue is inconsistent")
            for g in fired:
                trace.append(f"Term {len(terms) + 1}: derive eligible({g}) from "
                             f"[{self.cat.requirement_text(g)}]")
            known.update(fired)
            terms.append(fired)
        trace.append(f"Goal {target} reached after {len(terms)} term(s): fixpoint for this goal")
        return PlanResult(target, terms, False, trace)
