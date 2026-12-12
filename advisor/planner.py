"""Graduation planner and what-if simulator.

The planner turns the rule engine's single-course reasoning into a full
term-by-term plan to graduation under realistic constraints:

* goal: every core course plus the required number of electives
  (data/program.json), including any course whose grade is too low and
  must be retaken;
* each course runs only in its terms (Fall and/or Spring);
* a credit limit per term (lower for part-time students);
* a course can be taken only after its requirements hold (either/or groups
  and minimum grades, checked by RuleEngine).

Search method: forward chaining with critical-path list scheduling. Term by
term, the planner derives every course that is eligible and offered, then
fills the credit budget in priority order. The priority is the length of the
longest chain of still-needed courses that depend on the course (its
"critical path"), so bottleneck courses such as Programming II are never
postponed. The result is compared with a lower bound (the longest chain
ignoring credits, or total credits divided by the limit), so the trace says
whether the plan is provably the shortest.

What-if analysis replans with one change (fail a course, drop a course,
skip a term, switch to part-time) and reports the new graduation term and
every course that moved, with the chain of reasons.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .catalogue import Catalogue
from .rules import RuleEngine

MAX_TERMS = 16


def term_sequence(start: str, n: int) -> list[str]:
    """term_sequence("Spring 2027", 3) -> ["Spring 2027", "Fall 2027", "Spring 2028"]"""
    season, year = start.split()
    year = int(year)
    out = []
    for _ in range(n):
        out.append(f"{season} {year}")
        if season == "Spring":
            season = "Fall"
        else:
            season, year = "Spring", year + 1
    return out


@dataclass
class PlanTerm:
    label: str
    courses: list[str]
    credits: int
    failed: list[str] = field(default_factory=list)      # attempted but failed (what-if)
    note: str = ""


@dataclass
class GraduationPlan:
    terms: list[PlanTerm]
    needed: list[str]                    # courses still needed at the start
    electives: list[str]                 # electives counted towards the degree
    retakes: list[str]                   # passed courses whose grade is too low for a later course
    unreachable: list[str]
    credit_limit: int
    lower_bound: int
    trace: list[str] = field(default_factory=list)
    elective_choice: str = "none"        # none | preferred | only_fastest | interests | fastest

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    @property
    def graduation_term(self) -> str | None:
        return self.terms[-1].label if self.terms and not self.unreachable else None

    @property
    def optimal(self) -> bool:
        return self.n_terms == self.lower_bound

    def term_of(self, course: str) -> str | None:
        for t in self.terms:
            if course in t.courses and course not in t.failed:
                return t.label
        return None


@dataclass
class WhatIfResult:
    scenario: str
    before: GraduationPlan
    after: GraduationPlan
    moved: list[tuple]                   # (course, term before, term after)
    trace: list[str] = field(default_factory=list)

    @property
    def delay_terms(self) -> int:
        return self.after.n_terms - self.before.n_terms


class Planner:
    def __init__(self, catalogue: Catalogue, rules: RuleEngine | None = None,
                 start_term: str = "Spring 2027", priority: str = "critical_path"):
        """priority: "critical_path" (default) or "curriculum" (year order only, a baseline)."""
        if priority not in ("critical_path", "curriculum"):
            raise ValueError(f"unknown priority {priority!r}")
        self.cat = catalogue
        self.rules = rules or RuleEngine(catalogue)
        self.start_term = start_term
        self.priority = priority
        self._order = {c.id: i for i, c in enumerate(catalogue)}

    # ---- what the student still needs ------------------------------------------
    def credit_limit(self, part_time: bool = False) -> int:
        p = self.cat.program
        return p.part_time_max_major_credits_per_term if part_time else p.max_major_credits_per_term

    def _core_needed(self, done: set[str], grades: dict) -> set[str]:
        needed: set[str] = set()
        for cid in self.cat.core():
            if cid not in done:
                needed |= {cid} | self.rules.missing_courses(done, cid, grades)
        return needed

    def _with_electives(self, base: set[str], electives, done: set[str], grades: dict) -> set[str]:
        needed = set(base)
        for e in electives:
            needed |= {e} | self.rules.missing_courses(done, e, grades)
        return needed

    def _electives_counted(self, done: set[str], needed: set[str]) -> set[str]:
        return {c for c in done | needed if self.cat[c].type == "elective"}

    def required_courses(self, completed, grades=None, preferred_electives=None, limit=None,
                         interest_scores: dict | None = None):
        """(needed courses, electives counted, retakes) for graduation.

        Electives: those already passed or forced by a core course count first.
        With preferred_electives the student's own order is followed. Otherwise
        every combination of the remaining electives is tried: the shortest plan
        wins, then (with interest_scores, e.g. from the recommender) the
        combination that matches the student's interests best, then the fewest
        credits."""
        done = {c for c in (completed or []) if c in self.cat}
        grades = grades or {}
        self.last_choice = "none"
        needed = self._core_needed(done, grades)
        n_missing = self.cat.program.electives_required - len(self._electives_counted(done, needed))
        options = [c for c in self.cat.electives() if c not in done and c not in needed]
        pref = [c for c in (preferred_electives or []) if c in options]
        if n_missing > 0 and pref:
            self.last_choice = "preferred"
            for e in pref + [c for c in options if c not in pref]:
                if len(self._electives_counted(done, needed)) >= self.cat.program.electives_required:
                    break
                needed = self._with_electives(needed, [e], done, grades)
        elif n_missing > 0:
            from itertools import combinations
            limit = limit or self.credit_limit()
            scores = interest_scores or {}
            best = None
            keys = []
            for combo in combinations(options, min(n_missing, len(options))):
                cand = self._with_electives(needed, combo, done, grades)
                terms, unreachable = self._schedule(done, grades, cand, limit)
                key = (bool(unreachable), len(terms), -round(sum(scores.get(c, 0.0) for c in combo), 4),
                       sum(self.cat[c].credits for c in cand), sum(self.cat[c].level for c in combo))
                keys.append(key)
                if best is None or key < best[0]:
                    best = (key, cand)
            needed = best[1]
            fastest = [k for k in keys if k[:2] == best[0][:2]]
            self.last_choice = ("only_fastest" if len(fastest) == 1
                                else "interests" if scores else "fastest")
        retakes = sorted(needed & done, key=self._order.get)
        electives = sorted(self._electives_counted(done, needed), key=self._order.get)
        return needed, electives, retakes

    def _chain_lengths(self, needed: set[str]) -> dict[str, int]:
        """Longest chain of needed courses that starts at each course (itself included)."""
        memo: dict[str, int] = {}

        def length(c: str) -> int:
            if c not in memo:
                memo[c] = 1 + max((length(d) for d in self.cat.unlocks(c) if d in needed), default=0)
            return memo[c]

        return {c: length(c) for c in needed}

    # ---- scheduling -------------------------------------------------------------
    def _schedule(self, done: set[str], grades: dict, needed: set[str], limit: int,
                  constraints: dict | None = None, start: str | None = None,
                  cap: bool = True) -> tuple[list[PlanTerm], list[str]]:
        constraints = constraints or {}
        labels = term_sequence(start or self.start_term, MAX_TERMS)
        known = set(done) - needed                       # retakes no longer count as passed
        grades = {c: g for c, g in grades.items() if c in known}
        chain = self._chain_lengths(needed)
        terms: list[PlanTerm] = []
        for i, label in enumerate(labels):
            if needed <= known:
                break
            season = label.split()[0]
            rule = constraints.get(i, {})
            if rule.get("skip"):
                terms.append(PlanTerm(label, [], 0, note=rule.get("note", "no courses this term")))
                continue
            ready = [c for c in needed - known
                     if season in self.cat[c].terms and c not in rule.get("exclude", set())
                     and self.rules.is_eligible(c, known, grades)]
            if self.priority == "critical_path":
                ready.sort(key=lambda c: (-chain[c], self.cat[c].type != "core",
                                          self.cat[c].level, self._order[c]))
            else:
                ready.sort(key=lambda c: (self.cat[c].level, self._order[c]))
            taken, credits = [], 0
            for c in ready:
                if not cap or credits + self.cat[c].credits <= limit:
                    taken.append(c)
                    credits += self.cat[c].credits
            failed = [c for c in taken if c in rule.get("fail", set())]
            terms.append(PlanTerm(label, taken, credits, failed, rule.get("note", "")))
            known |= set(taken) - set(failed)
        unreachable = sorted(needed - known, key=self._order.get)
        while terms and not terms[-1].courses and not unreachable:      # no empty tail
            terms.pop()
        return terms, unreachable

    def plan(self, completed, grades=None, part_time: bool = False, preferred_electives=None,
             constraints: dict | None = None, start: str | None = None,
             interest_scores: dict | None = None) -> GraduationPlan:
        done = {c for c in (completed or []) if c in self.cat}
        grades = dict(grades or {})
        limit = self.credit_limit(part_time)
        needed, electives, retakes = self.required_courses(done, grades, preferred_electives, limit,
                                                           interest_scores)
        terms, unreachable = self._schedule(done, grades, needed, limit, constraints, start)

        # Lower bound: longest chain with no credit limit, or total credits / limit.
        free, _ = self._schedule(done, grades, needed, limit, None, start, cap=False)
        total = sum(self.cat[c].credits for c in needed)
        lower = max(len(free), math.ceil(total / limit)) if needed else 0

        name = self.cat.name
        trace = [f"Goal: graduate = all {len(self.cat.core())} core courses + "
                 f"{self.cat.program.electives_required} electives"]
        trace.append(f"Still needed: {len(needed)} courses, {total} credits"
                     + (f" (including retakes: {', '.join(name(r) for r in retakes)})" if retakes else ""))
        trace.append(f"Electives counted: {', '.join(name(e) for e in electives) or 'none yet'}")
        trace.append(f"Credit limit per term: {limit} ({'part-time' if part_time else 'full-time'}, "
                     f"major courses only)")
        for t in terms:
            if t.courses:
                line = f"{t.label}: " + ", ".join(name(c) for c in t.courses) + f" ({t.credits} credits)"
                if t.failed:
                    line += " | failed: " + ", ".join(name(c) for c in t.failed)
            else:
                line = f"{t.label}: {t.note or 'nothing can be taken (offerings or prerequisites)'}"
            trace.append(line)
        if unreachable:
            trace.append("Cannot be scheduled within the horizon: " + ", ".join(name(c) for c in unreachable))
        elif needed:
            trace.append(f"Lower bound: {lower} terms (longest prerequisite chain with term offerings, "
                         f"or credits / limit). Plan: {len(terms)} terms"
                         + (" = provably the shortest." if len(terms) == lower else "."))
        else:
            trace.append("Every graduation requirement is already met.")
        return GraduationPlan(terms, sorted(needed, key=self._order.get), electives, retakes,
                              unreachable, limit, lower, trace, self.last_choice)

    # ---- what-if ------------------------------------------------------------------
    def what_if(self, completed, grades=None, kind: str = "fail", course: str | None = None,
                part_time: bool = False, preferred_electives=None, term_index: int = 0,
                interest_scores: dict | None = None) -> WhatIfResult:
        """kind: "fail" | "drop" | "skip_term" | "part_time"."""
        done = {c for c in (completed or []) if c in self.cat}
        grades = dict(grades or {})
        before = self.plan(done, grades, part_time, preferred_electives, interest_scores=interest_scores)
        name = self.cat.name
        trace: list[str] = []

        if kind in ("fail", "drop"):
            if course not in self.cat:
                raise KeyError(f"Unknown course: {course}")
            when = next((i for i, t in enumerate(before.terms) if course in t.courses), None)
            if course in done and kind == "fail":
                # "What if I had failed it": it is no longer passed.
                after = self.plan(done - {course}, {c: g for c, g in grades.items() if c != course},
                                  part_time, preferred_electives, interest_scores=interest_scores)
                scenario = f"had not passed {name(course)}"
                trace.append(f"Remove passed({course}) from the knowledge base and replan")
            elif when is None:
                scenario = f"{kind} {name(course)}"
                trace.append(f"{name(course)} is not in your plan, so nothing changes")
                after = before
            else:
                label = before.terms[when].label
                rule = {"fail": {course}} if kind == "fail" else {"exclude": {course}}
                rule["note"] = f"{kind} {name(course)}"
                after = self.plan(done, grades, part_time, preferred_electives, {when: rule}, interest_scores=interest_scores)
                verb = "fail" if kind == "fail" else "drop"
                scenario = f"{verb} {name(course)} in {label}"
                trace.append(f"Assume you {verb} {name(course)} in {label}: it still counts as needed")
                nxt = [c.id for c in self.cat if course in c.prerequisites and c.id in after.needed]
                again = after.term_of(course)
                if again:
                    offered = self.cat[course].offered
                    trace.append(f"{name(course)} runs in {offered} only, so the next chance is {again}")
                if nxt:
                    trace.append(f"Courses that need it wait: {', '.join(name(c) for c in nxt)}")
        elif kind == "skip_term":
            label = term_sequence(self.start_term, term_index + 1)[-1]
            after = self.plan(done, grades, part_time, preferred_electives,
                              {term_index: {"skip": True, "note": "term off"}}, interest_scores=interest_scores)
            scenario = f"take {label} off"
            trace.append(f"No courses in {label}; everything else is replanned")
        elif kind == "part_time":
            after = self.plan(done, grades, True, preferred_electives, interest_scores=interest_scores)
            scenario = "switch to part-time"
            trace.append(f"Credit limit drops from {before.credit_limit} to {after.credit_limit} per term")
        else:
            raise ValueError(f"unknown what-if kind {kind!r}")

        moved = []
        for c in after.needed:
            b, a = before.term_of(c), after.term_of(c)
            if b != a:
                moved.append((c, b, a))
        delay = after.n_terms - before.n_terms
        trace.append(f"Graduation: {before.graduation_term} -> {after.graduation_term} "
                     + (f"({delay} term{'s' if abs(delay) != 1 else ''} later)" if delay > 0
                        else "(no delay)" if delay == 0 else f"({-delay} terms earlier)"))
        return WhatIfResult(scenario, before, after, moved, trace)
