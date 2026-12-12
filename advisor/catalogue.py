"""Course catalogue: loading and validation.

The catalogue is the shared knowledge of the system. Every other module
(NLP, rules, recommender, planner) reads courses from here, so it is
validated once when it is loaded.

Prerequisite format in data/catalogue.json
------------------------------------------
"prerequisites" is a list of requirements that must ALL hold. Each entry is
either a course id ("CALC1") or a list of ids of which ANY one is enough
(["CALC2", "LINALG"]). So

    "prerequisites": ["PROG2", ["LINALG", "CALC2"]]

means: Programming II AND (Linear Algebra OR Calculus II).

"min_grade" maps a prerequisite id to the lowest grade (percent) that counts
for this course, e.g. {"PROG1": 60}. Without an entry the programme pass
grade applies (data/program.json, "pass_grade").

For each course the loader provides:
    prereq_groups  tuple of tuples, one inner tuple per requirement (AND of ORs)
    prerequisites  every course id that appears in prereq_groups, flattened.
                   Use it for the course graph and for display, not to decide
                   eligibility: with an either/or group it lists both options.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TERMS = ("Fall", "Spring")
COURSE_TYPES = ("core", "elective")


@dataclass(frozen=True)
class Course:
    id: str
    name: str
    level: int                                # year of study, 1 to 4
    description: str
    prerequisites: tuple = ()                 # flattened ids, see module docstring
    aliases: tuple = field(default_factory=tuple)
    code: str = ""                            # UCA-style code, e.g. "COMP 3071"
    credits: int = 6
    terms: tuple = TERMS                      # terms in which the course is offered
    type: str = "core"                        # "core" or "elective"
    track: str = ""                           # e.g. "ai_data", "systems", "software"
    prereq_groups: tuple = ()                 # ((id,), (id_a, id_b), ...) AND of ORs
    min_grade: tuple = ()                     # ((prereq_id, grade), ...)

    def min_grade_for(self, prereq: str, default: int = 50) -> int:
        """Lowest grade in `prereq` that counts towards this course."""
        return dict(self.min_grade).get(prereq, default)

    @property
    def offered(self) -> str:
        return " and ".join(self.terms) if len(self.terms) < 2 else "Fall and Spring"


@dataclass(frozen=True)
class Program:
    name: str = "BSc Computer Science"
    terms: tuple = TERMS
    max_credits_per_term: int = 30
    part_time_max_credits_per_term: int = 18
    pass_grade: int = 50
    electives_required: int = 4
    max_major_credits_per_term: int = 24          # the rest of the load is general education
    part_time_max_major_credits_per_term: int = 12

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Program":
        path = Path(path) if path else DATA_DIR / "program.json"
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(name=raw.get("name", cls.name),
                   terms=tuple(raw.get("terms", TERMS)),
                   max_credits_per_term=raw.get("max_credits_per_term", 30),
                   part_time_max_credits_per_term=raw.get("part_time_max_credits_per_term", 18),
                   pass_grade=raw.get("pass_grade", 50),
                   electives_required=raw.get("electives_required", 4),
                   max_major_credits_per_term=raw.get("max_major_credits_per_term", 24),
                   part_time_max_major_credits_per_term=raw.get("part_time_max_major_credits_per_term", 12))


def _groups(raw_prereqs: list) -> tuple:
    """["A", ["B", "C"]] -> (("A",), ("B", "C"))"""
    return tuple((p,) if isinstance(p, str) else tuple(p) for p in raw_prereqs)


def _flatten(groups: tuple) -> tuple:
    seen: list[str] = []
    for g in groups:
        for p in g:
            if p not in seen:
                seen.append(p)
    return tuple(seen)


def course_from_dict(r: dict) -> Course:
    groups = _groups(r.get("prerequisites", []))
    return Course(
        id=r["id"], name=r["name"], level=r["level"], description=r["description"],
        prerequisites=_flatten(groups),
        aliases=tuple(r.get("aliases", [])),
        code=r.get("code", ""),
        credits=r.get("credits", 6),
        terms=tuple(r.get("terms", TERMS)),
        type=r.get("type", "core"),
        track=r.get("track", ""),
        prereq_groups=groups,
        min_grade=tuple(sorted(r.get("min_grade", {}).items())),
    )


class Catalogue:
    def __init__(self, courses: list[Course], program: Program | None = None):
        self.courses = {c.id: c for c in courses}
        if len(self.courses) != len(courses):
            raise ValueError("Duplicate course ids in the catalogue")
        self.program = program or Program()
        self._validate()

    @classmethod
    def load(cls, path: str | Path | None = None,
             program_path: str | Path | None = None) -> "Catalogue":
        path = Path(path) if path else DATA_DIR / "catalogue.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls([course_from_dict(r) for r in raw], Program.load(program_path))

    # ---- validation -----------------------------------------------------------
    def _validate(self) -> None:
        for c in self.courses.values():
            if not c.prereq_groups and c.prerequisites:      # built in code, old style
                object.__setattr__(c, "prereq_groups", tuple((p,) for p in c.prerequisites))
            for group in c.prereq_groups:
                if not group:
                    raise ValueError(f"{c.id} has an empty either/or group")
                for p in group:
                    if p not in self.courses:
                        raise ValueError(f"{c.id} lists unknown prerequisite {p}")
                    if p == c.id:
                        raise ValueError(f"{c.id} lists itself as a prerequisite")
            for p, grade in c.min_grade:
                if p not in c.prerequisites:
                    raise ValueError(f"{c.id} sets a minimum grade for {p}, which is not a prerequisite")
                if not 0 <= grade <= 100:
                    raise ValueError(f"{c.id}: minimum grade for {p} must be 0 to 100")
            for t in c.terms:
                if t not in TERMS:
                    raise ValueError(f"{c.id} is offered in unknown term {t!r}")
            if not c.terms:
                raise ValueError(f"{c.id} is not offered in any term")
            if c.type not in COURSE_TYPES:
                raise ValueError(f"{c.id} has unknown type {c.type!r}")
            if c.credits <= 0:
                raise ValueError(f"{c.id} must have positive credits")
        # Depth-first search for cycles: a prerequisite graph must be a DAG.
        state: dict[str, int] = {}

        def visit(cid: str) -> None:
            if state.get(cid) == 1:
                raise ValueError(f"Prerequisite cycle through {cid}")
            if state.get(cid) == 2:
                return
            state[cid] = 1
            for p in self.courses[cid].prerequisites:
                visit(p)
            state[cid] = 2

        for cid in self.courses:
            visit(cid)

    # ---- access ---------------------------------------------------------------
    def __getitem__(self, cid: str) -> Course:
        return self.courses[cid]

    def __contains__(self, cid: str) -> bool:
        return cid in self.courses

    def __iter__(self):
        return iter(self.courses.values())

    def __len__(self) -> int:
        return len(self.courses)

    def ids(self) -> list[str]:
        return list(self.courses)

    def name(self, cid: str) -> str:
        return self.courses[cid].name

    def names(self, cids) -> list[str]:
        return [self.name(c) for c in cids]

    def core(self) -> list[str]:
        return [c.id for c in self if c.type == "core"]

    def electives(self) -> list[str]:
        return [c.id for c in self if c.type == "elective"]

    def offered_in(self, term: str) -> list[str]:
        return [c.id for c in self if term in c.terms]

    def unlocks(self, cid: str) -> list[str]:
        """Courses that list `cid` as a prerequisite (directly)."""
        return [c.id for c in self if cid in c.prerequisites]

    def requirement_text(self, cid: str) -> str:
        """Readable prerequisites, e.g. 'Programming II and (Linear Algebra or Calculus II)'."""
        c = self.courses[cid]
        parts = []
        for group in c.prereq_groups:
            names = []
            for p in group:
                n = self.name(p)
                g = dict(c.min_grade).get(p)
                names.append(f"{n} (at least {g}%)" if g else n)
            parts.append(names[0] if len(names) == 1 else "(" + " or ".join(names) + ")")
        return " and ".join(parts) or "no prerequisites"
