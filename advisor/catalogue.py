"""Course catalogue: loading and validation.

The catalogue is the shared knowledge of the system. Every other module
(NLP, rules, recommender) reads courses from here, so it is validated once
when it is loaded: unknown prerequisites and cycles are rejected.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Course:
    id: str
    name: str
    level: int
    description: str
    prerequisites: tuple = ()
    aliases: tuple = field(default_factory=tuple)


class Catalogue:
    def __init__(self, courses: list[Course]):
        self.courses = {c.id: c for c in courses}
        if len(self.courses) != len(courses):
            raise ValueError("Duplicate course ids in the catalogue")
        self._validate()

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Catalogue":
        path = Path(path) if path else DATA_DIR / "catalogue.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls([
            Course(id=r["id"], name=r["name"], level=r["level"],
                   description=r["description"],
                   prerequisites=tuple(r.get("prerequisites", [])),
                   aliases=tuple(r.get("aliases", [])))
            for r in raw
        ])

    def _validate(self) -> None:
        for c in self.courses.values():
            for p in c.prerequisites:
                if p not in self.courses:
                    raise ValueError(f"{c.id} lists unknown prerequisite {p}")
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
