"""Generate the synthetic student dataset (data/students.json).

Students are simulated term by term through the real catalogue, so every
profile is one that could actually happen at the university:

* Each student starts in a Fall term and has finished 1 to 7 terms
  (years 1 to 4). The snapshot is taken after Fall 2026, so the next term
  is Spring 2027.
* In each term the student registers only for courses that are offered in
  that term (Fall or Spring) and whose prerequisites they have passed with
  the required minimum grade. Either/or prerequisites are respected.
* Full-time students take 3 or 4 courses a term, part-time students 2.
  Failed core courses are retaken first, then core courses in curriculum
  order, then electives that match the student's interests.
* Grades depend on a hidden ability, on whether the student likes the
  course, and on how well they did in its prerequisites. A grade below the
  pass grade is a fail, so some students fail and retake courses.
* Each student belongs to one hidden profile type, which decides the
  interests they write and the courses they would truly like. About a third
  also mention an interest from another type, and interests are written in
  everyday words that do not always appear in course descriptions.

Output fields per student:
    id, name, year, status, profile_type (hidden, evaluation only), interests,
    completed (passed courses), grades (best passing grade per completed course),
    failed (failed and not yet passed), retaken (failed once, later passed),
    history (every term with the grade of every attempt),
    next_term, relevant (ground truth for the recommender: liked, not completed).

Run:  python data/generate_data.py          (fixed seed, reproducible)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from advisor.catalogue import Catalogue          # noqa: E402

SEED = 3071
N_STUDENTS = 120
SNAPSHOT_YEAR = 2026            # the last finished term is Fall 2026
YEAR_WEIGHTS = {1: 0.30, 2: 0.27, 3: 0.23, 4: 0.20}   # smaller cohorts in later years
PART_TIME_SHARE = 0.12

PROFILE_TYPES = {
    "ai_data": {
        "interests": ["machine learning", "neural networks", "data analysis", "prediction",
                      "statistics", "chatbots", "working with images", "robots",
                      "patterns in data", "language and text", "forecasting"],
        "likes": ["ML", "AI", "DS", "DM", "NLP", "CV", "ADVSTAT", "STAT1", "LINALG"],
    },
    "systems_security": {
        "interests": ["hacking", "privacy", "cryptography", "how hardware works",
                      "the internet", "protocols", "low-level systems", "smart devices",
                      "network attacks", "memory and processes"],
        "likes": ["OS", "NET", "SEC", "ARCH", "DLD", "IOT", "MATH1"],
    },
    "software_web": {
        "interests": ["websites", "apps", "frontend", "backend", "user interface design",
                      "teamwork on projects", "sql", "testing software",
                      "building applications", "javascript", "games"],
        "likes": ["WEB", "DB", "SE", "OOP", "MOBILE", "GRAPH", "PROG2"],
    },
    "theory": {
        "interests": ["proofs", "logic", "puzzles", "algorithm design", "complexity",
                      "graphs", "maths", "problem solving", "combinatorics", "matrices"],
        "likes": ["MATH1", "DSA", "DAA", "LINALG", "AI", "ADVSTAT", "CALC2"],
    },
}

# Names common among UCA students (Kyrgyzstan, Tajikistan, Kazakhstan).
FIRST_NAMES = ["Aibek", "Aida", "Nurlan", "Meerim", "Timur", "Dana", "Ruslan", "Asel",
               "Bakyt", "Kamila", "Emir", "Zarina", "Daniyar", "Madina", "Arsen", "Elina",
               "Marat", "Saltanat", "Azamat", "Diana", "Ermek", "Gulnara", "Ilyas", "Aruuke",
               "Farrukh", "Nilufar", "Firuz", "Shahzoda", "Alisher", "Mehrona", "Daler",
               "Parvina", "Suhrob", "Malika", "Zhanibek", "Aigerim", "Yerlan", "Dinara"]


class Simulator:
    def __init__(self, cat: Catalogue, rng: random.Random):
        self.cat = cat
        self.rng = rng
        self.pass_grade = cat.program.pass_grade
        # curriculum order: year first, then Fall before Spring, then catalogue order
        self.order = {c.id: i for i, c in enumerate(
            sorted(cat, key=lambda c: (c.level, c.terms[0] != "Fall")))}

    # ---- eligibility (same rule the advisor uses: AND of either/or groups) ----
    def eligible(self, cid: str, best: dict[str, int], term: str) -> bool:
        c = self.cat[cid]
        if term not in c.terms or best.get(cid, -1) >= self.pass_grade:
            return False
        for group in c.prereq_groups:
            if not any(best.get(p, -1) >= max(self.pass_grade, c.min_grade_for(p, self.pass_grade))
                       for p in group):
                return False
        return True

    # ---- one student ----------------------------------------------------------
    def grade(self, cid: str, ability: float, likes: list[str], best: dict[str, int]) -> int:
        c = self.cat[cid]
        prereq = [best[p] for p in c.prerequisites if p in best]
        prereq_effect = 0.35 * (sum(prereq) / len(prereq) - 74) if prereq else 0.0
        difficulty = 2.5 * (c.level - 1)                 # later courses are a little harder
        g = 71 + 9 * ability + (6 if cid in likes else 0) + prereq_effect - difficulty
        g += self.rng.gauss(0, 8)
        return max(25, min(100, round(g)))

    def choose(self, options: list[str], failed: set[str], likes: list[str],
               year: int, n: int) -> list[str]:
        """Retakes first, then core in curriculum order, then liked electives."""
        retakes = sorted((c for c in options if c in failed), key=self.order.get)
        core = sorted((c for c in options if c not in failed and self.cat[c].type == "core"
                       and self.cat[c].level <= year), key=self.order.get)
        electives = [c for c in options if self.cat[c].type == "elective" and c not in failed]
        self.rng.shuffle(electives)
        electives.sort(key=lambda c: c not in likes)      # liked electives first (stable)
        picked = (retakes + core)[:n]
        if len(picked) < n and year >= 2:
            # roughly one elective a term from year 2, more if the core is done
            picked += electives[: n - len(picked)]
        return picked

    def student(self, i: int) -> dict:
        rng = self.rng
        ptype = rng.choice(list(PROFILE_TYPES))
        spec = PROFILE_TYPES[ptype]
        interests = rng.sample(spec["interests"], 3)
        if rng.random() < 0.35:                                   # noise: an off-profile interest
            other = rng.choice([t for t in PROFILE_TYPES if t != ptype])
            interests.append(rng.choice(PROFILE_TYPES[other]["interests"]))
            rng.shuffle(interests)

        year = rng.choices(list(YEAR_WEIGHTS), list(YEAR_WEIGHTS.values()))[0]
        part_time = rng.random() < PART_TIME_SHARE
        ability = rng.gauss(0, 1)
        likes = spec["likes"]
        start = SNAPSHOT_YEAR - (year - 1)
        n_terms = 2 * (year - 1) + 1                              # finished terms up to Fall 2026

        best: dict[str, int] = {}
        failed: set[str] = set()
        retaken: set[str] = set()
        history = []
        for t in range(n_terms):
            term = "Fall" if t % 2 == 0 else "Spring"
            cal_year = start + (t + 1) // 2
            study_year = t // 2 + 1
            n = 2 if part_time else rng.choice([3, 4, 4])
            options = [c.id for c in self.cat if self.eligible(c.id, best, term)]
            taken = self.choose(options, failed, likes, study_year, n)
            results = {}
            for cid in taken:
                g = self.grade(cid, ability, likes, best)
                results[cid] = g
                if g >= self.pass_grade:
                    if cid in failed:
                        failed.discard(cid)
                        retaken.add(cid)
                    best[cid] = max(g, best.get(cid, 0))
                else:
                    failed.add(cid)
            history.append({"term": f"{term} {cal_year}", "grades": results})

        completed = sorted(best, key=self.order.get)
        return {
            "id": f"S{i:03d}",
            "name": rng.choice(FIRST_NAMES),
            "year": year,
            "status": "part_time" if part_time else "full_time",
            "profile_type": ptype,                    # hidden label, used only for evaluation
            "interests": ", ".join(interests),
            "completed": completed,
            "grades": {c: best[c] for c in completed},
            "failed": sorted(failed, key=self.order.get),
            "retaken": sorted(retaken, key=self.order.get),
            "history": history,
            "next_term": f"Spring {SNAPSHOT_YEAR + 1}",
            "relevant": [c for c in likes if c not in best],   # ground truth
        }


def main() -> None:
    rng = random.Random(SEED)
    sim = Simulator(Catalogue.load(), rng)
    students = [sim.student(i) for i in range(1, N_STUDENTS + 1)]
    out = Path(__file__).resolve().parent / "students.json"
    out.write_text(json.dumps(students, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(students)} students to {out}")


if __name__ == "__main__":
    main()
