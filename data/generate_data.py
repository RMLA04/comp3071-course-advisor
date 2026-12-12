"""Generate the synthetic student dataset (data/students.json).

Each student is drawn from one of four hidden profile types. The type decides
which interest phrases the student writes and which courses they would truly
like (the ground truth used to evaluate the recommender). Noise is added on
purpose: about a third of the students also mention an interest from another
type, and interests are written in everyday words that do not always appear
in the course descriptions.

Run:  python data/generate_data.py          (fixed seed, reproducible)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from advisor.catalogue import Catalogue          # noqa: E402
from advisor.rules import RuleEngine             # noqa: E402

SEED = 3071
N_STUDENTS = 90

PROFILE_TYPES = {
    "ai_data": {
        "interests": ["machine learning", "neural networks", "data analysis", "prediction",
                      "statistics", "chatbots", "working with images", "robots",
                      "patterns in data", "language and text", "forecasting"],
        "likes": ["ML", "DM", "AI", "NLP", "CV", "STAT1", "LINALG"],
    },
    "systems_security": {
        "interests": ["hacking", "privacy", "cryptography", "how hardware works",
                      "the internet", "protocols", "low-level systems", "cloud",
                      "network attacks", "memory and processes"],
        "likes": ["OS", "NET", "SEC", "MATH1"],
    },
    "software_web": {
        "interests": ["websites", "apps", "frontend", "backend", "user interface design",
                      "teamwork on projects", "sql", "testing software",
                      "building applications", "javascript"],
        "likes": ["WEB", "DB", "SE", "PROG1"],
    },
    "theory": {
        "interests": ["proofs", "logic", "puzzles", "algorithm design", "complexity",
                      "graphs", "maths", "problem solving", "combinatorics", "matrices"],
        "likes": ["MATH1", "DSA", "AI", "LINALG"],
    },
}

FIRST_NAMES = ["Aibek", "Aida", "Nurlan", "Meerim", "Timur", "Dana", "Ruslan", "Asel",
               "Bakyt", "Kamila", "Emir", "Zarina", "Daniyar", "Madina", "Arsen", "Elina",
               "Marat", "Saltanat", "Azamat", "Diana", "Ermek", "Gulnara", "Ilyas", "Aruuke"]


def make_student(i: int, rng: random.Random, cat: Catalogue, rules: RuleEngine) -> dict:
    ptype = rng.choice(list(PROFILE_TYPES))
    spec = PROFILE_TYPES[ptype]
    interests = rng.sample(spec["interests"], 3)
    if rng.random() < 0.35:                                   # noise: an off-profile interest
        other = rng.choice([t for t in PROFILE_TYPES if t != ptype])
        interests.append(rng.choice(PROFILE_TYPES[other]["interests"]))
        rng.shuffle(interests)

    # Simulate 0 to 4 finished terms. In each term the student takes 2 or 3
    # eligible courses and prefers the ones they like (weight 3 to 1).
    completed: list[str] = []
    for _ in range(rng.randint(0, 4)):
        options = rules.eligible_courses(completed)
        if not options:
            break
        weights = [3 if c in spec["likes"] else 1 for c in options]
        chosen: list[str] = []
        for _ in range(min(len(options), rng.randint(2, 3))):
            pick = rng.choices(options, weights)[0]
            j = options.index(pick)
            options.pop(j)
            weights.pop(j)
            chosen.append(pick)
        completed.extend(chosen)

    # Students get better grades in courses they like.
    grades = {c: max(50, min(100, round(rng.gauss(86 if c in spec["likes"] else 71, 7))))
              for c in completed}
    return {
        "id": f"S{i:03d}",
        "name": rng.choice(FIRST_NAMES),
        "profile_type": ptype,                      # hidden label, used only for evaluation
        "interests": ", ".join(interests),
        "completed": completed,
        "grades": grades,
        "relevant": [c for c in spec["likes"] if c not in completed],   # ground truth
    }


def main() -> None:
    rng = random.Random(SEED)
    cat = Catalogue.load()
    rules = RuleEngine(cat)
    students = [make_student(i, rng, cat, rules) for i in range(1, N_STUDENTS + 1)]
    out = Path(__file__).resolve().parent / "students.json"
    out.write_text(json.dumps(students, indent=1), encoding="utf-8")
    print(f"Wrote {len(students)} students to {out}")


if __name__ == "__main__":
    main()
