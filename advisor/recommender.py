"""Hybrid course recommender: content-based filtering + similar students.

1. Content-based part. Courses are TF-IDF vectors of their name and
   description. A student is represented in the same vector space by

       profile = tfidf(interest text) + history_weight * mean(tfidf of completed
                 courses with a good grade)

   and every course gets its cosine similarity to the profile.

2. Collaborative part ("students like you took ..."). The student is compared
   with every student in data/students.json. Similarity between two students
   mixes how alike their interests are (cosine of the interest vectors) and
   which electives they chose (Jaccard overlap). For the k most similar
   students, a course counts as liked when they chose it as an elective, or
   when they took it as a core course and scored above their own average.
   The collaborative score of a course is the similarity-weighted share of
   neighbours who liked it.

3. Hybrid score = content score + collab_weight * collaborative score.

A minimum-score threshold stops the system from recommending courses that
barely match. Each recommendation keeps both parts of its score, the terms
that produced the content match and how many similar students liked the
course, so every ranking can be explained.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .catalogue import DATA_DIR, Catalogue

# Everyday words students use that do not appear in formal course
# descriptions. Expanding them is a light form of query expansion.
SYNONYMS = {
    "hacking": "security attacks cryptography",
    "hacker": "security attacks",
    "robots": "intelligent agents",
    "robot": "intelligent agents",
    "apps": "applications",
    "app": "applications",
    "websites": "web websites",
    "website": "web websites",
    "puzzles": "problem solving logic",
    "maths": "mathematics mathematical",
    "math": "mathematics mathematical",
    "pictures": "image images",
    "photos": "image images",
    "images": "image",
    "chatbot": "chatbots language text",
    "ai": "artificial intelligence intelligent",
    "internet": "internet networks protocols",
    "coding": "programming coding software",
    "forecasting": "prediction regression",
    "predictions": "prediction",
}


@dataclass
class Recommendation:
    course: str
    score: float                       # hybrid score (content + collab_weight * collaborative)
    matched_terms: list[str]
    content_score: float = 0.0
    collab_score: float = 0.0
    similar_students: int = 0          # neighbours who liked this course
    neighbours: int = 0                # neighbours considered
    similar_names: list[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        parts = []
        if self.matched_terms:
            parts.append("matches your interests: " + ", ".join(self.matched_terms))
        if self.similar_students:
            parts.append(f"{self.similar_students} of {self.neighbours} students with similar "
                         f"interests liked it")
        return "; ".join(parts) or "general match"


class Recommender:
    def __init__(self, catalogue: Catalogue, threshold: float = 0.08,
                 history_weight: float = 0.3, good_grade: int = 80,
                 students: list[dict] | None = None, k_neighbours: int = 10,
                 collab_weight: float = 0.25, interest_share: float = 0.7):
        self.cat = catalogue
        self.threshold = threshold
        self.history_weight = history_weight
        self.good_grade = good_grade
        self.k_neighbours = k_neighbours
        self.collab_weight = collab_weight
        self.interest_share = interest_share       # weight of interests vs electives in student similarity
        self.ids = catalogue.ids()
        docs = [f"{c.name}. {c.description}" for c in catalogue]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.course_matrix = self.vectorizer.fit_transform(docs)   # rows are L2-normalised
        self.terms = np.array(self.vectorizer.get_feature_names_out())
        self.set_students(self._load_students() if students is None else students)

    # ---- the student population (collaborative part) -------------------------
    @staticmethod
    def _load_students() -> list[dict]:
        path = DATA_DIR / "students.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def set_students(self, students: list[dict]) -> None:
        self.students = [s for s in students if s.get("completed") is not None]
        self._student_vecs = (np.vstack([self.profile_vector(s.get("interests", ""), use_history=False)
                                         for s in self.students])
                              if self.students else np.zeros((0, len(self.terms))))
        self._liked = [self._liked_courses(s) for s in self.students]
        self._electives = [{c for c in s["completed"] if c in self.cat and self.cat[c].type == "elective"}
                           for s in self.students]

    def _liked_courses(self, s: dict) -> set[str]:
        """Courses a student liked, judged only from what is observable (choices and grades)."""
        grades = s.get("grades", {})
        mean = float(np.mean(list(grades.values()))) if grades else 0.0
        liked = set()
        for c in s["completed"]:
            if c not in self.cat:
                continue
            if self.cat[c].type == "elective" or grades.get(c, 0) >= mean + 5:
                liked.add(c)
        return liked

    def neighbours(self, interests: str, completed=None, exclude: str | None = None):
        """The k most similar students as (similarity, student index), best first."""
        if not self.students:
            return []
        p = self.profile_vector(interests, use_history=False)
        interest_sim = (self._student_vecs @ p.T).ravel()
        mine = {c for c in (completed or []) if c in self.cat and self.cat[c].type == "elective"}
        out = []
        for i, s in enumerate(self.students):
            if exclude is not None and s.get("id") == exclude:
                continue
            theirs = self._electives[i]
            jac = len(mine & theirs) / len(mine | theirs) if (mine or theirs) else 0.0
            sim = self.interest_share * interest_sim[i] + (1 - self.interest_share) * jac
            if sim > 0:
                out.append((float(sim), i))
        out.sort(key=lambda t: -t[0])
        return out[: self.k_neighbours]

    def collaborative_scores(self, interests: str, completed=None, exclude: str | None = None):
        """Similarity-weighted share of similar students who liked each course (0 to 1)."""
        nbrs = self.neighbours(interests, completed, exclude)
        total = sum(sim for sim, _ in nbrs)
        scores = dict.fromkeys(self.ids, 0.0)
        counts = dict.fromkeys(self.ids, 0)
        names: dict[str, list[str]] = {c: [] for c in self.ids}
        if total == 0:
            return scores, counts, names, 0
        for sim, i in nbrs:
            for c in self._liked[i]:
                scores[c] += sim / total
                counts[c] += 1
                names[c].append(self.students[i].get("name", ""))
        return scores, counts, names, len(nbrs)

    # ---- building the student vector -------------------------------------
    @staticmethod
    def expand(text: str) -> str:
        words = text.lower().replace(",", " ").split()
        extra = [SYNONYMS[w] for w in words if w in SYNONYMS]
        return text + " " + " ".join(extra)

    def profile_vector(self, interests: str, completed=None, grades=None,
                       use_history: bool = True):
        vec = self.vectorizer.transform([self.expand(interests or "")]).toarray()
        if use_history and completed:
            grades = grades or {}
            liked = [self.ids.index(c) for c in completed
                     if c in self.cat and grades.get(c, 0) >= self.good_grade]
            if liked:
                history = np.asarray(self.course_matrix[liked].mean(axis=0))
                vec = vec + self.history_weight * history
        return normalize(vec)          # an all-zero profile stays all-zero

    # ---- ranking -------------------------------------------------------------
    def scores(self, interests: str, completed=None, grades=None,
               use_history: bool = True) -> dict[str, float]:
        p = self.profile_vector(interests, completed, grades, use_history)
        sims = np.asarray(self.course_matrix @ p.T).ravel()
        return dict(zip(self.ids, sims.round(4).tolist()))

    def recommend(self, interests: str, completed=None, grades=None, k: int = 3,
                  use_threshold: bool = True, use_history: bool = True,
                  candidates=None, method: str = "hybrid",
                  exclude_student: str | None = None) -> list[Recommendation]:
        """Top-k courses. method: "hybrid" (default), "content" or "collaborative".

        candidates: optional set of course ids to choose from (for example only
        the courses the student is eligible for). exclude_student: leave this
        student id out of the neighbours (used in leave-one-out evaluation).
        """
        if method not in ("hybrid", "content", "collaborative"):
            raise ValueError(f"unknown method {method!r}")
        done = set(completed or [])
        p = self.profile_vector(interests, completed, grades, use_history)
        content = np.asarray(self.course_matrix @ p.T).ravel()
        if method == "content":
            collab, counts, names, n_nbrs = dict.fromkeys(self.ids, 0.0), {}, {}, 0
        else:
            collab, counts, names, n_nbrs = self.collaborative_scores(interests, completed,
                                                                       exclude_student)
        col = np.array([collab[c] for c in self.ids])
        if method == "content":
            total = content
        elif method == "collaborative":
            total = col
        else:
            total = content + self.collab_weight * col
        order = np.argsort(-total, kind="stable")
        out: list[Recommendation] = []
        for i in order:
            cid = self.ids[i]
            if cid in done or (candidates is not None and cid not in candidates):
                continue
            if use_threshold and total[i] < self.threshold:
                break
            if not use_threshold and total[i] <= 0 and len(out) >= k:
                break
            out.append(Recommendation(
                cid, float(round(min(1.0, total[i]), 3)), self._matched_terms(i, p),
                content_score=float(round(content[i], 3)), collab_score=float(round(col[i], 3)),
                similar_students=counts.get(cid, 0), neighbours=n_nbrs,
                similar_names=names.get(cid, [])[:3]))
            if len(out) == k:
                break
        return out

    def _matched_terms(self, course_index: int, profile, top: int = 4) -> list[str]:
        """Terms that contribute most to the cosine score of this course."""
        row = np.asarray(self.course_matrix[course_index].todense()).ravel()
        contrib = row * profile.ravel()
        best = np.argsort(-contrib)[: top * 2]
        picked: list[str] = []
        for j in best:
            if contrib[j] <= 0:
                break
            term = self.terms[j]
            # skip a unigram that is already covered by a chosen bigram, and vice versa
            if any(term in t.split() or t in term.split() for t in picked):
                continue
            picked.append(term)
            if len(picked) == top:
                break
        return picked
