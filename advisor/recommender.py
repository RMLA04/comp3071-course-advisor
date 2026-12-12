"""Content-based course recommender.

Courses are represented as TF-IDF vectors of their name and description.
A student is represented in the same vector space by:

    profile = tfidf(interest text) + history_weight * mean(tfidf of completed
              courses with a good grade)

Courses are ranked by cosine similarity to the profile. A minimum-score
threshold stops the system from recommending courses that barely match.
Each recommendation is returned with the terms that produced the match,
which makes the ranking explainable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .catalogue import Catalogue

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
    score: float
    matched_terms: list[str]


class Recommender:
    def __init__(self, catalogue: Catalogue, threshold: float = 0.08,
                 history_weight: float = 0.3, good_grade: int = 80):
        self.cat = catalogue
        self.threshold = threshold
        self.history_weight = history_weight
        self.good_grade = good_grade
        self.ids = catalogue.ids()
        docs = [f"{c.name}. {c.description}" for c in catalogue]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.course_matrix = self.vectorizer.fit_transform(docs)   # rows are L2-normalised
        self.terms = np.array(self.vectorizer.get_feature_names_out())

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
                  candidates=None) -> list[Recommendation]:
        done = set(completed or [])
        p = self.profile_vector(interests, completed, grades, use_history)
        sims = np.asarray(self.course_matrix @ p.T).ravel()
        order = np.argsort(-sims, kind="stable")
        out: list[Recommendation] = []
        for i in order:
            cid = self.ids[i]
            if cid in done or (candidates is not None and cid not in candidates):
                continue
            if use_threshold and sims[i] < self.threshold:
                break
            if not use_threshold and sims[i] <= 0 and len(out) >= k:
                break
            out.append(Recommendation(cid, float(round(sims[i], 3)),
                                      self._matched_terms(i, p)))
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
