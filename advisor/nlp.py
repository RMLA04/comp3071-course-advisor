"""Language understanding: intent classification and entity extraction.

Intent classification
    TF-IDF features (word unigrams and bigrams) + multinomial logistic
    regression. Before vectorising, every course mention is replaced with the
    token COURSE, so the model learns the shape of a question ("can I take
    COURSE") and not individual course names. This lets it generalise to
    courses that never appeared in the training phrases.

    Character n-grams (2 to 5 letters, inside word boundaries) are added next
    to the word n-grams. They make the model robust to typos and word forms it
    has not seen ("enrol" / "enroll" / "enrolling").

Out-of-scope detection
    A softmax always picks some intent, even for "what's the weather". So the
    confidence is multiplied by the share of the message's words that occur in
    the training vocabulary. Off-topic messages get a low confidence and the
    router asks for clarification instead of guessing.

Entity extraction
    Course names are found by alias matching, with fuzzy matching as a
    fallback for typos. Each mention is then labelled as *completed*
    ("I finished Programming ...") or *target* ("... can I take Machine
    Learning?") from the nearest cue word before it.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .catalogue import Catalogue, DATA_DIR

INTENTS = ["prereq_check", "recommend", "course_info", "plan_path", "list_eligible",
           "plan_graduation", "what_if"]

COMPLETED_CUES = {"finished", "passed", "completed", "done", "did", "took", "taken",
                  "after", "have", "got", "with", "know"}
TARGET_CUES = {"take", "enrol", "enroll", "register", "join", "study", "for", "into",
               "to", "before", "about", "is", "in", "do", "does", "of", "reach",
               "unlock", "describe", "need", "requirements", "prerequisites"}


@dataclass
class Entities:
    targets: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    masked_text: str = ""


class EntityExtractor:
    def __init__(self, catalogue: Catalogue):
        self.cat = catalogue
        pairs = []
        for c in catalogue:
            for alias in {c.name.lower(), *[a.lower() for a in c.aliases]}:
                pairs.append((alias, c.id))
        # Longest alias first, so "data structures and algorithms" wins over "algorithms".
        pairs.sort(key=lambda p: -len(p[0]))
        self.alias_to_id = dict(pairs)
        self.pattern = re.compile(
            r"(?<![a-z0-9])(" + "|".join(re.escape(a) for a, _ in pairs) + r")(?![a-z0-9])")
        self.full_names = {c.name.lower(): c.id for c in catalogue}

    def find_mentions(self, text: str) -> list[tuple[int, int, str]]:
        """Return (start, end, course_id) for each course mention, left to right."""
        low = text.lower()
        mentions = [(m.start(), m.end(), self.alias_to_id[m.group(1)])
                    for m in self.pattern.finditer(low)]
        if not mentions:
            mentions = self._fuzzy_mentions(low)
        return mentions

    def _fuzzy_mentions(self, low: str) -> list[tuple[int, int, str]]:
        """Typo tolerance: compare word n-grams with the full course names."""
        words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[a-z]+", low)]
        best: tuple[float, tuple[int, int, str]] | None = None
        for n in (4, 3, 2, 1):
            for i in range(len(words) - n + 1):
                chunk = " ".join(w[2] for w in words[i:i + n])
                if len(chunk) < 6:
                    continue
                match = difflib.get_close_matches(chunk, self.full_names, n=1, cutoff=0.84)
                if match:
                    ratio = difflib.SequenceMatcher(None, chunk, match[0]).ratio()
                    cand = (ratio, (words[i][0], words[i + n - 1][1], self.full_names[match[0]]))
                    if best is None or cand[0] > best[0]:
                        best = cand
        return [best[1]] if best else []

    def extract(self, text: str) -> Entities:
        mentions = self.find_mentions(text)
        low = text.lower()
        ents = Entities()
        masked, last = [], 0
        for start, end, cid in mentions:
            # Label the mention from the nearest cue word before it.
            before = re.findall(r"[a-z]+", low[:start])
            role = "target"
            for w in reversed(before):
                if w in COMPLETED_CUES:
                    role = "completed"
                    break
                if w in TARGET_CUES:
                    break
            bucket = ents.completed if role == "completed" else ents.targets
            if cid not in bucket:
                bucket.append(cid)
            masked.append(text[last:start])
            masked.append("COURSE")
            last = end
        masked.append(text[last:])
        ents.masked_text = "".join(masked)
        # "after Programming" style questions: if everything was labelled as
        # completed there is no target, which is correct for e.g. list_eligible.
        return ents


@dataclass
class IntentPrediction:
    intent: str
    confidence: float
    probabilities: dict[str, float]


class IntentClassifier:
    def __init__(self, extractor: EntityExtractor, C: float = 30.0, use_chars: bool = True):
        self.extractor = extractor
        word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
        if use_chars:
            features = FeatureUnion([
                ("word", word),
                ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb",
                                         ngram_range=(2, 5), sublinear_tf=True)),
            ])
        else:
            features = FeatureUnion([("word", word)])
        self.model = Pipeline([
            ("tfidf", features),
            ("clf", LogisticRegression(C=C, max_iter=2000)),
        ])
        self.vocabulary: set[str] = set()
        self.trained = False

    def _prepare(self, texts):
        return [self.extractor.extract(t).masked_text for t in texts]

    def fit(self, texts: list[str], labels: list[str]) -> "IntentClassifier":
        prepared = self._prepare(texts)
        self.model.fit(prepared, labels)
        self.vocabulary = {w for t in prepared for w in _words(t)}
        self.trained = True
        return self

    @classmethod
    def from_file(cls, extractor: EntityExtractor,
                  path: str | Path | None = None) -> "IntentClassifier":
        texts, labels = load_phrases(path or DATA_DIR / "intents_train.json")
        return cls(extractor).fit(texts, labels)

    def coverage(self, text: str) -> float:
        """Share of the message's words that the classifier saw in training (0 to 1)."""
        words = _words(self._prepare([text])[0])
        if not words:
            return 0.0
        return sum(w in self.vocabulary for w in words) / len(words)

    def predict(self, text: str) -> IntentPrediction:
        probs = self.model.predict_proba(self._prepare([text]))[0]
        classes = self.model.classes_
        best = probs.argmax()
        # Out-of-scope check: unfamiliar words lower the confidence.
        confidence = float(probs[best]) * self.coverage(text)
        return IntentPrediction(classes[best], confidence,
                                {c: float(round(p, 3)) for c, p in zip(classes, probs)})

    def predict_many(self, texts: list[str]) -> list[str]:
        return list(self.model.predict(self._prepare(texts)))

    def top_features(self, intent: str, n: int = 8) -> list[str]:
        """Most indicative n-grams for an intent (for the report and the UI)."""
        clf = self.model.named_steps["clf"]
        names = self.model.named_steps["tfidf"].get_feature_names_out()
        row = clf.coef_[list(clf.classes_).index(intent)]
        # Only word n-grams are shown: character pieces like "nro" mean little to a reader.
        words = [names[i].split("__", 1)[1] for i in row.argsort()[::-1]
                 if names[i].startswith("word__")]
        return words[:n]


def _words(text: str) -> list[str]:
    """Words of two or more letters, the same tokens the word vectorizer uses."""
    return re.findall(r"\b\w\w+\b", text.lower())


def load_phrases(path: str | Path) -> tuple[list[str], list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    texts, labels = [], []
    for intent, phrases in data.items():
        texts.extend(phrases)
        labels.extend([intent] * len(phrases))
    return texts, labels


# ---- baselines used in the evaluation ----------------------------------------
KEYWORD_RULES = [
    ("what_if", ("what if", "what happens if", "suppose", "if i fail", "if i drop", "if i skip")),
    ("plan_graduation", ("graduat", "degree", "diploma", "finish my studies", "remaining semesters")),
    ("recommend", ("recommend", "suggest", "advise", "should i")),
    ("plan_path", ("prerequisite", "before", "path", "need", "require", "unlock", "reach")),
    ("course_info", ("about", "describe", "tell me", "information", "overview", "learn")),
    ("list_eligible", ("which courses", "what can i", "available", "eligible for", "options")),
    ("prereq_check", ("can i", "am i", "allowed", "eligible")),
]


def keyword_baseline(text: str) -> str:
    """Hand-written keyword matching: the 'no machine learning' baseline."""
    low = text.lower()
    for intent, keys in KEYWORD_RULES:
        if any(k in low for k in keys):
            return intent
    return "prereq_check"