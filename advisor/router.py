"""The advisor: connects language understanding, rules and recommendations.

    message -> entities + intent -> handler -> answer + explanation trace

Each handler returns a Response whose `trace` records how the answer was
produced: the intent probabilities, the rule derivations and the similarity
scores. The interface shows this trace in the "Why?" panel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalogue import Catalogue
from .nlp import EntityExtractor, IntentClassifier
from .recommender import Recommender
from .rules import RuleEngine

CONFIDENCE_THRESHOLD = 0.40


@dataclass
class Profile:
    name: str = "Student"
    interests: str = ""
    completed: list[str] = field(default_factory=list)
    grades: dict[str, int] = field(default_factory=dict)


@dataclass
class Response:
    text: str
    intent: str
    confidence: float
    trace: dict = field(default_factory=dict)


class CourseAdvisor:
    def __init__(self, catalogue: Catalogue | None = None):
        self.cat = catalogue or Catalogue.load()
        self.extractor = EntityExtractor(self.cat)
        self.classifier = IntentClassifier.from_file(self.extractor)
        self.rules = RuleEngine(self.cat)
        self.recommender = Recommender(self.cat)

    # ---- entry point -------------------------------------------------------
    def answer(self, message: str, profile: Profile | None = None) -> Response:
        profile = profile or Profile()
        message = (message or "").strip()
        if not message:
            return Response("Please type a question, for example: *Can I take Machine Learning?*",
                            "none", 0.0)

        ents = self.extractor.extract(message)
        pred = self.classifier.predict(message)
        # Courses the student mentions as finished are added to the profile for this question.
        completed = list(dict.fromkeys([*profile.completed, *ents.completed]))
        trace = {
            "intent": pred.intent,
            "confidence": round(pred.confidence, 3),
            "intent_probabilities": pred.probabilities,
            "entities": {"target": self.cat.names(ents.targets),
                         "mentioned_as_completed": self.cat.names(ents.completed)},
            "completed_used": self.cat.names(completed),
        }

        if pred.confidence < CONFIDENCE_THRESHOLD:
            text = ("I am not sure what you are asking. You can ask me things like:\n"
                    "- *Can I take Machine Learning?*\n"
                    "- *What do I need before Cybersecurity?*\n"
                    "- *What can I take now?*\n"
                    "- *Recommend me a course*\n"
                    "- *What is Data Mining about?*")
            trace["decision"] = (f"Confidence {pred.confidence:.2f} is below "
                                 f"{CONFIDENCE_THRESHOLD:.2f}: ask for clarification")
            return Response(text, "clarify", pred.confidence, trace)

        handler = getattr(self, f"_handle_{pred.intent}")
        text = handler(message, ents, completed, profile, trace)
        return Response(text, pred.intent, pred.confidence, trace)

    # ---- helpers --------------------------------------------------------------
    def _need_course(self, what: str) -> str:
        return (f"Which course do you mean? I could not find a course name in your question. "
                f"Try: *{what}*")

    def _interest_text(self, message: str, profile: Profile) -> str:
        return f"{profile.interests} {message}".strip()

    def _recs(self, message, completed, profile, trace, k=3, candidates=None):
        recs = self.recommender.recommend(self._interest_text(message, profile),
                                          completed, profile.grades, k=k,
                                          candidates=candidates)
        trace["recommendations"] = [
            {"course": self.cat.name(r.course), "similarity": r.score,
             "matched_terms": r.matched_terms} for r in recs]
        return recs

    def _status(self, cid: str, completed) -> str:
        res = self.rules.check_eligibility(completed, cid)
        if res.eligible:
            return "you can take it now"
        return "first you need " + ", ".join(self.cat.names(res.missing))

    # ---- handlers -------------------------------------------------------------
    def _handle_prereq_check(self, message, ents, completed, profile, trace) -> str:
        if not ents.targets:
            return self._need_course("Can I take Machine Learning?")
        lines = []
        trace["rule_trace"] = []
        for cid in ents.targets:
            res = self.rules.check_eligibility(completed, cid)
            trace["rule_trace"].extend(res.trace)
            name = self.cat.name(cid)
            if res.already_completed:
                lines.append(f"You have already completed **{name}**.")
            elif res.eligible:
                why = (", ".join(self.cat.names(res.satisfied)) or "no prerequisites")
                unlocks = self.rules.unlocks(cid)
                extra = (f" It unlocks {', '.join(self.cat.names(unlocks))}." if unlocks else "")
                lines.append(f"**Yes**, you can take **{name}**. Requirement met: {why}.{extra}")
            else:
                missing = ", ".join(f"**{n}**" for n in self.cat.names(res.missing))
                lines.append(f"**No**, you cannot take **{name}** yet. It requires {missing}, "
                             f"which you have not completed.")
                open_now = [m for m in res.missing
                            if self.rules.check_eligibility(completed, m).eligible]
                if open_now:
                    lines.append(f"{', '.join(self.cat.names(open_now))} "
                                 f"{'is' if len(open_now) == 1 else 'are'} open to you now.")
                plan = self.rules.plan_path(completed, cid)
                trace["rule_trace"].extend(plan.trace)
                lines.append(f"The earliest you can take {name} is term {plan.n_terms}.")
                if profile.interests:
                    eligible = set(self.rules.eligible_courses(completed)) - set(res.missing)
                    recs = self._recs("", completed, profile, trace, k=1, candidates=eligible)
                    if recs:
                        r = recs[0]
                        lines.append(f"Based on your interests, **{self.cat.name(r.course)}** "
                                     f"also fits you (matched: {', '.join(r.matched_terms)}) "
                                     f"and you are eligible for it now.")
        return "\n\n".join(lines)

    def _handle_plan_path(self, message, ents, completed, profile, trace) -> str:
        if not ents.targets:
            return self._need_course("What do I need before Cybersecurity?")
        cid = ents.targets[0]
        name = self.cat.name(cid)
        plan = self.rules.plan_path(completed, cid)
        trace["rule_trace"] = plan.trace
        if plan.already_completed:
            return f"You have already completed **{name}**."
        direct = self.cat.names(self.cat[cid].prerequisites)
        head = (f"**{name}** requires: {', '.join(direct)}." if direct
                else f"**{name}** has no prerequisites.")
        if plan.n_terms == 1:
            return head + " You already meet the requirements, so you can take it **now**."
        lines = [head, f"You still need {sum(len(t) for t in plan.terms) - 1} course(s). "
                       f"Shortest plan ({plan.n_terms} terms):"]
        for i, term in enumerate(plan.terms, 1):
            lines.append(f"- **Term {i}:** {', '.join(self.cat.names(term))}")
        return "\n".join(lines)

    def _handle_course_info(self, message, ents, completed, profile, trace) -> str:
        if not ents.targets:
            return self._need_course("What is Data Mining about?")
        cid = ents.targets[0]
        c = self.cat[cid]
        prereqs = ", ".join(self.cat.names(c.prerequisites)) or "none"
        unlocks = ", ".join(self.cat.names(self.rules.unlocks(cid))) or "no further courses"
        trace["lookup"] = f"Catalogue entry {cid}"
        return (f"**{c.name}** (level {c.level})\n\n{c.description}\n\n"
                f"- Prerequisites: {prereqs}\n- Unlocks: {unlocks}\n"
                f"- Your status: {self._status(cid, completed) if cid not in completed else 'completed'}")

    def _handle_list_eligible(self, message, ents, completed, profile, trace) -> str:
        eligible = self.rules.eligible_courses(completed)
        trace["rule_trace"] = [
            f"eligible({c}) derived from [{', '.join(self.cat[c].prerequisites) or 'no prerequisites'}]"
            for c in eligible]
        if not eligible:
            return "You have completed every course in the catalogue."
        scores = self.recommender.scores(profile.interests, completed, profile.grades)
        if profile.interests:
            eligible.sort(key=lambda c: -scores[c])
        lines = [f"You can take {len(eligible)} course(s) now"
                 + (" (best match for your interests first):" if profile.interests else ":")]
        for c in eligible:
            lines.append(f"- **{self.cat.name(c)}** (level {self.cat[c].level})")
        return "\n".join(lines)

    def _handle_recommend(self, message, ents, completed, profile, trace) -> str:
        recs = self._recs(message, completed, profile, trace, k=3)
        if not recs:
            trace["decision"] = "No course passed the similarity threshold"
            return ("I do not know enough about your interests to recommend a course. "
                    "Add a few interests in the sidebar, or tell me, for example: "
                    "*I like data analysis and statistics, what should I take?*")
        lines = ["Here are the courses that best match your interests:"]
        for i, r in enumerate(recs, 1):
            lines.append(f"{i}. **{self.cat.name(r.course)}** (similarity {r.score:.2f}; "
                         f"matched: {', '.join(r.matched_terms)}). "
                         f"Status: {self._status(r.course, completed)}.")
        return "\n".join(lines)
