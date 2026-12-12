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
from .planner import GraduationPlan, Planner, WhatIfResult
from .recommender import Recommender
from .rules import RuleEngine

CONFIDENCE_THRESHOLD = 0.40


@dataclass
class Profile:
    name: str = "Student"
    interests: str = ""
    completed: list[str] = field(default_factory=list)
    grades: dict[str, int] = field(default_factory=dict)
    part_time: bool = False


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
        self.planner = Planner(self.cat, self.rules)
        self.next_term = self.planner.start_term

    # ---- direct calls for the interface (no language understanding needed) ----
    def preferred_electives(self, profile: Profile) -> list[str]:
        """Electives ranked by the recommender, used to personalise the plan."""
        if not profile.interests:
            return []
        ranked = self.recommender.recommend(profile.interests, profile.completed, profile.grades,
                                            k=len(self.cat), use_threshold=True,
                                            candidates=set(self.cat.electives()))
        return [r.course for r in ranked]

    def plan(self, profile: Profile) -> GraduationPlan:
        return self.planner.plan(profile.completed, profile.grades, profile.part_time,
                                 self.preferred_electives(profile))

    def what_if(self, profile: Profile, kind: str, course: str | None = None,
                term_index: int = 0) -> WhatIfResult:
        return self.planner.what_if(profile.completed, profile.grades, kind, course,
                                    profile.part_time, self.preferred_electives(profile), term_index)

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
                    "- *When can I graduate?*\n"
                    "- *What if I fail Data Structures?*")
            trace["decision"] = (f"Confidence {pred.confidence:.2f} is below "
                                 f"{CONFIDENCE_THRESHOLD:.2f}: ask for clarification")
            return Response(text, "clarify", pred.confidence, trace)

        handler = getattr(self, f"_handle_{pred.intent}")
        text = handler(message, ents, completed, Profile(profile.name, profile.interests, completed,
                                                         profile.grades, profile.part_time), trace)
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
        trace.setdefault("recommendations", []).extend(
            {"course": self.cat.name(r.course), "similarity": r.score,
             "content_score": r.content_score, "collab_score": r.collab_score,
             "matched_terms": r.matched_terms, "similar_students": r.similar_students,
             "reason": r.reason} for r in recs)
        return recs

    def _status(self, cid: str, completed, grades=None) -> str:
        res = self.rules.check_eligibility(completed, cid, grades)
        if res.already_completed:
            return "completed"
        if res.eligible:
            season = self.next_term.split()[0]
            if season in self.cat[cid].terms:
                return f"you can take it in {self.next_term}"
            return f"you meet the requirements; it runs in {self.cat[cid].offered}"
        return "first you need " + ", ".join(self.cat.names(res.missing))

    @staticmethod
    def _what_if_kind(message: str) -> str:
        m = message.lower()
        if any(w in m for w in ("part-time", "part time", "parttime", "fewer courses")):
            return "part_time"
        if any(w in m for w in ("skip", "break", "gap", "term off", "semester off", "leave", "pause")):
            return "skip_term"
        if any(w in m for w in ("drop", "withdraw", "don't take", "do not take", "postpone", "delay")):
            return "drop"
        return "fail"

    # ---- handlers -------------------------------------------------------------
    def _handle_prereq_check(self, message, ents, completed, profile, trace) -> str:
        if not ents.targets:
            return self._need_course("Can I take Machine Learning?")
        lines = []
        trace["rule_trace"] = []
        grades = profile.grades
        for cid in ents.targets:
            res = self.rules.check_eligibility(completed, cid, grades)
            trace["rule_trace"].extend(res.trace)
            name = self.cat.name(cid)
            if res.already_completed:
                lines.append(f"You have already completed **{name}**.")
            elif res.eligible:
                why = (", ".join(self.cat.names(res.satisfied)) or "no prerequisites")
                unlocks = self.rules.unlocks(cid)
                extra = (f" It unlocks {', '.join(self.cat.names(unlocks))}." if unlocks else "")
                when = self._status(cid, completed, grades)
                lines.append(f"**Yes**, you can take **{name}** ({when}). Requirement met: {why}.{extra}")
            else:
                parts = []
                for p, g, need in res.low_grades:
                    parts.append(f"**{self.cat.name(p)}** with at least {need}% (you have {g}%)")
                low = {p for p, _, _ in res.low_grades}
                for m, group in zip(res.missing, res.missing_groups):
                    if m in low:
                        continue
                    if len(group) > 1:
                        parts.append(" or ".join(f"**{n}**" for n in self.cat.names(group)))
                    else:
                        parts.append(f"**{self.cat.name(m)}**")
                lines.append(f"**No**, you cannot take **{name}** yet. It requires "
                             f"{', '.join(parts)}.")
                open_now = [m for m in res.missing
                            if self.rules.check_eligibility(completed, m, grades).eligible
                            or (m in low and m in completed)]
                if open_now:
                    lines.append(f"{', '.join(self.cat.names(open_now))} "
                                 f"{'is' if len(open_now) == 1 else 'are'} open to you now"
                                 + (" (as a retake)." if set(open_now) & low else "."))
                plan = self.rules.plan_path(completed, cid, grades)
                trace["rule_trace"].extend(plan.trace)
                lines.append(f"The earliest you can take {name} is term {plan.n_terms} "
                             f"(counting only prerequisites; ask *when can I graduate?* for a full plan).")
                if profile.interests:
                    eligible = set(self.rules.eligible_courses(completed, grades)) - set(res.missing)
                    recs = self._recs("", completed, profile, trace, k=1, candidates=eligible)
                    if recs:
                        r = recs[0]
                        lines.append(f"Based on your interests, **{self.cat.name(r.course)}** "
                                     f"also fits you ({r.reason}) and you are eligible for it now.")
        return "\n\n".join(lines)

    def _handle_plan_path(self, message, ents, completed, profile, trace) -> str:
        if not ents.targets:
            return self._need_course("What do I need before Cybersecurity?")
        cid = ents.targets[0]
        name = self.cat.name(cid)
        plan = self.rules.plan_path(completed, cid, profile.grades)
        trace["rule_trace"] = plan.trace
        if plan.already_completed:
            return f"You have already completed **{name}**."
        head = (f"**{name}** requires: {self.cat.requirement_text(cid)}."
                if self.cat[cid].prereq_groups else f"**{name}** has no prerequisites.")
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
        unlocks = ", ".join(self.cat.names(self.rules.unlocks(cid))) or "no further courses"
        trace["lookup"] = f"Catalogue entry {cid} ({c.code})"
        return (f"**{c.name}** ({c.code}, year {c.level}, {c.credits} credits, {c.type})\n\n"
                f"{c.description}\n\n"
                f"- Prerequisites: {self.cat.requirement_text(cid)}\n- Offered: {c.offered}\n"
                f"- Unlocks: {unlocks}\n"
                f"- Your status: {self._status(cid, completed, profile.grades)}")

    def _handle_list_eligible(self, message, ents, completed, profile, trace) -> str:
        eligible = self.rules.eligible_courses(completed, profile.grades)
        trace["rule_trace"] = [f"eligible({c}) derived from [{self.cat.requirement_text(c)}]"
                               for c in eligible]
        if not eligible:
            return "You have completed every course in the catalogue."
        scores = self.recommender.scores(profile.interests, completed, profile.grades)
        if profile.interests:
            eligible.sort(key=lambda c: -scores[c])
        season = self.next_term.split()[0]
        now = [c for c in eligible if season in self.cat[c].terms]
        later = [c for c in eligible if season not in self.cat[c].terms]
        lines = [f"You meet the requirements for {len(eligible)} course(s)"
                 + (" (best match for your interests first)." if profile.interests else ".")]
        if now:
            lines.append(f"**Running in {self.next_term}:**")
            lines += [f"- **{self.cat.name(c)}** ({self.cat[c].code}, year {self.cat[c].level})" for c in now]
        if later:
            lines.append("**Not offered next term** (Fall only):")
            lines += [f"- {self.cat.name(c)} ({self.cat[c].code})" for c in later]
        return "\n".join(lines)

    def _handle_recommend(self, message, ents, completed, profile, trace) -> str:
        season = self.next_term.split()[0]
        open_next = {c for c in self.rules.eligible_courses(completed, profile.grades)
                     if season in self.cat[c].terms}
        now = self._recs(message, completed, profile, trace, k=3, candidates=open_next)
        later = self._recs(message, completed, profile, trace, k=2,
                           candidates=set(self.cat.ids()) - open_next - set(completed))
        if not now and not later:
            trace["decision"] = "No course passed the similarity threshold"
            return ("I do not know enough about your interests to recommend a course. "
                    "Add a few interests in the sidebar, or tell me, for example: "
                    "*I like data analysis and statistics, what should I take?*")
        trace["decision"] = (f"Recommend from the {len(open_next)} courses you can take in "
                             f"{self.next_term} first, then courses to plan for")
        lines = []
        if now:
            lines.append(f"**You can take these in {self.next_term}:**")
            for i, r in enumerate(now, 1):
                lines.append(f"{i}. **{self.cat.name(r.course)}** ({r.reason}).")
        if later:
            lines.append("**Worth planning for:**")
            for r in later:
                lines.append(f"- **{self.cat.name(r.course)}** ({r.reason}). "
                             f"Status: {self._status(r.course, completed, profile.grades)}.")
        return "\n".join(lines)

    def _handle_plan_graduation(self, message, ents, completed, profile, trace) -> str:
        plan = self.plan(profile)
        trace["rule_trace"] = plan.trace
        if not plan.needed:
            return "You have met every graduation requirement. Congratulations!"
        if plan.unreachable:
            return ("I could not fit these courses into a plan: "
                    + ", ".join(self.cat.names(plan.unreachable)) + ".")
        lines = [f"You can graduate in **{plan.graduation_term}** ({plan.n_terms} terms, "
                 f"{len(plan.needed)} courses left"
                 + (", part-time" if profile.part_time else "") + ")."]
        for t in plan.terms:
            lines.append(f"- **{t.label}:** " + (", ".join(self.cat.names(t.courses)) or t.note))
        if plan.retakes:
            lines.append(f"This includes retaking {', '.join(self.cat.names(plan.retakes))} "
                         f"because the grade is too low for a later course.")
        fastest = self.planner.plan(completed, profile.grades, profile.part_time)
        trace["rule_trace"] = plan.trace + ["--- fastest plan, electives chosen for speed ---"] + fastest.trace
        if plan.electives:
            lines.append(f"Electives chosen from your interests: {', '.join(self.cat.names(plan.electives))}.")
        if fastest.n_terms < plan.n_terms:
            swap_in = [e for e in fastest.electives if e not in plan.electives]
            gain = plan.n_terms - fastest.n_terms
            lines.append(f"Trade-off: with {', '.join(self.cat.names(swap_in))} as electives instead, "
                         f"you could graduate in **{fastest.graduation_term}** "
                         f"({gain} term{'s' if gain > 1 else ''} earlier).")
        elif plan.optimal:
            lines.append("This is the shortest possible plan.")
        return "\n".join(lines)

    def _handle_what_if(self, message, ents, completed, profile, trace) -> str:
        kind = self._what_if_kind(message)
        course = ents.targets[0] if ents.targets else None
        if kind in ("fail", "drop") and course is None:
            return self._need_course("What if I fail Data Structures and Algorithms?")
        w = self.what_if(profile, kind, course)
        trace["rule_trace"] = w.trace + ["--- new plan ---"] + w.after.trace
        trace["what_if"] = {"scenario": w.scenario, "delay_terms": w.delay_terms,
                            "moved": [(self.cat.name(c), b, a) for c, b, a in w.moved]}
        if w.delay_terms > 0:
            head = (f"If you {w.scenario}, you graduate in **{w.after.graduation_term}** instead of "
                    f"{w.before.graduation_term}: **{w.delay_terms} term"
                    f"{'s' if w.delay_terms > 1 else ''} later**.")
        else:
            head = (f"If you {w.scenario}, you still graduate in **{w.after.graduation_term}**.")
        lines = [head]
        for c, b, a in w.moved[:6]:
            lines.append(f"- {self.cat.name(c)}: {b or 'not planned'} → {a or 'not needed'}")
        reason = [t.rstrip(".") + "." for t in w.trace if "runs in" in t or "wait" in t]
        if reason:
            lines.append(" ".join(reason))
        return "\n".join(lines)
