"""Course Advisor web interface.

Run:  streamlit run app.py

Tabs
    My plan      dashboard: progress, roadmap to graduation, what-if, recommendations
    Chat         questions in plain English, with a "Why?" panel under each answer
    Course map   prerequisite graph for the current profile
    Evaluation   results written by `python evaluate.py`
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from advisor import CourseAdvisor, Profile

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Course Advisor", layout="wide")

css = ROOT / "assets" / "style.css"
if css.exists():
    st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ---- data and models (loaded once) ---------------------------------------------------
@st.cache_resource
def load_advisor() -> CourseAdvisor:
    return CourseAdvisor()          # trains the intent classifier once (under a second)


@st.cache_data
def load_students() -> list[dict]:
    path = ROOT / "data" / "students.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


advisor = load_advisor()
cat = advisor.cat
students = load_students()
SEASON = advisor.next_term.split()[0]          # "Spring 2027" -> "Spring"


def profile_key(p: Profile) -> tuple:
    return (p.interests, tuple(sorted(p.completed)), tuple(sorted(p.grades.items())), p.part_time)


@st.cache_data(show_spinner=False)
def cached_plan(key: tuple):
    interests, completed, grades, part_time = key
    return advisor.plan(Profile("", interests, list(completed), dict(grades), part_time))


def course_label(cid: str) -> str:
    c = cat[cid]
    return f"{c.code}  {c.name}" if c.code else c.name


# ---- sidebar: the student profile -------------------------------------------------------
def student_label(s: dict) -> str:
    status = "part-time" if s.get("status") == "part_time" else "full-time"
    return f"{s['id']} · {s['name']} (year {s.get('year', '?')}, {status})"   # id keeps labels unique


with st.sidebar:
    st.subheader("Student profile")
    options = ["Custom profile"] + [s["id"] for s in students]
    labels = {"Custom profile": "Custom profile", **{s["id"]: student_label(s) for s in students}}
    # Start with a student who has failed a course: a good what-if example.
    default = next((i + 1 for i, s in enumerate(students)
                    if s.get("failed") and s.get("year") == 2), 0)
    choice = st.selectbox("Load a sample student", options, index=default, format_func=labels.get,
                          key="student")
    sample = next((s for s in students if s["id"] == choice), None)
    key = sample["id"] if sample else "custom"      # widgets reset when another student is loaded

    name = st.text_input("Name", sample["name"] if sample else "Aida", key=f"name_{key}")
    interests = st.text_area(
        "Interests", sample["interests"] if sample else "data analysis, statistics, prediction",
        help="Used by the recommender. Write anything, for example: hacking, websites, puzzles.",
        key=f"interests_{key}")
    completed = st.multiselect(
        "Passed courses", cat.ids(),
        default=sample["completed"] if sample else ["PROG1", "CALC1", "MATH1"],
        format_func=cat.name, key=f"completed_{key}")
    part_time = st.checkbox(
        "Part-time student",
        value=bool(sample and sample.get("status") == "part_time"), key=f"part_time_{key}",
        help=f"Part-time students take at most {cat.program.part_time_max_major_credits_per_term}"
             f" major credits a term instead of {cat.program.max_major_credits_per_term}.")
    grades = dict(sample["grades"]) if sample else {}
    with st.expander("Grades (optional)"):
        for cid in completed:
            grades[cid] = st.slider(cat.name(cid), 50, 100, int(grades.get(cid, 80)),
                                    key=f"g_{key}_{cid}")
    grades = {c: g for c, g in grades.items() if c in completed}
    if st.button("Clear chat", width="stretch"):
        st.session_state.pop("history", None)

profile = Profile(name, interests, completed, grades, part_time)
plan = cached_plan(profile_key(profile))

st.title("Course Advisor")
st.caption("Plan your path to graduation")
plan_tab, chat_tab, map_tab, eval_tab = st.tabs(["My plan", "Chat", "Course map", "Evaluation"])


# ---- shared pieces ---------------------------------------------------------------------------
def term_card(term, highlight: set[str] | None = None) -> None:
    """One term of a plan as a card."""
    highlight = highlight or set()
    with st.container(border=True):
        st.markdown(f"<div class='term-title'>{term.label}</div>"
                    f"<div class='muted'>{term.credits} credits</div>", unsafe_allow_html=True)
        if not term.courses:
            st.markdown("<div class='muted'>No courses this term</div>", unsafe_allow_html=True)
        for cid in term.courses:
            c = cat[cid]
            tags = ""
            if cid in term.failed:
                tags += "<span class='tag tag-warn'>failed</span>"
            elif cid in highlight:
                tags += "<span class='tag tag-warn'>moved</span>"
            if c.type == "elective":
                tags += "<span class='tag'>elective</span>"
            st.markdown(f"<div class='course-line'><span class='course-code'>{c.code}</span>"
                        f"{c.name}{tags}</div>", unsafe_allow_html=True)
        if term.note:
            st.caption(term.note)


def roadmap(p, per_row: int = 4, highlight: set[str] | None = None) -> None:
    for start in range(0, len(p.terms), per_row):
        cols = st.columns(per_row)
        for col, term in zip(cols, p.terms[start:start + per_row]):
            with col:
                term_card(term, highlight)


def show_trace(trace: dict) -> None:
    """The 'Why?' panel: language understanding, rule derivations, recommendation reasons."""
    if not trace:
        return
    with st.expander("Why? Show the reasoning"):
        st.markdown(f"**1. Language understanding**: intent `{trace['intent']}`, "
                    f"confidence {trace['confidence']:.2f}")
        st.bar_chart(trace["intent_probabilities"], horizontal=True, height=220)
        ents = trace["entities"]
        st.markdown(f"Course asked about: {', '.join(ents['target']) or 'none'}  \n"
                    f"Mentioned as passed: {', '.join(ents['mentioned_as_completed']) or 'none'}  \n"
                    f"Passed courses used: {', '.join(trace['completed_used']) or 'none'}")
        if trace.get("decision"):
            st.info(trace["decision"])
        if trace.get("rule_trace"):
            st.markdown("**2. Reasoning**: rules and planner")
            st.code("\n".join(trace["rule_trace"]), language=None)
        if trace.get("what_if"):
            w = trace["what_if"]
            st.markdown(f"**What-if**: {w['scenario']}, delay {w['delay_terms']} term(s)")
            if w.get("moved"):
                st.dataframe([{"Course": c, "Before": b or "-", "After": a or "-"}
                              for c, b, a in w["moved"]], hide_index=True, width="stretch")
        if trace.get("recommendations"):
            st.markdown("**3. Recommendation**: hybrid of your interests and similar students")
            st.dataframe(
                [{"Course": r["course"], "Why": r.get("reason", ""),
                  "Interest match": r.get("content_score"),
                  "Similar students": r.get("collab_score")} for r in trace["recommendations"]],
                hide_index=True, width="stretch")


# ---- tab 1: my plan --------------------------------------------------------------------------
with plan_tab:
    done_credits = sum(cat[c].credits for c in completed)
    total_credits = done_credits + sum(cat[c].credits for c in plan.needed if c not in plan.retakes)
    open_next = [c for c in advisor.rules.eligible_courses(completed, grades, term=SEASON)
                 if c not in completed]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Credits done", f"{done_credits} / {total_credits}")
    m2.metric("Courses passed", len(completed))
    m3.metric("Expected graduation", plan.graduation_term or "Not reachable",
              f"{plan.n_terms} terms left" if plan.graduation_term else None,
              delta_color="off", delta_arrow="off")
    m4.metric(f"Open in {advisor.next_term}", len(open_next))

    st.markdown("#### Roadmap")
    load = (f"{cat.program.part_time_max_major_credits_per_term} major credits a term (part-time)" if part_time
            else f"up to {cat.program.max_major_credits_per_term} major credits a term")
    note = ("This is provably the shortest possible plan." if plan.optimal
            else f"At least {plan.lower_bound} terms are needed; this plan takes {plan.n_terms}.")
    st.caption(f"Planned with {load}. {note}")
    if plan.retakes:
        st.warning("Grades too low for a later course, so these are retaken: "
                   + ", ".join(cat.names(plan.retakes)))
    if plan.unreachable:
        st.error("Cannot be completed with the current rules: " + ", ".join(cat.names(plan.unreachable)))
    roadmap(plan)

    st.markdown("#### What if?")
    with st.container(border=True):
        kinds = {"Fail a course": "fail", "Drop a course": "drop",
                 "Take next term off": "skip_term", "Switch to part-time": "part_time"}
        a, b, c = st.columns([1, 2, 1], vertical_alignment="bottom")
        action = a.selectbox("Action", list(kinds), key="wi_action")
        kind = kinds[action]
        needs_course = kind in ("fail", "drop")
        choices = list(dict.fromkeys(cid for t in plan.terms for cid in t.courses)) or list(cat.ids())
        first_new = next((i for i, cid in enumerate(choices) if cid not in completed), 0)
        course = b.selectbox("Course", choices, index=first_new, format_func=course_label,
                             key=f"wi_course_{key}", disabled=not needs_course)
        if c.button("Show new plan", type="primary", width="stretch", key="wi_run"):
            st.session_state["what_if"] = (profile_key(profile), kind, course if needs_course else None)

        stored = st.session_state.get("what_if")
        if stored and stored[0] == profile_key(profile):
            w = advisor.what_if(profile, stored[1], stored[2])
            before, after = w.before, w.after
            x, y, z = st.columns(3)
            x.metric("Graduation now", before.graduation_term or "Not reachable")
            y.metric("Graduation after", after.graduation_term or "Not reachable",
                     f"+{w.delay_terms} term(s)" if w.delay_terms > 0 else "no delay",
                     delta_color="inverse" if w.delay_terms > 0 else "off",
                     delta_arrow="auto" if w.delay_terms > 0 else "off")
            z.metric("Courses that move", len(w.moved))
            st.markdown(f"**Scenario:** {w.scenario}")
            if w.moved:
                st.dataframe([{"Course": cat.name(m[0]), "Before": m[1] or "-", "After": m[2] or "-"}
                              for m in w.moved], hide_index=True, width="stretch")
            with st.expander("New plan, term by term"):
                roadmap(after, highlight={m[0] for m in w.moved})
            with st.expander("Why? Show the reasoning"):
                st.code("\n".join(w.trace), language=None)

    st.markdown(f"#### Recommended for {advisor.next_term}")
    recs = advisor.recommender.recommend(interests, completed, grades, k=3,
                                         candidates=set(open_next)) if open_next else []
    later = False
    if not recs:              # nothing matches among open courses: show courses to plan for
        recs = advisor.recommender.recommend(interests, completed, grades, k=3)
        later = True
    if not recs:
        st.caption("No recommendations yet. Add a few interests in the sidebar.")
    cols = st.columns(3)
    for col, r in zip(cols, recs):
        c = cat[r.course]
        with col, st.container(border=True):
            st.markdown(f"<div class='term-title'>{c.name}</div>"
                        f"<div class='muted'>{c.code} · {c.credits} credits · {c.offered}</div>",
                        unsafe_allow_html=True)
            st.write(r.reason)
            if later or r.course not in open_next:
                st.caption("Not open yet: needs " + cat.requirement_text(r.course))


# ---- tab 2: chat -----------------------------------------------------------------------------
EXAMPLES = ["Can I take Machine Learning next term?", "What do I need before Cyber Security?",
            "What can I take now?", "When can I graduate?", "What if I fail Linear Algebra?"]

with chat_tab:
    st.session_state.setdefault("history", [])
    cols = st.columns(len(EXAMPLES))
    clicked = None
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, width="stretch", key=f"ex_{example}"):
            clicked = example
    typed = st.chat_input("Ask about courses, prerequisites, your plan or a what-if")
    question = typed or clicked
    if question:
        response = advisor.answer(question, profile)
        st.session_state.history.append(("user", question, None))
        st.session_state.history.append(("assistant", response.text, response.trace))
    avatars = {"user": ":material/person:", "assistant": ":material/school:"}
    history = st.session_state.history
    # Newest question and answer first, right under the input box; older ones below.
    pairs = [history[i:i + 2] for i in range(0, len(history), 2)][::-1]
    for n, pair in enumerate(pairs):
        if n == 1:
            st.caption("Earlier questions")
        for role, text, trace in pair:
            with st.chat_message(role, avatar=avatars[role]):
                st.markdown(text)
                if role == "assistant":
                    show_trace(trace)


# ---- tab 3: course map -------------------------------------------------------------------------
with map_tab:
    st.caption("Green: passed. Blue: open now. Grey: locked. An arrow means *is required for*; "
               "a dashed arrow is one of several options (either/or).")
    eligible = set(advisor.rules.eligible_courses(completed, grades))
    lines = ["digraph G {", "rankdir=LR; bgcolor=transparent;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
             'color="#CBD2D9"];', 'edge [color="#7B8794"];']
    for c in cat:
        fill = "#CFE8D5" if c.id in completed else "#D6E4F2" if c.id in eligible else "#EEF0F2"
        lines.append(f'"{c.id}" [label="{c.name}", fillcolor="{fill}"];')
        for group in c.prereq_groups:
            style = "dashed" if len(group) > 1 else "solid"
            for p in group:
                lines.append(f'"{p}" -> "{c.id}" [style={style}];')
    lines.append("}")
    st.graphviz_chart("\n".join(lines), width="stretch")


# ---- tab 4: evaluation --------------------------------------------------------------------------
with eval_tab:
    path = ROOT / "results" / "results.json"
    if not path.exists():
        st.warning("Run `python evaluate.py` first to create the results.")
    else:
        res = json.loads(path.read_text(encoding="utf-8"))
        i, r, ru = res["intents"], res["recommender"], res["rules"]
        acc, kw = i["logistic_regression"]["accuracy"], i["keyword_baseline"]["accuracy"]
        hyb, rnd = r["hybrid"]["precision_at_3"], r["random_baseline"]["precision_at_3"]
        planner = ru.get("planner", {})
        a, b, c, d = st.columns(4)
        a.metric("Intent accuracy (held-out)", f"{acc:.0%}", f"+{acc - kw:.0%} vs keyword rules")
        b.metric("Recommender precision@3", f"{hyb:.2f}", f"+{hyb - rnd:.2f} vs random")
        c.metric("Rule checks passed", f"{ru['random_checks'] - ru['wrong']}/{ru['random_checks']}")
        if planner:
            d.metric("Plans provably shortest",
                     f"{planner['provably_shortest']}/{planner['students']}")
        figures = [("Intent classifier: model comparison", "nlp_models.png"),
                   ("Intent confusion matrix", "confusion_matrix.png"),
                   ("Recommender against baselines", "recommender.png"),
                   ("What-if: cost of failing a course", "what_if.png")]
        figures = [(t, ROOT / "results" / f) for t, f in figures if (ROOT / "results" / f).exists()]
        for start in range(0, len(figures), 2):
            cols = st.columns(2)
            for col, (title, fig) in zip(cols, figures[start:start + 2]):
                with col, st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.image(str(fig))
        with st.expander("All numbers (results.json)"):
            st.json(res, expanded=False)
            