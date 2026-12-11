"""Course Advisor web interface.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import streamlit as st

from advisor import CourseAdvisor, Profile

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Course Advisor", page_icon="🎓", layout="wide")


@st.cache_resource
def load_advisor() -> CourseAdvisor:
    return CourseAdvisor()          # trains the intent classifier once (well under a second)


@st.cache_data
def load_students() -> list[dict]:
    path = ROOT / "data" / "students.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


advisor = load_advisor()
cat = advisor.cat
students = load_students()

# ---- sidebar: the student profile ----------------------------------------------
with st.sidebar:
    st.header("Student profile")
    options = ["Custom profile"] + [f"{s['id']} - {s['name']}" for s in students]
    choice = st.selectbox("Load a sample student", options)
    sample = students[options.index(choice) - 1] if choice != "Custom profile" else None

    name = st.text_input("Name", sample["name"] if sample else "Aida")
    interests = st.text_area(
        "Interests (free text)",
        sample["interests"] if sample else "data analysis, statistics, prediction",
        help="Used by the recommender. Write anything, for example: hacking, websites, puzzles.")
    completed = st.multiselect(
        "Completed courses", cat.ids(),
        default=sample["completed"] if sample else ["PROG1", "STAT1"],
        format_func=cat.name)
    grades = dict(sample["grades"]) if sample else {}
    with st.expander("Grades (optional)"):
        for cid in completed:
            grades[cid] = st.slider(cat.name(cid), 50, 100, int(grades.get(cid, 80)), key=f"g_{cid}")
    grades = {c: g for c, g in grades.items() if c in completed}
    if st.button("Clear chat"):
        st.session_state.pop("history", None)

profile = Profile(name, interests, completed, grades)

st.title("🎓 Course Advisor")
st.caption("An explainable AI study-planning assistant. Every answer shows how it was produced.")
chat_tab, map_tab, eval_tab = st.tabs(["Chat", "Course map", "Evaluation"])


def show_trace(trace: dict) -> None:
    """The 'Why?' panel: language understanding, rule derivations, similarity scores."""
    if not trace:
        return
    with st.expander("Why? Show the reasoning"):
        st.markdown(f"**1. Language understanding** - intent `{trace['intent']}` "
                    f"with confidence {trace['confidence']:.2f}")
        st.bar_chart(trace["intent_probabilities"], horizontal=True, height=190)
        ents = trace["entities"]
        st.markdown(f"Course asked about: {', '.join(ents['target']) or 'none'}  \n"
                    f"Mentioned as completed: {', '.join(ents['mentioned_as_completed']) or 'none'}  \n"
                    f"Completed courses used: {', '.join(trace['completed_used']) or 'none'}")
        if trace.get("decision"):
            st.info(trace["decision"])
        if trace.get("rule_trace"):
            st.markdown("**2. Logical reasoning** - rule derivation")
            st.code("\n".join(trace["rule_trace"]), language=None)
        if trace.get("recommendations"):
            st.markdown("**3. Recommendation** - cosine similarity between your profile and each course")
            st.dataframe(
                [{"Course": r["course"], "Similarity": r["similarity"],
                  "Matched terms": ", ".join(r["matched_terms"])} for r in trace["recommendations"]],
                hide_index=True, width="stretch")


# ---- chat ---------------------------------------------------------------------------
EXAMPLES = ["Can I take Machine Learning next term?", "What do I need before Cybersecurity?",
            "What can I take now?", "Recommend me a course", "What is Data Mining about?"]

with chat_tab:
    st.session_state.setdefault("history", [])
    cols = st.columns(len(EXAMPLES))
    clicked = None
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, width="stretch"):
            clicked = example
    typed = st.chat_input("Ask about courses, prerequisites or recommendations")
    question = typed or clicked
    if question:
        response = advisor.answer(question, profile)
        st.session_state.history.append(("user", question, None))
        st.session_state.history.append(("assistant", response.text, response.trace))
    for role, text, trace in st.session_state.history:
        with st.chat_message(role):
            st.markdown(text)
            if role == "assistant":
                show_trace(trace)

# ---- course map ----------------------------------------------------------------------
with map_tab:
    st.markdown("Prerequisite graph for the current profile. "
                "🟩 completed 🟦 eligible now ⬜ locked. An arrow means *is required for*.")
    eligible = set(advisor.rules.eligible_courses(completed))
    lines = ["digraph G {", "rankdir=LR;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];']
    for c in cat:
        colour = "#a8e0b0" if c.id in completed else "#a9cdf5" if c.id in eligible else "#eeeeee"
        lines.append(f'"{c.id}" [label="{c.name}", fillcolor="{colour}"];')
        for p in c.prerequisites:
            lines.append(f'"{p}" -> "{c.id}";')
    lines.append("}")
    st.graphviz_chart("\n".join(lines), width="stretch")

# ---- evaluation -----------------------------------------------------------------------
with eval_tab:
    path = ROOT / "results" / "results.json"
    if not path.exists():
        st.warning("Run `python evaluate.py` first to create the results.")
    else:
        res = json.loads(path.read_text(encoding="utf-8"))
        i, r, ru = res["intents"], res["recommender"], res["rules"]
        a, b, c = st.columns(3)
        a.metric("Intent accuracy (held-out)", f"{i['logistic_regression']['accuracy']:.0%}",
                 f"+{i['logistic_regression']['accuracy'] - i['keyword_baseline']['accuracy']:.0%} vs keyword rules")
        b.metric("Recommender precision@3", f"{r['content_based_with_history']['precision_at_3']:.2f}",
                 f"+{r['content_based_with_history']['precision_at_3'] - r['random_baseline']['precision_at_3']:.2f} vs random")
        c.metric("Rule engine checks passed", f"{ru['random_checks'] - ru['wrong']}/{ru['random_checks']}")
        figure = ROOT / "results" / "results.png"
        if figure.exists():
            st.image(str(figure))
        st.json(res, expanded=False)
