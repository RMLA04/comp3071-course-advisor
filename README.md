# Course Advisor

An explainable AI study-planning assistant for a Computer Science degree.
COMP3071 Artificial Intelligence, group project.

A student asks questions in plain English ("Can I take Machine Learning next term?",
"What if I fail Linear Algebra?") or opens the **My plan** dashboard, and gets an
answer together with the reasoning behind it.

## What it does

| Behaviour | Method | File |
|---|---|---|
| Language understanding | TF-IDF (words + characters) and logistic regression over 7 intents, entity extraction with typo tolerance, out-of-scope detection | `advisor/nlp.py` |
| Logical reasoning | Horn rules with either/or prerequisites and minimum grades, backward chaining for missing courses | `advisor/rules.py` |
| Planning | Critical-path scheduling of every remaining course into terms, with credit limits, term availability and part-time study; what-if analysis by replanning | `advisor/planner.py` |
| Recommendation | Hybrid: content-based (interests vs course descriptions) plus collaborative (students with similar interests) | `advisor/recommender.py` |

`advisor/router.py` connects the parts and builds the explanation trace shown in the **Why?** panel.

The catalogue has 32 courses modelled on the UCA Computer Science programme (`data/catalogue.json`,
`data/program.json`). All student data is synthetic.

## How to run

Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py              # the web interface, opens http://localhost:8501
python -m pytest                  # all unit and interface tests
python evaluate.py                # evaluation against baselines -> results/
python data/generate_data.py      # regenerate the synthetic students (fixed seed)
```

Run `python evaluate.py` once before opening the **Evaluation** tab.

## The interface

- **My plan**: credits done, courses passed, expected graduation term, courses open next term;
  a roadmap with one card per term; a what-if panel (fail or drop a course, take a term off,
  switch to part-time) that shows the plan before and after; recommended courses with the reason.
- **Chat**: questions in plain English, with a **Why?** panel under each answer.
- **Course map**: the prerequisite graph. Dashed arrows are either/or prerequisites.
- **Evaluation**: the headline numbers and figures from `python evaluate.py`.

## Demo script (about 3 minutes)

The default sample student has failed a course before, which makes the what-if part interesting.

1. **My plan**: read the four numbers and the roadmap. Click **Show new plan** for "Fail a course".
2. **Chat**: `Can I take Machine Learning next term?`, then open **Why?**.
3. `When can I graduate?` and `What if I fail Linear Algebra?`
4. `I like hacking and privacy, what do you suggest?`: interests taken from the question itself.
5. `can i take machne learning`: typo tolerance.
6. `what's the weather`: low confidence, so the advisor asks to rephrase instead of guessing.
7. Tick **Part-time student** in the sidebar and look at the new graduation term.

## Results (from `python evaluate.py`)

| Component | Result | Baseline |
|---|---|---|
| Intent classifier, 70 held-out phrases | 97% accuracy | keyword rules 43% |
| Out-of-scope detection | 12/12 off-topic messages rejected, 65/70 real questions accepted | - |
| Rule engine | 9,900 random checks against an oracle, 0 wrong | - |
| Planner | 118 of 120 plans provably shortest | - |
| Recommender, 112 students, leave-one-out | precision@3 0.71 | random 0.24, popularity 0.22 |

## Project structure

```
app.py                  Streamlit interface
assets/style.css        small style additions to the theme
.streamlit/config.toml  theme
evaluate.py             runs every evaluation file in evaluation/
advisor/
  catalogue.py          course catalogue and programme rules, validation
  nlp.py                intent classifier, entity extractor, keyword baseline
  rules.py              rule engine
  planner.py            graduation planner and what-if analysis
  recommender.py        hybrid recommender
  router.py             CourseAdvisor: message -> answer + trace
evaluation/             eval_nlp.py, eval_rules.py, eval_recommender.py
data/
  catalogue.json        32 courses with prerequisites, credits and terms
  program.json          degree rules (credit limits, pass grade, electives)
  intents_train.json    420 labelled training phrases (60 per intent)
  intents_test.json     70 held-out phrases, written separately
  generate_data.py      synthetic student generator
  students.json         120 synthetic students
tests/                  pytest suite, including tests/test_app.py for the interface
results/                written by evaluate.py (committed so the online Evaluation tab works)
```

## Limitations

- The catalogue is modelled on the UCA programme but simplified; it is not the official catalogue.
- Students are synthetic, so recommender scores are likely optimistic compared with real students.
- Timetable clashes and course capacity are not modelled.
- The advisor understands English only.

## Team

| Member | Part |
|---|---|
| Farahnoz | Language understanding, evaluation runner, interface |
| Adolat | Catalogue, synthetic data, recommender, held-out test phrases |
| Ailin | Rule engine, planner, what-if, router |
| Agakhan | Repository setup |

See `CONTRIBUTING.md` for how we work with branches and pull requests.
