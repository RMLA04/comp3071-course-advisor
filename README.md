<<<<<<< HEAD
# Course Advisor

An explainable AI study-planning assistant. COMP3071 Artificial Intelligence, Assignment 3.

A student asks questions in plain English ("Can I take Machine Learning next term?")
and gets an answer together with the reasoning behind it: the recognised intent,
the rule derivation and the similarity scores.

## Intelligent behaviours

| Behaviour | Method | File |
|---|---|---|
| Language understanding | TF-IDF + logistic regression intent classifier, entity extraction with typo tolerance | `advisor/nlp.py` |
| Logical reasoning | Horn rule for eligibility, backward chaining for missing courses, forward chaining for the shortest plan | `advisor/rules.py` |
| Recommendation | Content-based filtering with cosine similarity and a score threshold | `advisor/recommender.py` |

`advisor/router.py` connects the three parts and builds the explanation trace.

## How to run

Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py          # the web interface, opens http://localhost:8501
```

Other commands:

```bash
python -m pytest              # 82 unit and end-to-end tests
python evaluate.py            # evaluation against baselines -> results/
python data/generate_data.py  # regenerate the synthetic students (fixed seed)
```

## Demo script (about 3 minutes)

Use the default profile (Programming and Statistics completed; interests: data analysis,
statistics, prediction). Open the "Why?" panel under each answer.

1. `Can I take Machine Learning next term?` - No, Linear Algebra is missing; earliest term 2.
2. `What do I need before Cybersecurity?` - a 3-term plan found by forward chaining.
3. `What can I take now?` - eligible courses, ordered by interest match.
4. `Recommend me a course` - recommendations with matched terms and eligibility status.
5. `I like hacking and privacy, what do you suggest?` - interests taken from the question itself.
6. `can i take machne learning` - typo tolerance.
7. `hello there` - low confidence, so the advisor asks for clarification instead of guessing.
8. Add Linear Algebra in the sidebar, open the **Course map** tab, then repeat question 1.

## Project structure

```
app.py                  Streamlit interface (chat, course map, evaluation)
evaluate.py             evaluation of every component against baselines
advisor/
  catalogue.py          course catalogue, validation (unknown prerequisites, cycles)
  nlp.py                intent classifier, entity extractor, keyword baseline
  rules.py              rule engine: eligibility, backward and forward chaining
  recommender.py        content-based recommender
  router.py             CourseAdvisor: message -> answer + trace
data/
  catalogue.json        16 courses with descriptions and prerequisites
  intents_train.json    125 labelled phrases (25 per intent)
  intents_test.json     50 held-out phrases (10 per intent), written separately
  generate_data.py      synthetic student generator
  students.json         90 synthetic students
tests/                  pytest suite
results/                results.json and figures written by evaluate.py
```

## Data

All data is synthetic and was created for this project. No real student records are used.

## Limitations

- The catalogue is a small invented programme, not the real university catalogue.
- The recommender ground truth comes from the same generator that writes the student
  interests, so the recommender scores are optimistic compared with real students.
- Timetables, course capacity and credit limits are not modelled.
- The advisor understands English only.
=======
# comp3071-course-advisor
>>>>>>> 99cf957cbf6193be8ac8c3da836efbd85078b9c3
