# Heart disease and diabetes risk demo

Two explainable models that estimate a risk, show what moved the estimate, and say how often they are
wrong. **Not medical advice.**

**[Try the live demo](https://himanshubisht7.github.io/multiple-disease-prediction/)**. It runs in your browser and sends nothing anywhere.

## Results

Every number comes from patients the model had not seen. Full detail in the [model card](MODEL_CARD.md).

| Model | ROC AUC | Cases caught | Healthy cleared |
|---|---|---|---|
| Heart disease | 0.91 | 85% | 80% |
| Heart disease, without scan results | 0.87 | 84% | 70% |
| Diabetes | 0.83 | 85% | 64% |

The heart model was also run, unchanged, on three other hospitals: AUC 0.89 in Budapest, but 0.75 in
Long Beach and Zurich/Basel (without scan results), where the cut-off raises many false alarms.

## What was wrong before, and how it was fixed

This started as a student app with three saved models and no training code.

| Problem found | Fix |
|---|---|
| The heart model was trained on a file with reversed labels and renumbered codes, so the app first gave the opposite answer. | Retrained on the original UCI files, using their documented codes. |
| The old diabetes model missed 43% of diabetic patients, even on the data it learned from. | Cut-off chosen to catch 85% of cases. |
| Nothing could be reproduced or checked. | `train.py` rebuilds both models and every number; CI verifies it. |
| Any number was accepted, including a glucose of 0. | Impossible values are refused; values the study never saw are flagged. |
| The stroke model used data whose origin cannot be verified. | Removed, see below. |

### Why there is no stroke model

The usual public stroke dataset has no documented origin, and a
[2026 study in BMC Medicine](https://doi.org/10.1186/s12916-026-04981-y) found signs that it is
unreliable and advised against using it. A model cannot be more correct than its data.

## Choices

- **Logistic regression.** In nested cross-validation it matched or beat an RBF SVM, a random forest
  and gradient boosting on both datasets, and its reasoning can be shown.
- **Two heart models.** Fluoroscopy and thallium results often do not exist. Instead of guessing them,
  a second model trained without them is used.
- **Fewer diabetes questions.** Insulin and skin thickness did not improve the score, so they are not asked.
- **One set of numbers.** `train.py` writes `docs/model.json`; the Python app and the web page both read it,
  and a test checks they agree with scikit-learn on every study patient.

## Run

Needs Python 3.11.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain and test (Node is needed for the web page test):

```bash
pip install -r requirements-train.txt
python train.py      # rebuilds the models and MODEL_CARD.md
python compare.py    # why logistic regression, and why these questions
pytest
```

Data credits and licences: [data/SOURCES.md](data/SOURCES.md).
