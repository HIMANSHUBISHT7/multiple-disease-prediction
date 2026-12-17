# Model card

Written by `train.py`; do not edit by hand. Both models are L2 logistic regression.

Every score below comes from patients that the model and its cut-off had not seen (5-fold cross-validation inside and outside, repeated 10 times).
The cut-off is set to catch about 85% of true cases, because missing a case is worse than a false alarm.

## Heart disease

**Predicts:** at least one heart artery more than half blocked.  
**Studied in:** 303 patients sent for an angiogram at the Cleveland Clinic in the 1980s. The values come from a clinical work-up, including an exercise test.

| Model | ROC AUC (95% interval) | Cases caught | Healthy correctly cleared | Brier |
|---|---|---|---|---|
| All fields | 0.908 (0.882 to 0.944) | 85% | 80% | 0.121 |
| Without ca and thal | 0.87 (0.837 to 0.913) | 84% | 70% | 0.146 |

Do the percentages mean what they say? Predicted against observed, all fields:

| Predicted range | Patients | Average prediction | Share who had it |
|---|---|---|---|
| 0% to 20% | 93 | 11% | 5% |
| 20% to 40% | 64 | 30% | 27% |
| 40% to 60% | 34 | 49% | 44% |
| 60% to 80% | 37 | 69% | 84% |
| 80% to 100% | 75 | 90% | 95% |

### Other hospitals

The Cleveland models, unchanged, on three other hospitals. Fluoroscopy and thallium results are mostly missing there, so compare the second model.

| Hospital | Patients | With disease | AUC, all fields | AUC, without ca and thal | Cases caught | Healthy cleared |
|---|---|---|---|---|---|---|
| Budapest | 294 | 36% | 0.895 | 0.891 (0.849 to 0.927) | 84% | 77% |
| Long Beach veterans | 200 | 74% | 0.722 | 0.748 (0.666 to 0.825) | 87% | 39% |
| Zurich and Basel | 123 | 93% | 0.728 | 0.754 (0.589 to 0.9) | 85% | 38% |

## Diabetes

**Predicts:** testing positive for diabetes.  
**Studied in:** 768 women aged 21 or over of Pima Indian heritage. The model has never seen a man or a child, and may be wrong for other groups.

| Model | ROC AUC (95% interval) | Cases caught | Healthy correctly cleared | Brier |
|---|---|---|---|---|
| All fields | 0.834 (0.808 to 0.865) | 85% | 64% | 0.158 |

Do the percentages mean what they say? Predicted against observed, all fields:

| Predicted range | Patients | Average prediction | Share who had it |
|---|---|---|---|
| 0% to 20% | 284 | 12% | 7% |
| 20% to 40% | 214 | 29% | 32% |
| 40% to 60% | 115 | 49% | 49% |
| 60% to 80% | 104 | 70% | 76% |
| 80% to 100% | 51 | 86% | 84% |

## Limits

- A percentage describes patients like those studied, not the general public. About 46% of the heart patients and 35% of the diabetes participants had the condition, far more than in the population.
- The data is small and decades old.
- This is not a medical device and must not be used for any health decision.
