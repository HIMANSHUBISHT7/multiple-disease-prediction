"""Why these models and these questions. Takes a few minutes.

    python compare.py
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import train

OTHERS = {
    "rbf svm": (SVC(), {"C": [0.3, 1, 3], "gamma": [0.01, 0.03, 0.1]}),
    "random forest": (RandomForestClassifier(n_estimators=200, random_state=0), {"min_samples_leaf": [3, 8]}),
    "gradient boosting": (HistGradientBoostingClassifier(random_state=0), {"learning_rate": [0.02, 0.05], "max_depth": [2]}),
}
FOLDS = RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=0)


def score(label, search, rows, y, keys):
    s = cross_val_score(search, train.matrix(rows, keys), y, scoring="roc_auc", cv=FOLDS)
    print(f"{label:48} AUC {s.mean():.3f} +- {s.std():.3f}", flush=True)


def diabetes_with_all_columns():
    """The two columns train.py leaves out, read straight from the file."""
    rows, y = train.read_diabetes()
    data = [l.split(",") for l in (train.ROOT / "data" / "pima_diabetes.arff").read_text().split("\n")
            if l.strip() and l[0] not in "%@"]
    for row, values in zip(rows, data):
        row["skin"], row["insu"] = (float(v) or np.nan for v in values[3:5])
    return rows, y


for name, (rows, y) in (("heart", train.read_heart("cleveland")), ("diabetes", diabetes_with_all_columns())):
    categorical = train.CONDITIONS[name]["categorical"]
    keys = [f["key"] for f in train.CONDITIONS[name]["fields"]]
    logistic = train.search(keys, categorical)
    score(f"{name}: logistic regression", logistic, rows, y, keys)
    preparation = logistic.estimator["prep"]
    for label, (model, grid) in OTHERS.items():
        search = GridSearchCV(Pipeline([("prep", preparation), ("model", model)]),
                              {f"model__{k}": v for k, v in grid.items()}, scoring="roc_auc", cv=5)
        score(f"{name}: {label}", search, rows, y, keys)
    if name == "diabetes":
        wider = keys + ["skin", "insu"]
        score("diabetes: logistic with insulin and skin too", train.search(wider, []), rows, y, wider)
