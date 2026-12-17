"""Trains and evaluates the two models, then writes docs/model.json and MODEL_CARD.md.

    python train.py            evaluate, fit and rewrite both files
    python train.py --check    fail if the committed model does not match the data
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
TARGET_SENSITIVITY = 0.85
STRENGTHS = [0.01, 0.03, 0.1, 0.3, 1, 3]
REPEATS = 10


def number(key, label, low, high, optional=False, help=""):
    return {"key": key, "label": label, "min": low, "max": high, "optional": optional, "help": help}


def choice(key, label, options, optional=False, help=""):
    return {"key": key, "label": label, "options": options, "optional": optional, "help": help}


NO_YES = [["No", 0], ["Yes", 1]]
CONDITIONS = {
    "heart": {
        "title": "Heart disease",
        "outcome": "at least one heart artery more than half blocked",
        "population": "303 patients sent for an angiogram at the Cleveland Clinic in the 1980s. "
                      "The values come from a clinical work-up, including an exercise test.",
        "categorical": ["cp", "restecg", "slope", "thal"],
        "basicDrops": ["ca", "thal"],
        "fields": [
            number("age", "Age (years)", 18, 100),
            choice("sex", "Sex", [["Female", 0], ["Male", 1]]),
            choice("cp", "Chest pain", [["Typical angina", 1], ["Atypical angina", 2],
                                        ["Pain that is not angina", 3], ["No chest pain", 4]]),
            number("trestbps", "Resting blood pressure, upper number (mm Hg)", 70, 250),
            number("chol", "Cholesterol (mg/dl)", 80, 700),
            choice("fbs", "Fasting blood sugar above 120 mg/dl", NO_YES),
            choice("restecg", "Resting ECG", [["Normal", 0], ["ST-T wave abnormality", 1],
                                              ["Enlarged left ventricle (likely or definite)", 2]]),
            number("thalach", "Highest heart rate in the exercise test", 60, 220),
            choice("exang", "Exercise brought on angina", NO_YES),
            number("oldpeak", "ST depression in the exercise test (mm)", 0, 10),
            choice("slope", "Slope of the ST segment at peak exercise",
                   [["Upsloping", 1], ["Flat", 2], ["Downsloping", 3]]),
            choice("ca", "Major vessels seen on fluoroscopy", [["0", 0], ["1", 1], ["2", 2], ["3", 3]], True,
                   "Leave empty if not tested: a model without this test is used."),
            choice("thal", "Thallium stress scan", [["Normal", 3], ["Fixed defect", 6], ["Reversible defect", 7]],
                   True, "Leave empty if not tested: a model without this test is used."),
        ],
        "examples": {
            "low": {"age": 41, "sex": 0, "cp": 2, "trestbps": 118, "chol": 204, "fbs": 0, "restecg": 0,
                    "thalach": 172, "exang": 0, "oldpeak": 0.2, "slope": 1, "ca": 0, "thal": 3},
            "high": {"age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 270, "fbs": 0, "restecg": 2,
                     "thalach": 115, "exang": 1, "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7},
        },
    },
    "diabetes": {
        "title": "Diabetes",
        "outcome": "testing positive for diabetes",
        "population": "768 women aged 21 or over of Pima Indian heritage. The model has never seen a man "
                      "or a child, and may be wrong for other groups.",
        "categorical": [],
        "basicDrops": [],
        "fields": [
            number("preg", "Times pregnant", 0, 20),
            number("plas", "Glucose 2 hours after a sugar drink (mg/dl)", 40, 300,
                   help="From an oral glucose tolerance test. A fasting reading is a different measurement."),
            number("pres", "Blood pressure, lower number (mm Hg)", 20, 140, True,
                   "Leave empty if unknown: a typical value is used."),
            number("mass", "Body mass index", 14, 70),
            number("pedi", "Diabetes pedigree score", 0.05, 2.5, True,
                   "The study's family-history score. Leave empty if unknown: a typical value is used."),
            number("age", "Age (years)", 21, 100),
        ],
        "examples": {
            "low": {"preg": 1, "plas": 92, "pres": 68, "mass": 23.5, "pedi": 0.25, "age": 25},
            "high": {"preg": 6, "plas": 172, "pres": 82, "mass": 36.8, "pedi": 0.8, "age": 48},
        },
    },
}


def read_heart(site):
    """UCI processed file: 13 features, then 0 (no disease) to 4. '?' and impossible zeros are missing."""
    keys = [f["key"] for f in CONDITIONS["heart"]["fields"]]
    rows, labels = [], []
    for line in (ROOT / "data" / f"processed.{site}.data").read_text().split():
        values = line.split(",")
        row = {k: None if v == "?" else float(v) for k, v in zip(keys, values[:13])}
        for k in ("trestbps", "chol"):
            if row[k] == 0:
                row[k] = None
        rows.append(row)
        labels.append(int(float(values[13]) > 0))
    return rows, np.array(labels)


def read_diabetes():
    """Pima file. Skin thickness and insulin are dropped: they are often missing and add nothing."""
    columns = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"]
    rows, labels = [], []
    for line in (ROOT / "data" / "pima_diabetes.arff").read_text().splitlines():
        if not line.strip() or line[0] in "%@":
            continue
        values = line.strip().split(",")
        row = {k: float(v) for k, v in zip(columns, values[:8])}
        for k in ("plas", "pres", "mass"):
            if row[k] == 0:  # recorded as 0 when not measured
                row[k] = None
        rows.append(row)
        labels.append(int(values[8] == "tested_positive"))
    return rows, np.array(labels)


def matrix(rows, keys):
    return np.array([[np.nan if r[k] is None else r[k] for k in keys] for r in rows], dtype=float)


def search(keys, categorical):
    """Logistic regression with the penalty chosen by cross-validation; all preparation is inside the folds."""
    numeric = [i for i, k in enumerate(keys) if k not in categorical]
    nominal = [i for i, k in enumerate(keys) if k in categorical]
    parts = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)]
    if nominal:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), encoder), nominal))
    pipe = Pipeline([("prep", ColumnTransformer(parts)), ("model", LogisticRegression(max_iter=5000))])
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return GridSearchCV(pipe, {"model__C": STRENGTHS}, scoring="roc_auc", cv=folds)


def threshold_for(probability, labels):
    """The highest cut-off that still catches TARGET_SENSITIVITY of the positive cases."""
    positives = np.sort(probability[labels == 1])
    return float(positives[int((1 - TARGET_SENSITIVITY) * len(positives))])


def interval(labels, probability):
    """95% bootstrap interval for the ROC AUC."""
    rng, scores = np.random.default_rng(0), []
    while len(scores) < 2000:
        pick = rng.integers(0, len(labels), len(labels))
        if 0 < labels[pick].sum() < len(labels):
            scores.append(roc_auc_score(labels[pick], probability[pick]))
    return [round(float(v), 3) for v in np.percentile(scores, [2.5, 97.5])]


def evaluate(x, y, keys, categorical):
    """Nested cross-validation: every number comes from patients the model and cut-off never saw."""
    probability = np.zeros((REPEATS, len(y)))
    flagged = np.zeros((REPEATS, len(y)), dtype=bool)
    for repeat in range(REPEATS):
        for train, test in StratifiedKFold(5, shuffle=True, random_state=repeat).split(x, y):
            best = search(keys, categorical).fit(x[train], y[train]).best_estimator_
            inner = cross_val_predict(best, x[train], y[train], cv=5, method="predict_proba")[:, 1]
            probability[repeat, test] = best.predict_proba(x[test])[:, 1]
            flagged[repeat, test] = probability[repeat, test] >= threshold_for(inner, y[train])
    average = probability.mean(0)
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    calibration = [[f"{lo:.0%} to {min(hi, 1):.0%}", int(m.sum()), round(float(average[m].mean()), 2),
                    round(float(y[m].mean()), 2)]
                   for lo, hi in zip(edges, edges[1:]) if (m := (average >= lo) & (average < hi)).any()]
    return {
        "auc": round(float(np.mean([roc_auc_score(y, p) for p in probability])), 3),
        "aucInterval": interval(y, average),
        "sensitivity": round(float(flagged[:, y == 1].mean()), 3),
        "specificity": round(float(1 - flagged[:, y == 0].mean()), 3),
        "brier": round(float(((probability - y) ** 2).mean()), 3),
        "calibration": calibration,
    }


def export(best, keys, categorical, x):
    """The fitted pipeline as plain numbers, so the app and the web page need no machine-learning library."""
    prep, coefficient = best["prep"], best["model"].coef_[0]
    numeric = [k for k in keys if k not in categorical]
    nominal = [k for k in keys if k in categorical]
    imputer, scaler = prep.named_transformers_["num"][0], prep.named_transformers_["num"][1]
    terms = [{"key": k, "fill": float(imputer.statistics_[j]), "mean": float(scaler.mean_[j]),
              "scale": float(scaler.scale_[j]), "coef": float(coefficient[j])} for j, k in enumerate(numeric)]
    offset = len(numeric)
    if nominal:
        fill, encoder = prep.named_transformers_["cat"][0], prep.named_transformers_["cat"][1]
        for j, k in enumerate(nominal):
            levels = [float(v) for v in encoder.categories_[j]]
            weights = [float(v) for v in coefficient[offset:offset + len(levels)]]
            offset += len(levels)
            column = x[:, keys.index(k)]
            column = np.where(np.isnan(column), fill.statistics_[j], column)
            average = float(np.mean([weights[levels.index(v)] for v in column]))
            terms.append({"key": k, "fill": float(fill.statistics_[j]), "levels": levels, "weights": weights,
                          "average": average})
    return {"intercept": float(best["model"].intercept_[0]), "terms": terms}


def fit(rows, y, keys, categorical):
    x = matrix(rows, keys)
    best = search(keys, categorical).fit(x, y).best_estimator_
    out_of_fold = cross_val_predict(best, x, y, cv=StratifiedKFold(10, shuffle=True, random_state=0),
                                    method="predict_proba")[:, 1]
    model = export(best, keys, categorical, x)
    model["threshold"] = round(threshold_for(out_of_fold, y), 3)
    return best, model


def build(evaluate_too=True):
    data = {"heart": read_heart("cleveland"), "diabetes": read_diabetes()}
    output, fitted = {}, {}
    for name, condition in CONDITIONS.items():
        rows, y = data[name]
        keys = [f["key"] for f in condition["fields"]]
        entry = {k: condition[k] for k in ("title", "outcome", "population", "fields", "examples", "basicDrops")}
        entry["seen"] = {f["key"]: [float(np.nanmin(matrix(rows, [f["key"]]))), float(np.nanmax(matrix(rows, [f["key"]])))]
                         for f in condition["fields"] if "options" not in f}
        entry["baseRate"] = round(float(y.mean()), 3)
        variants = {"full": keys}
        if condition["basicDrops"]:
            variants["basic"] = [k for k in keys if k not in condition["basicDrops"]]
        entry["metrics"] = {}
        for variant, used in variants.items():
            best, entry[variant] = fit(rows, y, used, condition["categorical"])
            fitted[name, variant] = best, used
            if evaluate_too:
                entry["metrics"][variant] = evaluate(matrix(rows, used), y, used, condition["categorical"])
        output[name] = entry

    if evaluate_too:  # the heart models, unchanged, on patients from three other hospitals
        external = []
        for site, label in (("hungarian", "Budapest"), ("va", "Long Beach veterans"),
                            ("switzerland", "Zurich and Basel")):
            rows, y = read_heart(site)
            item = {"site": label, "patients": len(y), "diseaseShare": round(float(y.mean()), 2)}
            for variant in ("full", "basic"):
                best, used = fitted["heart", variant]
                p = best.predict_proba(matrix(rows, used))[:, 1]
                threshold = output["heart"][variant]["threshold"]
                item[variant] = {"auc": round(float(roc_auc_score(y, p)), 3), "aucInterval": interval(y, p),
                                 "sensitivity": round(float((p[y == 1] >= threshold).mean()), 3),
                                 "specificity": round(float((p[y == 0] < threshold).mean()), 3)}
            external.append(item)
        output["heart"]["external"] = external
    return output, fitted


def card(output):
    pct = lambda v: f"{v:.0%}"
    lines = ["# Model card", "",
             "Written by `train.py`; do not edit by hand. Both models are L2 logistic regression.", "",
             "Every score below comes from patients that the model and its cut-off had not seen "
             f"(5-fold cross-validation inside and outside, repeated {REPEATS} times).",
             f"The cut-off is set to catch about {pct(TARGET_SENSITIVITY)} of true cases, "
             "because missing a case is worse than a false alarm."]
    for name, entry in output.items():
        lines += ["", f"## {entry['title']}", "", f"**Predicts:** {entry['outcome']}.  ",
                  f"**Studied in:** {entry['population']}", "",
                  "| Model | ROC AUC (95% interval) | Cases caught | Healthy correctly cleared | Brier |",
                  "|---|---|---|---|---|"]
        for variant, m in entry["metrics"].items():
            label = "All fields" if variant == "full" else "Without " + " and ".join(entry["basicDrops"])
            lines.append(f"| {label} | {m['auc']} ({m['aucInterval'][0]} to {m['aucInterval'][1]}) | "
                         f"{pct(m['sensitivity'])} | {pct(m['specificity'])} | {m['brier']} |")
        lines += ["", "Do the percentages mean what they say? Predicted against observed, all fields:", "",
                  "| Predicted range | Patients | Average prediction | Share who had it |", "|---|---|---|---|"]
        lines += [f"| {r} | {n} | {pct(p)} | {pct(o)} |" for r, n, p, o in entry["metrics"]["full"]["calibration"]]
        if "external" in entry:
            lines += ["", "### Other hospitals", "",
                      "The Cleveland models, unchanged, on three other hospitals. Fluoroscopy and thallium "
                      "results are mostly missing there, so compare the second model.", "",
                      "| Hospital | Patients | With disease | AUC, all fields | AUC, without ca and thal "
                      "| Cases caught | Healthy cleared |", "|---|---|---|---|---|---|---|"]
            for e in entry["external"]:
                b = e["basic"]
                lines.append(f"| {e['site']} | {e['patients']} | {pct(e['diseaseShare'])} | {e['full']['auc']} | "
                             f"{b['auc']} ({b['aucInterval'][0]} to {b['aucInterval'][1]}) | "
                             f"{pct(b['sensitivity'])} | {pct(b['specificity'])} |")
    lines += ["", "## Limits", "",
              "- A percentage describes patients like those studied, not the general public. About "
              f"{pct(output['heart']['baseRate'])} of the heart patients and {pct(output['diabetes']['baseRate'])} "
              "of the diabetes participants had the condition, far more than in the population.",
              "- The data is small and decades old.",
              "- This is not a medical device and must not be used for any health decision.", ""]
    return "\n".join(lines)


def differs(a, b):
    """True when two models disagree by more than rounding noise."""
    if isinstance(a, dict):
        return a.keys() != b.keys() or any(differs(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) != len(b) or any(differs(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) > 1e-3
    return a != b


def main(check):
    output, _ = build(evaluate_too=not check)
    target = ROOT / "docs" / "model.json"
    if check:
        committed = json.loads(target.read_text(encoding="utf-8"))
        for entry in committed.values():
            entry["metrics"] = {}
            entry.pop("external", None)
        if differs(committed, json.loads(json.dumps(output))):
            sys.exit("docs/model.json does not match the data: run python train.py")
        print("docs/model.json matches the data")
        return
    target.write_text(json.dumps(output, indent=1), encoding="utf-8", newline="\n")
    (ROOT / "MODEL_CARD.md").write_text(card(output), encoding="utf-8", newline="\n")
    print(card(output))


if __name__ == "__main__":
    main("--check" in sys.argv)
