"""Writes docs/models.json for the web demo: the weights of the three linear SVM models.

Run after replacing a model:  python build_demo.py
"""

import json
import pickle
from pathlib import Path

MODELS = {
    "heart": "trained_heart_disease_model.sav",
    "diabetes": "trained_diabeties_model.sav",
    "stroke": "trained_brain_stroke_model.sav",
}


def build():
    out = {}
    for name, path in MODELS.items():
        with open(path, "rb") as handle:
            model = pickle.load(handle)
        # a binary linear SVC answers classes_[1] when weights . inputs + intercept > 0
        out[name] = {"features": list(model.feature_names_in_),
                     "weights": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}
    return out


if __name__ == "__main__":
    Path("docs/models.json").write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
