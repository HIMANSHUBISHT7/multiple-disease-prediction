"""Prediction from docs/model.json, in plain Python. docs/predict.js is the same logic for the web page."""
import json
import math
from pathlib import Path

MODELS = json.loads((Path(__file__).parent / "docs" / "model.json").read_text(encoding="utf-8"))


def check(spec, values):
    """Numbers for every field (None where an optional one is empty). Raises ValueError naming each problem."""
    clean, problems = {}, []
    for field in spec["fields"]:
        key, label, raw = field["key"], field["label"], values.get(field["key"])
        clean[key] = None
        if raw is None or raw == "":
            if not field["optional"]:
                problems.append(f"{label}: needed")
            continue
        value = float(raw)
        if "options" in field:
            if value not in [v for _, v in field["options"]]:
                problems.append(f"{label}: not one of the choices")
                continue
        elif not field["min"] <= value <= field["max"]:  # also rejects NaN
            problems.append(f"{label}: must be from {field['min']} to {field['max']}")
            continue
        clean[key] = value
    if problems:
        raise ValueError("; ".join(problems))
    return clean


def predict(condition, values):
    spec = MODELS[condition]
    clean = check(spec, values)
    variant = "basic" if any(clean[k] is None for k in spec["basicDrops"]) else "full"
    model = spec[variant]
    score, factors, assumed = model["intercept"], [], []
    for term in model["terms"]:
        key, x = term["key"], clean[term["key"]]
        missing = x is None
        if missing:
            x = term["fill"]
            assumed.append(key)
        if "levels" in term:
            part = term["weights"][term["levels"].index(x)] if x in term["levels"] else 0.0
            effect = part - term["average"]
        else:
            part = effect = term["coef"] * (x - term["mean"]) / term["scale"]
        score += part
        if not missing:
            factors.append((key, effect))
    probability = 1 / (1 + math.exp(-score))
    return {
        "probability": probability,
        "flagged": probability >= model["threshold"],
        "threshold": model["threshold"],
        "variant": variant,
        "factors": sorted(factors, key=lambda f: -abs(f[1])),  # compared with the average study patient
        "assumed": assumed,
        "unusual": [k for k, (low, high) in spec["seen"].items()
                    if clean[k] is not None and not low <= clean[k] <= high],
    }
