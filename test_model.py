import json
import shutil
import subprocess

import numpy as np
import pytest

import train
from model import MODELS, predict

HEART, DIABETES = MODELS["heart"], MODELS["diabetes"]


def study_rows():
    """Every training patient, as the forms would send them."""
    for name, (rows, _) in (("heart", train.read_heart("cleveland")), ("diabetes", train.read_diabetes())):
        keys = {f["key"] for f in MODELS[name]["fields"]}
        required = {f["key"] for f in MODELS[name]["fields"] if not f["optional"]}
        for row in rows:
            if all(row[k] is not None for k in required):
                yield name, {k: v for k, v in row.items() if k in keys}


def test_data_is_complete():
    assert len(train.read_heart("cleveland")[0]) == 303
    assert len(train.read_diabetes()[0]) == 768


def test_every_study_patient_passes_validation():
    assert sum(1 for name, row in study_rows() if predict(name, row)) > 1000


def test_plain_python_matches_scikit_learn():
    output, fitted = train.build(evaluate_too=False)
    assert not train.differs(
        {n: {v: MODELS[n][v] for v in ("full", "basic") if v in MODELS[n]} for n in MODELS},
        {n: {v: output[n][v] for v in ("full", "basic") if v in output[n]} for n in output})
    for name, row in study_rows():
        result = predict(name, row)
        best, keys = fitted[name, result["variant"]]
        expected = best.predict_proba(train.matrix([row], keys))[0, 1]
        assert result["probability"] == pytest.approx(expected, abs=2e-3)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_web_page_gives_the_same_numbers_as_python():
    cases = list(study_rows())
    script = ("const {predict}=require('./docs/predict.js');const m=require('./docs/model.json');"
              "const c=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "console.log(JSON.stringify(c.map(([n,v])=>predict(m[n],v))))")
    done = subprocess.run(["node", "-e", script], input=json.dumps(cases), capture_output=True, text=True,
                          check=True, cwd=train.ROOT)
    for (name, row), web in zip(cases, json.loads(done.stdout)):
        here = predict(name, row)
        assert web["probability"] == pytest.approx(here["probability"], abs=1e-12)
        assert (web["flagged"], web["variant"], web["unusual"]) == (here["flagged"], here["variant"], here["unusual"])


@pytest.mark.parametrize("name", MODELS)
def test_examples_land_on_the_right_side(name):
    low = predict(name, MODELS[name]["examples"]["low"])
    high = predict(name, MODELS[name]["examples"]["high"])
    assert not low["flagged"] and high["flagged"]
    assert low["probability"] < 0.15 < 0.75 < high["probability"]


@pytest.mark.parametrize("name, key, lower, higher", [
    ("heart", "ca", 0, 3), ("heart", "exang", 0, 1), ("heart", "oldpeak", 0, 4),
    ("heart", "thalach", 190, 100), ("heart", "sex", 0, 1), ("heart", "thal", 3, 7),
    ("diabetes", "plas", 90, 180), ("diabetes", "mass", 22, 45), ("diabetes", "pedi", 0.1, 1.5),
    ("diabetes", "preg", 0, 10),
])
def test_known_risk_factors_raise_the_estimate(name, key, lower, higher):
    base = MODELS[name]["examples"]["low"]
    assert predict(name, {**base, key: lower})["probability"] < predict(name, {**base, key: higher})["probability"]


def test_missing_scan_results_use_the_model_trained_without_them():
    person = {k: v for k, v in HEART["examples"]["high"].items() if k not in ("ca", "thal")}
    result = predict("heart", person)
    assert result["variant"] == "basic" and not result["assumed"]


def test_unknown_optional_values_are_reported_not_hidden():
    person = {k: v for k, v in DIABETES["examples"]["high"].items() if k != "pedi"}
    assert predict("diabetes", person)["assumed"] == ["pedi"]


@pytest.mark.parametrize("change", [{"plas": 0}, {"plas": None}, {"age": 12}, {"mass": -1},
                                    {"mass": float("nan")}, {"age": "abc"}])
def test_impossible_values_are_refused(change):
    with pytest.raises(ValueError):
        predict("diabetes", {**DIABETES["examples"]["low"], **change})


def test_values_the_study_never_saw_are_flagged():
    assert predict("heart", {**HEART["examples"]["low"], "age": 90})["unusual"] == ["age"]


def test_reported_accuracy_is_present_and_sane():
    for spec in MODELS.values():
        for metrics in spec["metrics"].values():
            low, high = metrics["aucInterval"]
            assert 0.7 < low <= metrics["auc"] <= high < 0.99
            assert np.isclose(metrics["sensitivity"], train.TARGET_SENSITIVITY, atol=0.05)
