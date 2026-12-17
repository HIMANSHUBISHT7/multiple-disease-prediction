import json
import pickle

import numpy as np
import pytest

from build_demo import MODELS, build


def test_published_weights_match_the_model_files():
    with open("docs/models.json", encoding="utf-8") as handle:
        published = json.load(handle)
    for name, model in build().items():
        assert published[name]["features"] == model["features"]
        assert published[name]["weights"] == pytest.approx(model["weights"])
        assert published[name]["intercept"] == pytest.approx(model["intercept"])


@pytest.mark.parametrize("name", MODELS)
def test_the_web_rule_gives_the_same_answer_as_the_model(name):
    with open(MODELS[name], "rb") as handle:
        model = pickle.load(handle)
    low, high = model.support_vectors_.min(axis=0), model.support_vectors_.max(axis=0)
    rows = np.random.default_rng(0).uniform(low, high, size=(2000, len(low)))
    web = build()[name]
    ours = (rows @ web["weights"] + web["intercept"]) > 0
    assert 0 < ours.sum() < len(rows)  # both answers occur, so the comparison means something
    assert (ours == (model.predict(rows) == model.classes_[1])).all()
