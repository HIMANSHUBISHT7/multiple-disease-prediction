import pytest
from streamlit.testing.v1 import AppTest

from model import MODELS, predict


def fill(at, condition, values):
    at.radio[0].set_value(condition).run()
    spec = MODELS[condition]
    for field in spec["fields"]:
        key = f"{condition}-{field['key']}"
        kind = at.selectbox if "options" in field else at.number_input
        if field["key"] in values:
            kind(key=key).set_value(values[field["key"]])
    at.button[0].click().run()
    return at


@pytest.fixture
def app():
    return AppTest.from_file("app.py", default_timeout=60).run()


@pytest.mark.parametrize("condition", MODELS)
def test_empty_form_names_what_is_needed(app, condition):
    fill(app, condition, {})
    assert not app.exception and "needed" in app.error[0].value
    assert "not a medical test" in app.warning[0].value


@pytest.mark.parametrize("condition", MODELS)
@pytest.mark.parametrize("example, side", [("low", "Below"), ("high", "Above")])
def test_screen_shows_the_same_answer_as_the_model(app, condition, example, side):
    values = MODELS[condition]["examples"][example]
    fill(app, condition, values)
    assert not app.exception and not app.error
    assert app.metric[0].value == f"{predict(condition, values)['probability']:.0%}"
    assert app.success[0].value.startswith(side)
