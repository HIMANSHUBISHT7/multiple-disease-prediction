import sys
import types

import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Heart Disease Prediction", "Diabetes Prediction", "Stroke Prediction"]


def open_page(name):
    # option_menu is a browser component the test runner cannot click, so stand in for it
    sys.modules["streamlit_option_menu"] = types.SimpleNamespace(option_menu=lambda *a, **k: name)
    return AppTest.from_file("app.py", default_timeout=60).run()


@pytest.mark.parametrize("name", PAGES)
def test_empty_form_asks_for_values_instead_of_crashing(name):
    at = open_page(name)
    at.button[0].click().run()
    assert not at.exception
    assert "valid numeric values" in at.success[0].value
    assert "Not medical advice" in at.sidebar.warning[0].value


@pytest.mark.parametrize("name", PAGES)
def test_filled_form_gives_a_result(name):
    at = open_page(name)
    for box in at.number_input:
        assert box.min == 0
        box.set_value(1.0)
    for box in at.selectbox:
        box.select_index(0)
    at.button[0].click().run()
    assert not at.exception
    assert at.success[0].value.startswith("The patient is")
