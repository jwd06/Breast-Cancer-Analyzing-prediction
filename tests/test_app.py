from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from main import MODEL_PATH

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app" / "app.py")

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run main.py to create model.joblib")


def new_app():
    return AppTest.from_file(APP_PATH, default_timeout=120).run()


def set_inputs(at, **values):
    #widgets are looked up by their label; the labels carry the allowed range
    for label, value in values.items():
        for group in (at.number_input, at.selectbox):
            matches = [w for w in group if w.label == label]
            if matches:
                matches[0].set_value(value)
                break
        else:
            raise KeyError(label)


def shown_text(at):
    return " ".join(str(el.value) for el in [*at.get("html"), *at.markdown])


def test_page_loads_without_errors():
    at = new_app()
    assert not at.exception


@needs_model
def test_defaults_give_low_risk_result():
    at = new_app()
    at.button[0].click().run()
    assert not at.exception and not at.error
    text = shown_text(at)
    assert "3%" in text and "Not higher risk" in text


@needs_model
def test_high_risk_patient_is_flagged():
    at = new_app()
    set_inputs(
        at, **{
            "Age · 30–69": 62, "Race": "Black", "Marital status": "Widowed", "Grade": 3,
            "T stage": "T3", "N stage": "N3", "6th edition stage": "IIIC",
            "Tumour size, mm · 1–140": 70, "Nodes examined": 25, "Nodes positive": 18,
        }
    )
    at.get("segmented_control")[0].set_value("Negative")
    at.get("segmented_control")[1].set_value("Negative")
    at.button[0].click().run()
    assert not at.exception and not at.error
    text = shown_text(at)
    assert "Higher risk" in text and "Not higher risk" not in text


def test_more_positive_than_examined_nodes_shows_error_only():
    at = new_app()
    set_inputs(at, **{"Nodes examined": 5, "Nodes positive": 10})
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) == 1 and "can't be more than nodes examined" in at.error[0].value
    assert "Probability of death" not in shown_text(at)
