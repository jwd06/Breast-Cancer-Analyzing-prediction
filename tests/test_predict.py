import pandas as pd
import pytest

from main import DATA_PATH, MODEL_PATH, clean, predict

#model.joblib is committed; these tests skip if it is missing (run `python main.py` to create it)
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run main.py to create model.joblib")


@pytest.fixture(scope="module")
def new_patients():
    #raw CSV rows without the outcome columns, as a newly diagnosed patient would arrive
    return pd.read_csv(DATA_PATH).sample(5, random_state=0).drop(columns=["Status", "Survival Months"])


def test_clean_accepts_rows_without_outcome_columns(new_patients):
    cleaned = clean(new_patients)
    assert "Status" not in cleaned.columns
    assert len(cleaned) == 5


@needs_model
def test_predict_returns_one_row_per_patient(new_patients):
    result = predict(new_patients)
    assert list(result.columns) == ["death_probability", "high_risk"]
    assert result.index.equals(new_patients.index)


@needs_model
def test_predict_probabilities_and_flags(new_patients):
    import joblib

    threshold = joblib.load(MODEL_PATH)["threshold"]
    result = predict(new_patients)
    assert result["death_probability"].between(0, 1).all()
    assert result["high_risk"].dtype == bool
    assert (result["high_risk"] == (result["death_probability"] >= threshold)).all()


@needs_model
def test_predict_ignores_outcome_columns_if_present(new_patients):
    #the same patients with Status and Survival Months left in must score identically
    full = pd.read_csv(DATA_PATH).loc[new_patients.index]
    pd.testing.assert_frame_equal(predict(full), predict(new_patients))
