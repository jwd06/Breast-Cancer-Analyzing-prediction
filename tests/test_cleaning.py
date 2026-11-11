import pandas as pd
import pytest

from main import DATA_PATH, clean


@pytest.fixture(scope="module")
def df():
    return clean(pd.read_csv(DATA_PATH))


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_status_is_binary_with_dead_as_positive(df):
    assert set(df["Status"].unique()) == {0, 1}
    # Dead (1) is the minority class, roughly 15%
    assert df["Status"].mean() < 0.5


def test_leakage_and_duplicate_columns_dropped(df):
    assert "Survival Months" not in df.columns
    assert "differentiate" not in df.columns


def test_grade_is_integer_1_to_4(df):
    assert pd.api.types.is_integer_dtype(df["Grade"])
    assert set(df["Grade"].unique()) == {1, 2, 3, 4}


def test_whitespace_stripped(df):
    assert all(c == c.strip() for c in df.columns)
    for col in df.select_dtypes("object").columns:
        assert (df[col] == df[col].str.strip()).all(), col
    assert "Single" in df["Marital Status"].values


def test_row_count_unchanged(df):
    assert len(df) == 4024
