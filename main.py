from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier
import pandas as pd

DATA_PATH = Path(__file__).parent / "Breast_Cancer.csv"


def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Step 2 cleaning: only steps that don't learn from the data."""
    data = data.copy()
    #strip whitespaces
    data.columns = data.columns.str.strip()
    #strip whitespace from all text values
    obj_cols = data.select_dtypes("object").columns
    data[obj_cols] = data[obj_cols].apply(lambda col: col.str.strip())
    #columns to drop from the dataset
    columns_to_drop = ["differentiate", "Survival Months"]
    #modified data
    data = data.drop(columns=columns_to_drop)
    #turning dead or alive to binary (Dead is the positive class)
    data["Status"] = data["Status"].map({"Alive" : 0, "Dead" : 1})
    #convert grade to number
    data["Grade"] = data["Grade"].replace({"anaplastic; Grade IV": "4"}).astype(int)
    #verify no NaNs were introduced during cleaning
    assert data.isna().sum().sum() == 0, "NaNs introduced during cleaning"
    return data


if __name__ == "__main__":
    #read the dataset
    data = clean(pd.read_csv(DATA_PATH))
    print(data["Status"].value_counts(dropna=False))
    print(data["Grade"].value_counts(dropna=False))
    #features and target
    y = data["Status"]
    x = data.drop(columns="Status")

    #train/test split
    x_train, x_test, y_train, y_test = train_test_split(

        x, y, 
        test_size = 0.2,
        stratify = y,
        random_state = 42
    )

    #test values, need to be change later 
    print(y_train.value_counts(normalize=True))
    print(y_test.value_counts(normalize=True))  
    print(x_train.shape, x_test.shape)
    print(y_train.mean(), y_test.mean())

    #building a pipeline for training
    numeric = [
        "Age",
        "Tumor Size",
        "Regional Node Examined",
        "Reginol Node Positive",
        "Grade"
    ]
    ordinal = [
        "T Stage",
        "N Stage",
        "6th Stage",
    ]
    nominal = [
        "Race",
        "Marital Status",
        "A Stage",
        "Estrogen Status",
        "Progesterone Status"
    ]

    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("ord", OrdinalEncoder(categories=[
            ["T1", "T2", "T3", "T4"],
            ["N1", "N2", "N3"],
            ["IIA", "IIB", "IIIA", "IIIB", "IIIC"],
        ]), ordinal),
        ("nom", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), nominal),
    ])

    pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", XGBClassifier(scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
                            eval_metric="logloss", random_state=42)),
    ])

    cross_val = StratifiedKFold(n_splits=5, shuffle=True, random_state=8)
    baseline = cross_validate(
        pipeline, x_train, y_train,
        cv = cross_val,
        scoring = {"roc_auc" : "roc_auc", "pr_auc": "average_precision"},
    )

    print(f"Baseline ROC-AUC: {baseline['test_roc_auc'].mean():.3f} ± {baseline['test_roc_auc'].std():.3f}")
    print(f"Baseline PR-AUC:  {baseline['test_pr_auc'].mean():.3f} ± {baseline['test_pr_auc'].std():.3f}")