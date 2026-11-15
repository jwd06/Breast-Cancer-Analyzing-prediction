from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from scipy.stats import randint, uniform, loguniform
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
                            eval_metric="logloss", random_state=42,
                            #1 thread per model; parallelism comes from the search's n_jobs
                            n_jobs=1)),
    ])

    cross_val = StratifiedKFold(n_splits=5, shuffle=True, random_state=8)
    baseline = cross_validate(
        pipeline, x_train, y_train,
        cv = cross_val,
        scoring = {"roc_auc" : "roc_auc", "pr_auc": "average_precision"},
    )

    print(f"Baseline ROC-AUC: {baseline['test_roc_auc'].mean():.3f} ± {baseline['test_roc_auc'].std():.3f}")
    print(f"Baseline PR-AUC:  {baseline['test_pr_auc'].mean():.3f} ± {baseline['test_pr_auc'].std():.3f}")

    #step 6: hyperparameter tuning
    #distributions are (loc, scale) for uniform -> range [loc, loc + scale]
    param_distributions = {
        "model__n_estimators": randint(100, 1001),
        "model__max_depth": randint(2, 9),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__min_child_weight": randint(1, 11),
        "model__gamma": uniform(0, 5),
        "model__scale_pos_weight": uniform(1, 6),
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=60,
        #same folds as the baseline so the comparison is fair
        cv=cross_val,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        #PR-AUC focuses on the minority (Dead) class
        refit="pr_auc",
        n_jobs=-1,
        random_state=42,
    )
    search.fit(x_train, y_train)

    best = search.best_index_
    results = search.cv_results_
    print("Best params:")
    for name, value in search.best_params_.items():
        print(f"  {name}: {value:.4g}" if isinstance(value, float) else f"  {name}: {value}")
    print(f"Tuned ROC-AUC: {results['mean_test_roc_auc'][best]:.3f} ± {results['std_test_roc_auc'][best]:.3f}")
    print(f"Tuned PR-AUC:  {results['mean_test_pr_auc'][best]:.3f} ± {results['std_test_pr_auc'][best]:.3f}")

    #already refit on the full training set; evaluated on the test set in step 7
    best_model = search.best_estimator_