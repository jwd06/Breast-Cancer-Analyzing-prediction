from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report, confusion_matrix,
    precision_recall_curve, RocCurveDisplay, PrecisionRecallDisplay,
)
from scipy.stats import randint, uniform, loguniform
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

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

    #step 7: evaluate on the test set (once)
    proba = best_model.predict_proba(x_test)[:, 1]
    test_roc_auc = roc_auc_score(y_test, proba)
    test_pr_auc = average_precision_score(y_test, proba)
    print(f"Test ROC-AUC: {test_roc_auc:.3f}")
    print(f"Test PR-AUC:  {test_pr_auc:.3f}")

    def report(threshold):
        pred = (proba >= threshold).astype(int)
        print(f"\nThreshold {threshold:.3f}")
        print(classification_report(y_test, pred, target_names=["Alive", "Dead"], digits=3))
        print("Confusion matrix (rows = true, cols = predicted; Alive, Dead):")
        print(confusion_matrix(y_test, pred))

    report(0.5)

    #threshold tuning: pick it from out-of-fold training predictions so the test set stays untouched
    oof = cross_val_predict(best_model, x_train, y_train, cv=cross_val, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof)
    #precision/recall have one more entry than thresholds; drop the last point
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)[:-1]
    best_threshold = thresholds[f1.argmax()]
    print(f"\nF1-optimal threshold (out-of-fold, training set): {best_threshold:.3f}")
    report(best_threshold)

    #compare against the baseline: cross_validate only fit clones, so fit it here
    pipeline.fit(x_train, y_train)
    baseline_proba = pipeline.predict_proba(x_test)[:, 1]
    print(f"\n{'Test set':<10}{'ROC-AUC':>10}{'PR-AUC':>10}")
    print(f"{'Baseline':<10}{roc_auc_score(y_test, baseline_proba):>10.3f}"
          f"{average_precision_score(y_test, baseline_proba):>10.3f}")
    print(f"{'Tuned':<10}{test_roc_auc:>10.3f}{test_pr_auc:>10.3f}")

    #ROC and precision-recall curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(y_test, baseline_proba, name="Baseline", ax=ax_roc)
    RocCurveDisplay.from_predictions(y_test, proba, name="Tuned", ax=ax_roc, plot_chance_level=True)
    PrecisionRecallDisplay.from_predictions(y_test, baseline_proba, name="Baseline", ax=ax_pr)
    PrecisionRecallDisplay.from_predictions(y_test, proba, name="Tuned", ax=ax_pr, plot_chance_level=True)
    ax_roc.set_title("ROC curve (test set)")
    ax_pr.set_title("Precision-recall curve (test set)")
    plt.tight_layout()
    plt.show()

    #step 8; interpreting resultd 
    pre = best_model.named_steps["preprocess"]
    model = best_model.named_steps["model"]
    #"num__Age" -> "Age", "nom__Estrogen Status_Positive" -> "Estrogen Status_Positive"
    feature_names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

    #gain importance: average loss reduction from splits on each feature
    #keys are f0, f1, ... because the pipeline feeds XGboost a Numpy array
    gain = model.get_booster().get_socre(importance_type="gain")
    importance = (pd.Series({feature_names[int(k[1:])]: v for k, v in gain.items()})
                .reindex(feature_names, fill_value=0).sort_values())

    print("\nGain importance (top 10): ")
    print(importance.sort_values(ascending=False).head(10).round(2))

    #shap on the training set: explaining what the model learned without using the test set again
    x_train_t = pd.DataFrame(pre.transform(x_train), 
    columns=feature_names, index=x_train.index)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(x_train_t)

    #mean |shap| ranking, plus the sign of each feature's
    #effect (corr of valur vs SHAP)
    mean_abs = pd.Series(np.abs(shap_values.values).mean(axis=0),
                         index=feature_names)
    direction = pd.Series(
    [np.corrcoef(x_train_t[c], shap_values.values[:, i])[0, 1]
     if x_train_t[c].std() > 0 else 0
     for i, c in enumerate(feature_names)], index=feature_names)
    print("\nMean |SHAP| (top 10) and direction (+ = higher value -> higher death risk):")

    print(pd.DataFrame({"mena_abs_shap": mean_abs, "direction": direction}).sort_values("mean_abs_shap", ascending=False).head(10).round(3))

    #plot