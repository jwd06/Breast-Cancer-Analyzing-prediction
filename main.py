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
import joblib
import numpy as np
import pandas as pd
import shap

DATA_PATH = Path(__file__).parent / "Breast_Cancer.csv"
MODEL_PATH = Path(__file__).parent / "model.joblib"
PLOTS_DIR = Path(__file__).parent / "plots"


def save_figure(fig, filename: str, right: float = 1.0) -> None:
    """Fit labels inside the figure, then save it to plots/.

    tight_layout fixes the window too (SHAP leaves a fixed 1-inch left margin, which clips
    long feature names). Saving at the figure's own dpi matters on the macOS backend: a
    different dpi resizes the open window's canvas and crops it.
    `right` < 1 reserves space for labels SHAP draws past the axes (bar values, f(x)).
    """
    fig.tight_layout(rect=(0, 0, right, 1))
    fig.savefig(PLOTS_DIR / filename)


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
    PLOTS_DIR.mkdir(exist_ok=True)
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
    #widened after the first search (n_iter=60) put min_child_weight, subsample and
    #scale_pos_weight at the edges of their ranges; that run scored CV PR-AUC 0.410 ± 0.011
    param_distributions = {
        "model__n_estimators": randint(50, 1501),
        "model__max_depth": randint(2, 9),
        "model__learning_rate": loguniform(0.005, 0.3),
        "model__subsample": uniform(0.4, 0.6),
        "model__colsample_bytree": uniform(0.4, 0.6),
        "model__min_child_weight": randint(1, 31),
        "model__gamma": uniform(0, 5),
        "model__scale_pos_weight": uniform(0.5, 6.5),
        "model__reg_lambda": loguniform(1e-3, 10),
        "model__reg_alpha": loguniform(1e-3, 10),
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        #bigger space than the first search, so more draws
        n_iter=150,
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

    #step 9: save the tuned pipeline and its decision threshold together
    #(without the threshold a loaded model would fall back to 0.5)
    joblib.dump({"model": best_model, "threshold": best_threshold}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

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
    save_figure(fig, "roc_pr_curves.png")

    
    # Step 8: Model Interpretation using SHAP

    # Extract trained model and preprocessor
    pre = best_model.named_steps["preprocess"]
    model = best_model.named_steps["model"]

    # Get feature names
    feature_names = [
        n.split("__", 1)[1]
        for n in pre.get_feature_names_out()
    ]

    #tree view: share of total split gain per feature (XGBoost's default importance type)
    gain = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    gain.plot.barh(ax=ax, title="XGBoost gain importance")
    save_figure(fig, "gain_importance.png")

    # Transform training data
    x_train_t = pd.DataFrame(
        pre.transform(x_train),
        columns=feature_names,
        index=x_train.index
    )

    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(x_train_t)

    #show=False so SHAP doesn't open the window before save_figure fixes the layout

    # SHAP summary plot
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    save_figure(plt.gcf(), "shap_beeswarm.png")

    # Overall feature importance
    plt.figure()
    shap.plots.bar(shap_values, max_display=15, show=False)
    save_figure(plt.gcf(), "shap_bar.png", right=0.95)

    #single prediction: how each feature pushed the highest-risk training patient's score
    plt.figure()
    shap.plots.waterfall(shap_values[shap_values.values.sum(axis=1).argmax()], max_display=15, show=False)
    save_figure(plt.gcf(), "shap_waterfall.png", right=0.93)

    #open every figure at once
    plt.show()
