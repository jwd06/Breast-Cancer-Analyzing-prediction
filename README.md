# Predicting Breast Cancer Mortality with XGBoost

This project trains a gradient-boosted tree model to flag which breast cancer patients are at higher risk of dying, using only what is known about them at diagnosis: age, tumor stage and size, grade, hormone receptor status, lymph node counts and a few demographic fields. After tuning, the model's PR-AUC rose from 0.284 to 0.415 in cross-validation (0.276 to 0.361 on the held-out test set), against a chance level of about 0.15. SHAP then breaks every prediction down feature by feature, so you can see why a patient was flagged.

Everything runs from one script, `main.py`. The rest of this README explains what that script does, why each choice was made, and what came out of it, so you don't need to read the code to follow along.

---

## The data

The dataset is the SEER Breast Cancer dataset (NCI SEER Program, November 2017 release), available on Kaggle and IEEE DataPort. It covers **4,024 women** diagnosed between 2006 and 2010 with infiltrating duct or lobular carcinoma. Each row is one patient with 16 columns.

The target is `Status`: whether the patient was alive or dead at the end of follow-up.

| Status | Patients | Share |
|---|---|---|
| Alive | 3,408 | 84.7% |
| Dead | 616 | 15.3% |

That imbalance shapes the whole project. A model that predicts "Alive" for everyone is 85% accurate and completely useless, so accuracy isn't reported as a headline number anywhere. The two metrics used instead:

- **ROC-AUC**: how well the model ranks a random dead patient above a random alive one. 0.5 is a coin flip.
- **PR-AUC** (average precision): how precise the model is across all levels of recall on the *Dead* class. Its chance level equals the share of positives, about 0.15. This is the main metric because it only rewards finding the minority class, which is the class that matters.

## Cleaning

The `clean()` function only does things that don't learn from the data. Anything that does learn (like an encoder figuring out which categories exist) goes inside the model pipeline instead, so it is fit separately on each training fold and never sees validation or test rows.

1. **Strip whitespace** from column names and text values. The raw CSV has a header called `"T Stage "` with a trailing space, which breaks any code that looks up `"T Stage"`.
2. **Map the target** to numbers: `Alive → 0`, `Dead → 1`. Dead is the positive class because that is what the model is trying to find.
3. **Fix `Grade`.** It is mostly `1`, `2`, `3`, but the highest grade is stored as the string `"anaplastic; Grade IV"`. That becomes `4` and the column is cast to an integer.
4. **Check for NaNs.** An assertion fails if any of the steps above produced a missing value (for example, from a status label that didn't match the map).

These steps are covered by unit tests in `tests/test_cleaning.py`, which run on every push through GitHub Actions.

### Columns removed

Two columns are dropped before modelling.

**`Survival Months` (target leakage).** This is how long each patient was followed. It looks like a harmless numeric feature, but it is partly a record of the outcome: a patient who died early has a short follow-up by definition. A model trained with it would learn "short follow-up means dead" and score well for the wrong reason, and the column wouldn't exist yet for a newly diagnosed patient anyway. It is the right variable for a survival model (see [Next steps](#next-steps)), but not for this classifier.

**`differentiate` (duplicate of `Grade`).** This column holds text labels like "Poorly differentiated" and "Moderately differentiated". Tumor grade *is* a measure of differentiation, so each label lines up with a grade number. Keeping both would give the model the same signal twice and split credit between them when interpreting it.

## Turning columns into numbers

XGBoost needs numeric input. The 13 remaining features are split into three groups, each handled by its own transformer inside a scikit-learn `ColumnTransformer`:

| Group | Columns | Transformer | Why |
|---|---|---|---|
| Numeric | Age, Tumor Size, Regional Node Examined, Reginol Node Positive, Grade | `passthrough` | Already numbers. Tree models split on thresholds, so scaling or normalising changes nothing. |
| Ordinal | T Stage, N Stage, 6th Stage | `OrdinalEncoder` with an explicit order | These stages have a real order. T1 < T2 < T3 < T4, N1 < N2 < N3, IIA < IIB < IIIA < IIIB < IIIC. Passing the order by hand stops the encoder from sorting alphabetically, and lets a tree split on "stage IIIA or later". |
| Nominal | Race, Marital Status, A Stage, Estrogen Status, Progesterone Status | `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` | No natural order, so each category gets its own 0/1 column. `drop="if_binary"` keeps a single column for two-valued features (e.g. `Estrogen Status_Positive`) instead of two that mirror each other. `handle_unknown="ignore"` means an unseen category at prediction time becomes all zeros instead of crashing. |

(`Reginol Node Positive` is spelled that way in the source data; the name is kept to match it.)

After encoding there are 19 model inputs. The `ColumnTransformer` and the `XGBClassifier` are chained in a single `Pipeline`, so cross-validation refits the encoders inside each fold and the saved model takes raw cleaned rows as input.

## How the model is validated

- **Train/test split:** 80/20, stratified on `Status` so both sides keep the 15% death rate. That gives 3,219 training patients (493 deaths) and 805 test patients (123 deaths). The test set is used exactly once, after all tuning is finished.
- **Cross-validation:** 5-fold `StratifiedKFold` on the training set. The *same* folds (fixed seed) are used for the baseline and for the hyperparameter search, so any difference between them comes from the model settings and not from a luckier split.

## Baseline

The baseline is XGBoost with default settings plus one standard fix for imbalance: `scale_pos_weight = 3408 / 616 ≈ 5.5`, which makes each death count about 5.5 times as much as a survival in the loss.

| Baseline | ROC-AUC | PR-AUC |
|---|---|---|
| 5-fold CV (training set) | 0.630 ± 0.008 | 0.284 ± 0.010 |

That's better than chance, but not by much. Default XGBoost grows fairly deep trees for 100 rounds, which on 3,000 noisy rows mostly memorises the training folds.

## Hyperparameter tuning

Tuning uses `RandomizedSearchCV` with **150 random draws** from the distributions below, each scored by 5-fold CV. The search ranks candidates by **PR-AUC** (`refit="pr_auc"`) and also records ROC-AUC. The winner is refit on the full training set.

The search ran in two rounds. The first used narrower ranges and 60 draws and reached CV PR-AUC 0.410 ± 0.011, but three of its best values sat right at the edge of their ranges: `min_child_weight` at the top (10), and `subsample` (0.61) and `scale_pos_weight` (1.04) at the bottom. A best value on the boundary usually means the real optimum lies outside it, so those ranges were widened, L1/L2 regularisation was added to the search, and the number of draws went up to 150.

| Hyperparameter | What it controls | Search range | Chosen |
|---|---|---|---|
| `n_estimators` | Number of trees | 50–1500 | 778 |
| `learning_rate` | How much each tree contributes (log-uniform) | 0.005–0.3 | 0.058 |
| `max_depth` | Maximum depth of each tree | 2–8 | 4 |
| `min_child_weight` | Minimum amount of data a leaf must hold | 1–30 | 13 |
| `gamma` | Minimum loss reduction needed to make a split | 0–5 | 2.40 |
| `subsample` | Fraction of rows each tree sees | 0.4–1.0 | 0.69 |
| `colsample_bytree` | Fraction of features each tree sees | 0.4–1.0 | 0.64 |
| `reg_lambda` | L2 penalty on leaf weights (log-uniform) | 0.001–10 | 1.32 |
| `reg_alpha` | L1 penalty on leaf weights (log-uniform) | 0.001–10 | 2.76 |
| `scale_pos_weight` | Extra weight on the Dead class | 0.5–7.0 | 0.76 |

Read together, the chosen values describe a heavily regularised model. Trees are shallow (depth 4), every leaf needs a fair amount of data behind it (`min_child_weight` 13), splits must earn their place (`gamma` 2.4), each tree sees only about two-thirds of the rows and features, and both L1 and L2 penalties are active. With a modest learning rate, it takes several hundred trees to build up the signal. This fits the data: a few thousand patients and an outcome that depends on far more than 14 columns can capture, so the model gains more from refusing to chase noise than from extra capacity.

The most interesting choice is `scale_pos_weight = 0.76`. The usual advice for an 85/15 split is to set it around 5.5, and that's what the baseline did. The search preferred *no* upweighting at all. A likely reason: upweighting the minority class distorts the predicted probabilities and makes the trees fit the rare deaths more aggressively, which hurts ranking on unseen data. Since ROC-AUC and PR-AUC only care about ranking, the model does better left unweighted, and the imbalance is handled later by moving the decision threshold (see below).

## Results

| | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| Baseline | 0.630 ± 0.008 | 0.284 ± 0.010 | 0.653 | 0.276 |
| **Tuned** | **0.752 ± 0.018** | **0.415 ± 0.017** | **0.726** | **0.361** |
| Chance | 0.5 | ≈ 0.15 | 0.5 | ≈ 0.15 |

Tuning improved PR-AUC by about 46% in cross-validation and 31% on the test set, and ROC-AUC by roughly 0.07–0.12. The test scores are a little below the CV scores, which is expected: 150 search candidates were each chosen partly for doing well on those same folds, so CV is slightly optimistic. The test set, untouched until now, gives the honest number.

![ROC and precision-recall curves for the baseline and tuned models on the test set](plots/roc_pr_curves.png)

The tuned curve (orange) sits above the baseline across nearly the whole range. On the precision-recall plot, its advantage is largest at low to moderate recall: among the patients it is most confident about, roughly half to 60% actually died, compared with 30–45% for the baseline.

## Choosing a decision threshold

A probability isn't a decision. By default a classifier says "Dead" when the predicted probability is at least 0.5, and for this model that default is nearly useless:

**Threshold 0.5** on the test set:

| | Predicted Alive | Predicted Dead |
|---|---|---|
| **Actually Alive** | 675 | 7 |
| **Actually Dead** | 115 | 8 |

It catches **8 of the 123 deaths** (recall 6.5%). Accuracy is 84.8%, barely above the 84.7% you'd get by predicting "Alive" for everyone.

A better threshold is picked by maximising F1 on the Dead class. To keep the test set clean, the threshold is chosen from **out-of-fold predictions on the training set**: `cross_val_predict` gives each training patient a probability from a model that never saw them, and the threshold that gives the best F1 on those predictions is **0.156**.

**Threshold 0.156** on the test set:

| | Predicted Alive | Predicted Dead |
|---|---|---|
| **Actually Alive** | 532 | 150 |
| **Actually Dead** | 63 | 60 |

Now the model catches **60 of the 123 deaths** (recall 48.8%), at the cost of 150 false alarms. Precision on the Dead class is 28.6% and F1 is 0.360, up from 0.116. Whether that trade is worth it depends on what the flag would be used for. As a cue to look more closely at a patient's case, missing fewer deaths is usually worth some false alarms. The point is that the trade-off is now a deliberate choice and not a side effect of the default.

The threshold is saved next to the model in `model.joblib` (`{"model": ..., "threshold": 0.156}`), because a loaded model would otherwise fall back to 0.5.

## Interpreting the model

### Why SHAP

XGBoost has a built-in feature importance, so the first question is why bring in SHAP at all. Here is the built-in "gain" importance for the tuned model:

![XGBoost gain importance](plots/gain_importance.png)

Gain measures how much each feature reduced the loss when the trees split on it. It has three problems here:

1. **No direction.** It says `Estrogen Status_Positive` matters but not whether being positive raises or lowers risk.
2. **No individual explanations.** It describes the model as a whole and can't say why *this* patient got a high score.
3. **Distorted by correlated features.** The three stage columns overlap heavily (6th Stage is built from T Stage and N Stage). Gain hands most of the credit to whichever one the trees happened to split on first, so `6th Stage` (0.194) and `N Stage` (0.163) top the chart while `Reginol Node Positive`, which carries the same information in finer detail, sits fifth at 0.076.

SHAP (SHapley Additive exPlanations) fixes these. For each patient, it splits the model's output into one contribution per feature, measured in log-odds, and those contributions add up exactly to the prediction. A positive SHAP value pushes the patient toward "Dead", a negative one toward "Alive". Averaging the absolute values over all patients gives a global importance that accounts for how features interact, and `TreeExplainer` computes them exactly for tree models, so there is no sampling noise. All SHAP values below are computed on the 3,219 training patients.

### Global importance

![Mean absolute SHAP value per feature](plots/shap_bar.png)

By SHAP, the ranking changes considerably compared with gain. The top five are:

| Rank | Feature | Mean \|SHAP\| | Gain rank |
|---|---|---|---|
| 1 | Reginol Node Positive | 0.271 | 5 |
| 2 | Age | 0.241 | not in top 10 |
| 3 | Grade | 0.222 | 7 |
| 4 | Regional Node Examined | 0.211 | not in top 10 |
| 5 | Progesterone Status_Positive | 0.184 | 4 |

Age and the number of nodes examined hardly show up in gain because they are continuous: the model uses them through many small splits, each of which earns little gain on its own, but together they move predictions a lot.

### Direction of each effect

![SHAP beeswarm plot](plots/shap_beeswarm.png)

Each dot is one patient. Its position shows how much that feature pushed the prediction, and its color shows whether the feature value was high (red) or low (blue).

### Explaining one patient

![SHAP waterfall plot for the highest-risk training patient](plots/shap_waterfall.png)

This waterfall plot follows the training patient with the highest predicted risk. The model starts from the average log-odds over all training patients (−2.02, about a 12% probability of death) and each bar adds that feature's contribution. This patient was 61, with a grade 3 tumor of 40 mm, stage IIIC, 16 positive lymph nodes out of 16 examined, and negative for both estrogen and progesterone receptors. The plot shows features after encoding, so `6th Stage = 4` means IIIC and `N Stage = 2` means N3. The 16 positive nodes add the most (+0.80), followed by the two negative receptor results (+0.45 and +0.44). Almost every feature pushes the same way, and together they add +3.19 log-odds, landing at f(x) = 1.17, a predicted probability of about 76%.

## What the model learned

These patterns come from the beeswarm plot and from correlating each feature's value with its SHAP value:

- **Lymph node involvement is the strongest signal.** More positive nodes means higher risk, and the effect is steep: patients with the most positive nodes get SHAP values near +1.0, the largest push of any feature.
- **Older age raises risk**, and **higher grade raises risk**. Grade 1 tumors pull predictions down clearly, while grade 3 and 4 push them up.
- **Hormone receptor status protects.** Being progesterone- or estrogen-receptor positive lowers risk. Patients negative for these get some of the largest single pushes toward "Dead" in the plot (up to about +0.8 for estrogen-negative).
- **Later stage and larger tumors raise risk**, through 6th Stage, N Stage, T Stage and Tumor Size. Once node counts and grade are known, these add less on their own.
- **More nodes examined lowers risk.** At a fixed number of positive nodes, examining more nodes means a smaller fraction were cancerous. It may also reflect more thorough surgery and staging. This is a correlation in the data, not proof that examining more nodes improves survival.
- **Being married lowers predicted risk**, and **being Black raises it** (SHAP around +0.3). These are well-documented disparities in cancer outcomes and probably stand in for things the dataset doesn't record, such as access to care, social support and time to treatment. They are not biological effects of marital status or race.

As a sanity check, the clinical features the model leans on (nodal involvement, grade, hormone receptor status, stage, age) are the same ones used in standard breast cancer prognosis. The model didn't latch onto anything strange, which is a good sign that it learned real structure and not artifacts of this dataset.

## Limitations

- **The ceiling is modest.** A test ROC-AUC of 0.73 is useful for ranking risk across a group, but it isn't precise enough to make decisions about individual patients. Many things that drive survival (treatment received, comorbidities, genomic markers) aren't in the data.
- **`Status` has no fixed time horizon.** Follow-up varies between patients, so "Alive" means "alive when last seen", not "survived five years". A patient followed for a short time who would later die is labeled Alive. A classifier ignores this; a survival model would not.
- **Narrow population.** Patients were diagnosed 2006–2010 with two carcinoma types, from US SEER registries. Treatment has changed since, so the risk levels may not transfer to patients today.
- **This is not a clinical tool.** It is a modelling exercise on public data.

## Next steps

- **Survival analysis.** Bring `Survival Months` back as the time variable and model *when* death happens, not just whether it happened, with a Cox model or an XGBoost survival objective. This handles patients with short follow-up properly.

## Scoring new patients

`predict()` in `main.py` loads `model.joblib`, runs `clean()` on raw rows with the same columns as the CSV, and returns a probability and a flag based on the saved 0.156 threshold. `Status`, `Survival Months` and `differentiate` can be left out, since a newly diagnosed patient doesn't have them.

```python
import pandas as pd
from main import predict

patients = pd.read_csv("Breast_Cancer.csv").head().drop(columns=["Status", "Survival Months"])
print(predict(patients))   # columns: death_probability, high_risk
```

Only load a `model.joblib` this project created: joblib files can run code when loaded. The committed `model.joblib` is the one this project trained.

## Web app

`streamlit_app/app.py` is a one-page front end for the saved model. You enter a patient's details, and it shows the estimated probability of death during follow-up, the higher-risk flag (using the saved 0.156 threshold), and a per-patient SHAP chart of which inputs moved the estimate. A "How reliable is this?" section shows ROC and precision-recall curves and the recall and precision at the threshold. These are computed from `model.joblib` on the same held-out test split `main.py` uses, so they update when you retrain.

```bash
pip install -r requirements.txt
python main.py                       # only if model.joblib is missing
streamlit run streamlit_app/app.py   # run from the repo root so .streamlit/config.toml (the theme) loads
```

The page predicts a yes/no outcome, not survival time, and is a student project on public data, not a medical tool. Stages are picked by hand and are not derived from tumour size or node counts.

## Running it

Requires Python 3.11+.

```bash
pip install -r requirements.txt
python main.py      # explores, trains, evaluates, saves model.joblib and plots/*.png, then opens the figures
pytest -v           # cleaning tests; the predict() tests skip until main.py has created model.joblib
```

Most of the run time goes to the 150-candidate search (750 model fits), which runs in parallel on all CPU cores.

```
├── main.py               # EDA, cleaning, pipeline, baseline, tuning, evaluation, SHAP, predict()
├── Breast_Cancer.csv     # SEER dataset
├── streamlit_app/
│   ├── app.py            # Streamlit page: form, risk estimate, SHAP chart, reliability curves
│   └── particle_hero.py  # animated hero and background section
├── .streamlit/config.toml # page theme
├── model.joblib          # saved pipeline + threshold (committed so the app runs without retraining)
├── main.ipynb            # exploratory notebook (outputs are from the earlier 60-draw search)
├── plots/                # figures used in this README
├── tests/
│   ├── test_cleaning.py  # unit tests for clean()
│   └── test_predict.py   # tests for predict() on sample rows
├── plan.md               # original project plan
└── requirements.txt      # pandas, scikit-learn, xgboost, shap, matplotlib, streamlit, pytest
```

Built with pandas, scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomizedSearchCV`), XGBoost, SHAP and Streamlit.
