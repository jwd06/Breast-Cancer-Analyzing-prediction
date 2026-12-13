# Plan: Streamlit web page for the classifier

Status: built and tested. The page lives in `streamlit_app/` and scores with the real model. Only hosting is left, and you do that yourself.

## Goal
One page where a person enters patient details and sees the model's estimated risk. It runs locally first and is ready to host on Streamlit Community Cloud. It is a predictive classification model (XGBoost), not a survival model, so the page promises no time frame.

## Page layout

### 1. Hero and background (`streamlit_app/particle_hero.py`)
- Custom component (`st.components.v2`) with a nav bar (About, Estimate, Reliability), the title "Breast cancer risk, estimated.", a one-line description, a primary "Estimate risk" button and a "What is breast cancer?" link.
- Animated particle silhouette on a canvas that scatters as you scroll (respects `prefers-reduced-motion`).
- Warning line in amber: "Student project on public SEER data · Not a medical tool". Repeated above the form.
- Background section "What is breast cancer?" with three figures (2.4M diagnosed, 694K deaths, 1 in 12 lifetime) and the WHO source line.

### 2. Input form (`st.form`, two columns, "Estimate risk" button)

| Patient | Tumour and nodes |
|---|---|
| Age (30-69, default 54) | T stage (T1-T4) |
| Race (White, Black, Other) | N stage (N1-N3) |
| Marital status | 6th edition stage (IIA-IIIC) |
| Grade (1-4) | A stage (Regional, Distant) |
| Estrogen status | Tumor size in mm (1-140) |
| Progesterone status | Lymph nodes examined (1-61) and positive (1-46) |

- Limits match the training data ranges.
- Positive nodes greater than examined nodes shows an error instead of a prediction.
- Stages are chosen by the user, not derived from size or node counts, because the data doesn't follow a strict rule.
- Column names must match the CSV exactly, including `Reginol Node Positive`.

### 3. Result section (shown after submit)
- **Probability of death during follow-up**, from `predict()` in `main.py` (`death_probability`).
- **Higher risk / not higher risk flag** (`high_risk`, using the saved threshold of about 0.156).
- **Short reliability note**: computed from the saved model on the held-out split (recall and false alarms per 10 flags), so it never goes stale after a retrain.
- **Per-patient SHAP chart** (see below): which of this patient's inputs pushed the risk up or down.
- **"How reliable is this?" expander**, collapsed by default:
  - Test metrics (ROC-AUC, recall, precision at the saved threshold) and the ROC and PR curves, all computed from `model.joblib` on the held-out split by `test_curves()`. Nothing is hardcoded. At the time of writing: ROC-AUC 0.726, recall 48.8%, precision 28.6%.
  - Each metric has a plain-language caption.
  - Always on the page (not only after submit), so the nav's "Reliability" link works.

## Per-patient SHAP chart (built)
- `score_patient()` in `streamlit_app/app.py` loads `model.joblib` once (`st.cache_resource`), cleans a one-row DataFrame with `main.clean`, runs it through `preprocess`, and gets SHAP values from a cached `shap.TreeExplainer`.
- Values are in **log-odds**, not percentage points. Bars are labelled "Raises the risk / Lowers the risk" with a signed number like `+0.42`. No "+4%" wording.
- One-hot columns (Race, Marital status, A stage, Estrogen, Progesterone) are summed back, so the chart shows the 13 inputs, each labelled with its value (for example "Tumour size · 30 mm").
- Drawn with Altair (already part of Streamlit) instead of `shap.plots` and `st.pyplot`, so it matches the theme.

## Design
Dark, high-contrast style, copied from the built page.
- **Theme** (`.streamlit/config.toml` at the repo root; Streamlit only reads that path, so run from the root): base dark, background `#000000`, panels `#141414`, text `#FFFFFF`, borders `#262626`, primary `#8052FF` (violet), accent `#FFB829` (amber, also links), `#15846E` (teal), chart colours `#8052FF #FFB829 #15846E #FFFFFF`. Radius 12px, buttons 24px. Font Inter (weights 200, 400, 600, 700), standing in for a licensed typeface. Headings weight 400, tight letter-spacing (-0.04em). Metric values 3rem.
- **Type scale:** display 113px (probability), large heading 78px, small heading 42px, body 18px weight 200, quiet text 15px `#bdbdbd`, kicker 14px uppercase semibold `#9a9a9a` ("03 · Estimate", "04 · Result · ..."). Display sizes shrink under 640px.
- **Layout:** content max width 1280px, two-column sections with a large gap, 96px spacers between sections, section links scroll with a 96px offset.
- **Flag tags:** pill, 36px high, uppercase. "Higher risk" is filled amber with black text. "Not higher risk" is outlined grey with white text.
- **Form:** labels uppercase 14px grey, Yes/No style choices as segmented controls, stage and category choices as select boxes, number inputs with the range in the label.
- **SHAP chart:** rounded horizontal bars, amber raises and violet lowers, value labels at the bar ends, a thin centre line, no axis labels, legend at the bottom.
- **Expander:** flat, top and bottom hairline borders only, 24px title, three metric columns, ROC image beside its explanation.
- **Primary button:** violet, white text, pill shape.

## Files
Built:
1. `streamlit_app/app.py`: the page. Imports `clean` and `MODEL_PATH` from `main.py` (training code sits under `__main__`, so importing is safe). Shows "run `python main.py`" if `model.joblib` is missing.
2. `streamlit_app/particle_hero.py`: hero, nav and background section.
3. `.streamlit/config.toml`: the theme (moved from `streamlit_app/`).
4. `requirements.txt`: `streamlit==1.68.0` added.

5. `.gitignore`: `!model.joblib` after `*.joblib`, so the host gets the model (562 KB) and CI runs the model tests.
6. `tests/test_app.py`: `AppTest` checks that the page loads, the defaults and a high-risk patient give the right flag, and positive > examined nodes shows an error. The model-dependent tests skip if `model.joblib` is missing.
7. `README.md`: "Web app" section, file tree, 13 remaining features.
8. `test_val.md`: manual QA values for the form, from `model.joblib`. They change if the model is retrained.

## Verification
- Install requirements into `.venv-new` (Python 3.13). The `.venv` is 3.9 and too old for current Streamlit. CI uses 3.11.
- `pytest -v`: existing and new tests pass (14 at the time of writing).
- `streamlit run streamlit_app/app.py` (from the repo root, so the theme loads): submit the defaults and an extreme input, check that the probability, flag, SHAP chart and expander all appear.

## Deployment (later, done by you)
- Work on a branch and merge to `main` once CI passes, because a push to `main` deploys even if CI fails.
- Sign in at share.streamlit.io, pick the repo and `streamlit_app/app.py`, and choose Python 3.11. Each later push to `main` redeploys.

## Out of scope
- No commit or push until you say so.
- No survival-time prediction. That is the planned later extension.
- No saving of patient inputs. The page keeps nothing.
