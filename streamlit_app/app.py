"""Breast cancer risk page: particle hero, background, patient form, result."""

import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so main.py (clean, MODEL_PATH) can be imported

from main import DATA_PATH, MODEL_PATH, clean  # noqa: E402  (training code is under __main__, safe to import)
from particle_hero import particle_hero  # noqa: E402

st.set_page_config(page_title="Breast cancer risk estimator", layout="wide")

NOMINAL = ["Race", "Marital Status", "A Stage", "Estrogen Status", "Progesterone Status"]


@st.cache_resource
def load_model():
    """Load the saved pipeline, threshold and SHAP explainer once per server."""
    import shap

    saved = joblib.load(MODEL_PATH)  # only a model.joblib this project wrote
    return saved["model"], saved["threshold"], shap.TreeExplainer(saved["model"].named_steps["model"])


@st.cache_data
def test_curves():
    """ROC and PR points for the saved model on the same held-out test set main.py used."""
    pipe, threshold, _ = load_model()
    data = clean(pd.read_csv(DATA_PATH))
    y, x = data["Status"], data.drop(columns="Status")
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    proba = pipe.predict_proba(x_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    flag = proba >= threshold
    at_t = {"fpr": float((flag & (y_test == 0)).sum() / (y_test == 0).sum()),
            "recall": float((flag & (y_test == 1)).sum() / (y_test == 1).sum()),
            "precision": float((flag & (y_test == 1)).sum() / flag.sum()),
            "roc_auc": float(roc_auc_score(y_test, proba))}
    return (pd.DataFrame({"fpr": fpr, "tpr": tpr}), pd.DataFrame({"recall": rec, "precision": prec}),
            at_t, float(y_test.mean()))


def curve_chart(df, x, y, x_title, y_title, dot, ref):
    """Violet curve, dashed grey reference line, amber dot at the saved threshold."""
    ax = lambda t: alt.Axis(title=t, labelFontSize=14, titleFontSize=14, titleColor="#9a9a9a",
                            labelColor="#ffffff", gridColor="#262626", domainColor="#262626",
                            tickColor="#262626", format="%")
    enc = dict(x=alt.X(f"{x}:Q", scale=alt.Scale(domain=[0, 1]), axis=ax(x_title)),
               y=alt.Y(f"{y}:Q", scale=alt.Scale(domain=[0, 1]), axis=ax(y_title)))
    line = alt.Chart(df).mark_line(color="#8052FF", strokeWidth=2.5).encode(**enc)
    ref_line = alt.Chart(pd.DataFrame(ref)).mark_line(color="#9a9a9a", strokeDash=[5, 5]).encode(**enc)
    point = alt.Chart(pd.DataFrame([dot])).mark_point(
        color="#FFB829", filled=True, size=110, opacity=1).encode(**enc)
    return (ref_line + line + point).properties(height=320).configure_view(stroke=None)


def to_row(p: dict) -> pd.DataFrame:
    """One-row DataFrame with the CSV's exact column names (including 'Reginol')."""
    return pd.DataFrame([{
        "Age": p["age"], "Race": p["race"], "Marital Status": p["marital"],
        "T Stage": p["t_stage"], "N Stage": p["n_stage"], "6th Stage": p["stage_6th"],
        "Grade": str(p["grade"]), "A Stage": p["a_stage"], "Tumor Size": p["size"],
        "Estrogen Status": p["estrogen"], "Progesterone Status": p["progesterone"],
        "Regional Node Examined": p["examined"], "Reginol Node Positive": p["positive"],
    }])


def score_patient(patient: dict) -> tuple[float, bool, dict[str, float]]:
    """Return (probability, flagged, contributions) for one patient.

    contributions maps a readable label, e.g. "Tumour size · 30 mm", to that input's SHAP
    value in log-odds (not percentage points): positive pushes the risk up, negative down.
    One-hot columns are summed back into the original input.
    """
    pipe, threshold, explainer = load_model()
    x = clean(to_row(patient))
    prob = float(pipe.predict_proba(x)[:, 1][0])
    pre = pipe.named_steps["preprocess"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    values = explainer.shap_values(pre.transform(x))[0]
    by_input: dict[str, float] = {}
    for name, v in zip(names, values):
        col = next((c for c in NOMINAL if name.startswith(c + "_")), name)
        by_input[col] = by_input.get(col, 0.0) + float(v)
    shown = {
        "Age": f"Age · {patient['age']}", "Tumor Size": f"Tumour size · {patient['size']} mm",
        "Regional Node Examined": f"Nodes examined · {patient['examined']}",
        "Reginol Node Positive": f"Nodes positive · {patient['positive']}",
        "Grade": f"Grade · {patient['grade']}", "T Stage": f"T stage · {patient['t_stage']}",
        "N Stage": f"N stage · {patient['n_stage']}", "6th Stage": f"6th stage · {patient['stage_6th']}",
        "Race": f"Race · {patient['race']}", "Marital Status": f"Marital status · {patient['marital']}",
        "A Stage": f"A stage · {patient['a_stage']}",
        "Estrogen Status": f"Estrogen · {patient['estrogen'].lower()}",
        "Progesterone Status": f"Progesterone · {patient['progesterone'].lower()}",
    }
    return prob, bool(prob >= threshold), {shown[k]: v for k, v in by_input.items() if k in shown}


# --- Page styles (plain CSS; st.html with only <style> takes no space) -------
st.html("""
<style>
html, body { background: #000; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1280px; padding-left: 40px; padding-right: 40px; }
h1, h2, h3 { letter-spacing: -0.04em; }
.kicker { margin: 0; font-size: 14px; font-weight: 600; letter-spacing: .35px; text-transform: uppercase; color: #9a9a9a; }
.display { margin: 0; font-size: 113px; line-height: 1; font-weight: 400; letter-spacing: -4.52px; }
.h-lg { margin: 0; font-size: 78px; line-height: 1.1; font-weight: 400; letter-spacing: -3.12px; }
.h-sm { margin: 0; font-size: 42px; line-height: 1.2; font-weight: 400; letter-spacing: -1.68px; }
.body { margin: 0; font-size: 18px; line-height: 1.5; font-weight: 200; }
.quiet { margin: 0; font-size: 15px; line-height: 1.5; color: #bdbdbd; }
.warn { margin: 0; font-size: 15px; line-height: 1.5; color: #FFB829; }
.tag { display: inline-flex; align-items: center; height: 36px; padding: 0 18px; border-radius: 9999px;
  font-size: 14px; font-weight: 600; letter-spacing: .35px; text-transform: uppercase; }
.tag.high { background: #FFB829; color: #000; }
.tag.low { border: 1px solid #9a9a9a; color: #fff; }
.gap { height: 96px; }
[data-testid="stExpander"] details { border: 0; border-top: 1px solid #262626; border-bottom: 1px solid #262626; border-radius: 0; }
[data-testid="stExpander"] summary { background: transparent; padding: 22px 0; }
[data-testid="stExpander"] summary p { font-size: 24px; letter-spacing: -0.48px; }
[data-testid="stExpanderDetails"] { padding: 24px 0 36px; }
[data-testid="InputInstructions"] { display: none; }
[data-testid="stMetricLabel"] p, [data-testid="stWidgetLabel"] p { font-size: 14px; font-weight: 600; letter-spacing: .35px; text-transform: uppercase; color: #9a9a9a; }
@media (max-width: 640px) { .display { font-size: 64px; letter-spacing: -2.5px; } .h-lg { font-size: 48px; letter-spacing: -1.9px; } }
</style>
""")

particle_hero()

# --- Patient details ----------------------------------------------------------
head_l, head_r = st.columns(2, gap="large", vertical_alignment="bottom")
head_l.html('<p class="kicker" id="estimate" style="scroll-margin-top: 96px">03 · Estimate</p><h2 class="h-lg">Patient details</h2>')
head_r.html(
    '<p class="body">Enter what the pathology report says. You pick each stage yourself; '
    "the page does not work stages out from tumour size or node counts.</p>"
    '<p class="warn" style="margin-top: 18px">Student project on public SEER data. Not a medical tool.</p>'
)
st.html('<div class="gap"></div>')

with st.form("patient", border=False):
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Patient")
        age = st.number_input("Age · 30–69", min_value=30, max_value=69, value=54)
        race = st.selectbox("Race", ["White", "Black", "Other"])
        marital = st.selectbox(
            "Marital status", ["Married", "Single", "Divorced", "Widowed", "Separated"]
        )
        grade = st.selectbox(
            "Grade", [1, 2, 3, 4], index=1,
            format_func=lambda g: f"{g} · " + ["Well differentiated", "Moderately differentiated",
                                               "Poorly differentiated", "Undifferentiated"][g - 1],
        )
        estrogen = st.segmented_control("Estrogen status", ["Positive", "Negative"], default="Positive")
        progesterone = st.segmented_control(
            "Progesterone status", ["Positive", "Negative"], default="Positive"
        )
    with right:
        st.subheader("Tumour and nodes")
        t_col, n_col = st.columns(2)
        t_stage = t_col.selectbox("T stage", ["T1", "T2", "T3", "T4"], index=1)
        n_stage = n_col.selectbox("N stage", ["N1", "N2", "N3"])
        stage_6th = st.selectbox("6th edition stage", ["IIA", "IIB", "IIIA", "IIIB", "IIIC"])
        a_stage = st.segmented_control("A stage", ["Regional", "Distant"], default="Regional")
        size = st.number_input("Tumour size, mm · 1–140", min_value=1, max_value=140, value=30)
        ex_col, pos_col = st.columns(2)
        examined = ex_col.number_input("Nodes examined", min_value=1, max_value=61, value=14)
        positive = pos_col.number_input("Nodes positive", min_value=1, max_value=46, value=2)
        st.html('<p class="quiet">Examined 1–61, positive 1–46. Positive can\'t be more than examined.</p>')
    submitted = st.form_submit_button("Estimate risk", type="primary")

# Test-set metrics come from the saved model, so they never go stale after a retrain.
if MODEL_PATH.exists():
    roc_df, pr_df, at_t, base_rate = test_curves()
    false_alarms_per_10 = round((1 - at_t["precision"]) * 10)

# --- Result -------------------------------------------------------------------
if submitted:
    missing = [name for name, v in [("Estrogen status", estrogen), ("Progesterone status", progesterone),
                                    ("A stage", a_stage)] if v is None]
    if positive > examined:
        st.error(
            f"Positive nodes ({positive}) can't be more than nodes examined ({examined}). "
            "Check the node counts and press Estimate risk again."
        )
        st.stop()
    if missing:
        st.error("Choose an option for: " + ", ".join(missing) + ".")
        st.stop()

    patient = dict(age=age, race=race, marital=marital, grade=grade, estrogen=estrogen,
                   progesterone=progesterone, t_stage=t_stage, n_stage=n_stage,
                   stage_6th=stage_6th, a_stage=a_stage, size=size, examined=examined,
                   positive=positive)
    if not MODEL_PATH.exists():
        st.error("No saved model found. Run `python main.py` once to train and save model.joblib.")
        st.stop()
    prob, flagged, contribs = score_patient(patient)

    st.html('<div class="gap"></div>')
    res_l, res_r = st.columns(2, gap="large")
    res_l.html(
        '<p class="kicker">04 · Result · Probability of death during follow-up</p>'
        f'<p class="display" style="margin-top: 18px">{prob:.0%}</p>'
    )
    if flagged:
        flag = ('<span class="tag high">Higher risk</span><p class="body" style="margin-top: 18px">'
                "The probability is at or above the model's saved decision threshold.</p>")
    else:
        flag = ('<span class="tag low">Not higher risk</span><p class="body" style="margin-top: 18px">'
                "The probability is below the model's saved decision threshold.</p>")
    res_r.html(
        flag + '<p class="quiet" style="margin-top: 24px">How far to trust the flag: the model catches '
        f"about {at_t['recall']:.0%} of the patients who died during follow-up, and about "
        f"{false_alarms_per_10} in 10 patients it flags are false alarms.</p>"
    )

    # Per-patient SHAP chart
    st.html('<div class="gap"></div>')
    shap_l, shap_r = st.columns(2, gap="large", vertical_alignment="bottom")
    shap_l.html('<h2 class="h-sm">What moved this estimate</h2>')
    shap_r.html(
        '<p class="body">Each bar shows how much one of this patient\'s inputs pushed the risk up '
        "or down, compared with the average patient in the training data (SHAP values, in log-odds: "
        "bar length shows strength and direction, not a percentage).</p>"
    )
    df = pd.DataFrame({"input": list(contribs), "points": list(contribs.values())})
    df = df.sort_values("points", ascending=False)
    df["direction"] = df["points"].map(lambda v: "Raises the risk" if v > 0 else "Lowers the risk")
    df["label"] = df["points"].map(lambda v: f"{v:+.2f}".replace("-", "−"))
    limit = max(df["points"].abs().max(), 0.1) * 1.3
    y = alt.Y("input:N", sort=None, title=None, axis=alt.Axis(labelFontSize=15, labelColor="#ffffff",
                                                              labelLimit=260, ticks=False, domain=False))
    color = alt.Color("direction:N", title=None, legend=alt.Legend(orient="bottom", labelFontSize=15),
                      scale=alt.Scale(domain=["Raises the risk", "Lowers the risk"],
                                      range=["#FFB829", "#8052FF"]))
    bars = alt.Chart(df).mark_bar(cornerRadius=9, height=18).encode(
        x=alt.X("points:Q", title=None, scale=alt.Scale(domain=[-limit, limit]),
                axis=alt.Axis(labels=False, ticks=False, grid=False, domain=False)),
        y=y, color=color,
        tooltip=[alt.Tooltip("input:N", title="Input"), alt.Tooltip("label:N", title="Effect")],
    )
    # Value labels at the end of each bar: right of bars that raise, left of bars that lower.
    up = alt.Chart(df).transform_filter("datum.points > 0").mark_text(
        fontSize=15, dx=10, align="left").encode(x="points:Q", y=y, text="label:N", color=color)
    down = alt.Chart(df).transform_filter("datum.points <= 0").mark_text(
        fontSize=15, dx=-10, align="right").encode(x="points:Q", y=y, text="label:N", color=color)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#262626").encode(x="x:Q")
    chart = (zero + bars + up + down).properties(height=56 * len(df)).configure_view(stroke=None)
    st.altair_chart(chart, width="stretch")

# Reliability expander, collapsed by default
st.html('<div class="gap" id="reliability" style="scroll-margin-top: 96px"></div>')
with st.expander("How reliable is this?", expanded=False):
    if not MODEL_PATH.exists():
        st.info("Train the model with `python main.py` to see its test-set metrics.")
        st.stop()
    m1, m2, m3 = st.columns(3, gap="large")
    m1.metric("ROC-AUC", f"{at_t['roc_auc']:.3f}")
    m1.html(f'<p class="quiet">Given one patient who died and one who didn\'t, the model ranks the '
            f"one who died higher about {at_t['roc_auc']:.0%} of the time.</p>")
    m2.metric("Recall", f"{at_t['recall']:.1%}")
    m2.html('<p class="quiet">Share of the patients who died during follow-up that the model '
            "flags as higher risk.</p>")
    m3.metric("Precision", f"{at_t['precision']:.1%}")
    m3.html(f'<p class="quiet">Share of flagged patients who did die. The rest, about '
            f"{false_alarms_per_10} in 10, are false alarms.</p>")
    c_roc, c_pr = st.columns(2, gap="large")
    with c_roc:
        st.subheader("ROC curve on the test set")
        st.altair_chart(curve_chart(
            roc_df, "fpr", "tpr", "Share of survivors flagged (false alarms)", "Share of deaths caught",
            {"fpr": at_t["fpr"], "tpr": at_t["recall"]}, {"fpr": [0, 1], "tpr": [0, 1]}), width="stretch")
        st.html(
            '<p class="body">The further the curve bows toward the top left, the better the model '
            "separates patients who died from those who didn't. The dashed line is a coin toss.</p>")
    with c_pr:
        st.subheader("Precision-recall curve on the test set")
        st.altair_chart(curve_chart(
            pr_df, "recall", "precision", "Share of deaths caught (recall)",
            "Share of flags that were right (precision)",
            {"recall": at_t["recall"], "precision": at_t["precision"]},
            {"recall": [0, 1], "precision": [base_rate, base_rate]}), width="stretch")
        st.html(
            '<p class="body">Moving along the curve trades recall for precision: catching more deaths '
            "also raises more false alarms. The dashed line is the share of patients who died.</p>")
    st.html('<p class="quiet">The amber dot marks the decision threshold this page uses.</p>')
