"""ADR severity prediction app: calibrated model + similar-case retrieval + grounded explanation."""
import os
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu          # noqa: E402
import explain as X              # noqa: E402
import final_model as fm         # noqa: E402
import retrieval as R            # noqa: E402

COLORS = {"MILD": "#2e9e6b", "MODERATE": "#d98a1b", "CRITICAL": "#cf3b3b"}
MODES = {"Screening: catch most Critical drugs": "screening",
         "Balanced: fewer false alarms": "balanced"}
# Measured on drugs not seen in training (results/07_nested_folds.csv)
MODE_FACTS = {"screening": "In testing, this mode caught about 84% of Critical drugs, but only about 1 in 5 of its "
                           "Critical flags was correct. Treat a flag as a request for review.",
              "balanced": "In testing, about 56% of this mode's Critical flags were correct, but it missed about 2 in 3 "
                          "Critical drugs. Do not use it to rule out danger."}

st.set_page_config(page_title="ADR Severity", page_icon=None, layout="wide")


@st.cache_resource(show_spinner="Loading model")
def load_model():
    return fm.load(ROOT / "models" / "adr_severity_v3.joblib")


@st.cache_resource(show_spinner="Loading similar-case index")
def load_index():
    return R.ProfileIndex.load()


@st.cache_data(show_spinner="Loading reference data")
def load_reference():
    return R.reference_table().drop_duplicates("name").set_index("name")


model, index, reference = load_model(), load_index(), load_reference()
CLASSES = sorted(reference["Therapeutic Class"].unique())

DEFAULTS = {"uses": "", "composition": "", "therapeutic": CLASSES[0], "chemical": "Unknown", "action": "Unknown",
            "se_count": 5, "habit": False, "symptoms": "", "recorded": None, "name": ""}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def autofill():
    """When the typed name exists in the dataset, fill in its recorded details."""
    name = st.session_state["name"].strip().lower()
    if name in reference.index:
        r = reference.loc[name]
        st.session_state.update(
            uses=r["all_uses"], composition=r["composition"], therapeutic=r["Therapeutic Class"],
            chemical=r["Chemical Class"], action=r["Action Class"], se_count=int(r["se_count"]),
            habit=bool(r["habit_forming"]),
            recorded={"severity": eu.LABELS[int(r["label"])], "side_effects": r["all_side_effects"],
                      "profile_id": int(r["profile_id"])})
    else:
        st.session_state["recorded"] = None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    mode_label = st.radio("Decision mode", list(MODES), index=0)
    st.caption(MODE_FACTS[MODES[mode_label]])
    want_text = st.checkbox("Write an explanation", value=True)
    typed_key = st.text_input("Groq API key", type="password", placeholder="Optional if GROQ_API is set",
                              help="Used only to write the explanation. It is not stored.")
    st.divider()
    st.caption("Severity comes from a model trained on labels produced by a keyword rule over listed side effects, "
               "not from clinical assessment. Research prototype. Always consult a qualified healthcare professional.")

# ---------------------------------------------------------------- inputs
st.title("ADR severity")
st.caption("Predicts whether a medicine's side effects are Mild, Moderate or Critical, and shows similar drug profiles.")

st.text_input("Drug name", key="name", on_change=autofill, placeholder="e.g. augmentin 625 duo tablet",
              help="If the medicine is already in the dataset, its details are filled in automatically.")
recorded = st.session_state["recorded"]
if recorded:
    st.info(f"This medicine is in the dataset. Recorded severity under the labelling rule: **{recorded['severity']}**. "
            "The model below is designed for medicines it has not seen.")

with st.form("drug"):
    left, right = st.columns(2)
    with left:
        st.text_area("Uses", key="uses", height=90, placeholder="e.g. treatment of bacterial infections")
        st.text_input("Active ingredients", key="composition", placeholder="e.g. amoxycillin + clavulanic acid",
                      help="Separate ingredients with ' + '. Adding them improves the prediction.")
        st.text_area("Reported symptoms (optional)", key="symptoms", height=70,
                     placeholder="Used only to find similar cases and in the explanation")
    with right:
        st.selectbox("Therapeutic class", CLASSES, key="therapeutic")
        st.text_input("Chemical class", key="chemical")
        st.text_input("Action class", key="action")
        st.number_input("Number of side effects listed", min_value=1, max_value=40, key="se_count", step=1)
        st.checkbox("Habit forming", key="habit")
    submitted = st.form_submit_button("Assess severity", type="primary", width="stretch")

# ---------------------------------------------------------------- results
if submitted:
    s = st.session_state
    if not s["name"].strip() or not s["uses"].strip():
        st.error("Enter a drug name and its uses.")
        st.stop()
    composition = s["composition"].strip() or None
    inputs = (s["name"].strip().lower(), s["uses"].strip(), int(s["se_count"]), bool(s["habit"]),
              s["therapeutic"], s["chemical"].strip() or "Unknown", s["action"].strip() or "Unknown", composition)
    result = model.score(*inputs)
    mode = MODES[mode_label]
    severity = result[mode]
    probs = result["probabilities"]

    st.markdown(
        f"<div style='border:2px solid {COLORS[severity]};border-radius:8px;padding:14px 20px;margin:8px 0'>"
        f"<span style='font-size:1.8rem;font-weight:700;color:{COLORS[severity]}'>{severity}</span>"
        f"<span style='margin-left:18px;opacity:.75'>probability of Critical {probs['CRITICAL']:.0%}</span></div>",
        unsafe_allow_html=True)
    if mode == "screening" and severity == "CRITICAL" and probs["CRITICAL"] < 0.5:
        st.caption(f"Flagged for review: screening mode flags a drug once the probability of Critical reaches "
                   f"{result['threshold']:.0%}, because missing a dangerous drug costs more than a false alarm.")
    if not composition:
        st.warning("No ingredients were given, so the model used only uses, class and dosage form. "
                   "Adding ingredients usually makes the prediction more reliable.")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("Probabilities")
        fig = go.Figure(go.Bar(x=list(probs.values()), y=list(probs.keys()), orientation="h",
                               marker_color=[COLORS[k] for k in probs],
                               text=[f"{v:.0%}" for v in probs.values()], textposition="outside"))
        fig.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), height=220, margin=dict(l=10, r=40, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("What influenced the Critical estimate")
    why = model.explain(*inputs)[::-1]
    fig = go.Figure(go.Bar(x=why.values, y=why.index, orientation="h",
                           marker_color=[COLORS["CRITICAL"] if v > 0 else COLORS["MILD"] for v in why.values]))
    fig.update_layout(height=260, margin=dict(l=10, r=20, t=10, b=40),
                      xaxis_title="pushes away from Critical  |  pushes towards Critical")
    st.plotly_chart(fig, width="stretch")
    st.caption("What the model relied on for this drug. It does not show what causes side effects.")

    query = R.document(s["uses"].strip(), s["therapeutic"], composition, s["symptoms"].strip() or None)
    exclude = recorded["profile_id"] if recorded else None
    similar = index.search(query, k=3, exclude_profile=exclude)
    with col_b:
        st.subheader("Similar drug profiles")
        for c in similar:
            with st.expander(f"{', '.join(c['examples'][:2])}: {c['severity']} ({c['n_medicines']:,} medicines)"):
                st.markdown(f"**Ingredients:** {c['composition'] or 'n/a'}")
                st.markdown(f"**Uses:** {c['uses']}")
                st.markdown(f"**Side effects:** {c['side_effects']}")

    if want_text:
        st.subheader("Explanation")
        key = typed_key or os.environ.get("GROQ_API")
        if not key:
            st.info("Enter a Groq API key in the sidebar (or set GROQ_API) to add a written explanation.")
        else:
            prompt = X.build_prompt(s["name"], s["uses"], composition, s["therapeutic"], probs, severity, mode,
                                    similar, s["symptoms"].strip() or None, recorded)
            try:
                with st.spinner("Writing explanation"):
                    st.write(X.generate(prompt, key))
            except Exception:
                st.error("The explanation service is unavailable right now. The prediction above is not affected.")
