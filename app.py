"""
=============================================================
  TITANIC SURVIVAL PREDICTOR — STREAMLIT APPLICATION
=============================================================
  Run locally : streamlit run app.py
  Deploy      : push to GitHub → connect on share.streamlit.io
=============================================================
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Titanic Survival Predictor",
    page_icon   = "🚢",
    layout      = "centered",
    initial_sidebar_state = "expanded",
)

# ─────────────────────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero h1 { color: #e0e0e0; font-size: 2.2rem; margin-bottom: 0.2rem; }
.hero p  { color: #a0b4c8; font-size: 1rem; margin: 0; }

.result-survived {
    background: linear-gradient(135deg, #1a6b3a, #27ae60);
    color: white;
    padding: 1.5rem 2rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.5rem;
    font-weight: bold;
    box-shadow: 0 4px 20px rgba(39,174,96,0.4);
}
.result-died {
    background: linear-gradient(135deg, #7b1a1a, #c0392b);
    color: white;
    padding: 1.5rem 2rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.5rem;
    font-weight: bold;
    box-shadow: 0 4px 20px rgba(192,57,43,0.4);
}

section[data-testid="stSidebar"] {
    background: #0f3460;
}
section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

div.stButton > button {
    background: linear-gradient(135deg, #0f3460, #1a6b9a);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2.5rem;
    font-size: 1.1rem;
    font-weight: 600;
    width: 100%;
    transition: transform 0.15s, box-shadow 0.15s;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(15,52,96,0.5);
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("models/best_model.pkl",  "rb") as f: model  = pickle.load(f)
    with open("models/scaler.pkl",      "rb") as f: scaler = pickle.load(f)
    with open("models/le_sex.pkl",      "rb") as f: le_sex = pickle.load(f)
    with open("models/le_embarked.pkl", "rb") as f: le_emb = pickle.load(f)
    with open("models/metadata.pkl",    "rb") as f: meta   = pickle.load(f)
    return model, scaler, le_sex, le_emb, meta

model, scaler, le_sex, le_emb, meta = load_artifacts()
best_model_name = meta["best_model_name"]


# ─────────────────────────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🚢 Titanic Survival Predictor</h1>
  <p>Machine Learning · End-to-End Classification Pipeline</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  SIDEBAR — Model Info
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Model Dashboard")
    st.markdown(f"**Best Model:** `{best_model_name}`")
    st.markdown("---")
    st.markdown("### Performance (After Tuning)")
    for r in meta["results_after"]:
        if r["Model"] == best_model_name:
            st.metric("Accuracy",  f"{r['Accuracy']*100:.1f}%")
            st.metric("F1-Score",  f"{r['F1-Score']*100:.1f}%")
            st.metric("Precision", f"{r['Precision']*100:.1f}%")
            st.metric("Recall",    f"{r['Recall']*100:.1f}%")
    st.markdown("---")
    st.markdown("### Best Parameters")
    if best_model_name in meta["best_params"]:
        for k, v in meta["best_params"][best_model_name].items():
            st.markdown(f"- **{k}:** `{v}`")
    st.markdown("---")
    st.markdown("### All Models (F1 Score)")
    df_compare = pd.DataFrame(meta["results_after"])[["Model", "F1-Score"]]
    df_compare = df_compare.sort_values("F1-Score", ascending=False)
    st.dataframe(df_compare.set_index("Model"), use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  MAIN — INPUT FORM
# ─────────────────────────────────────────────────────────────
st.markdown("### 🧑‍✈️ Enter Passenger Details")
st.markdown("Fill in the details below and click **Predict** to see the result.")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**👤 Demographics**")
        sex = st.selectbox(
            "Sex",
            options=["male", "female"],
            help="Passenger's gender"
        )
        age = st.number_input(
            "Age (years)",
            min_value=0.5, max_value=80.0,
            value=29.0, step=0.5,
            help="Enter 29 if unknown (dataset median)"
        )

    with col2:
        st.markdown("**🎟️ Ticket Info**")
        pclass = st.selectbox(
            "Passenger Class",
            options=[1, 2, 3],
            format_func=lambda x: {
                1: "1st — Upper Class",
                2: "2nd — Middle Class",
                3: "3rd — Lower Class"
            }[x],
            help="Socio-economic class of passenger"
        )
        fare = st.number_input(
            "Fare Paid (£)",
            min_value=0.0, max_value=512.0,
            value=32.0, step=0.5,
            help="Ticket price in British pounds"
        )

    with col3:
        st.markdown("**👨‍👩‍👧 Family & Port**")
        sibsp = st.number_input(
            "Siblings / Spouses aboard",
            min_value=0, max_value=8,
            value=0, step=1,
            help="Number of siblings or spouses on Titanic"
        )
        parch = st.number_input(
            "Parents / Children aboard",
            min_value=0, max_value=6,
            value=0, step=1,
            help="Number of parents or children on Titanic"
        )
        embarked = st.selectbox(
            "Port of Embarkation",
            options=["S", "C", "Q"],
            format_func=lambda x: {
                "S": "S — Southampton",
                "C": "C — Cherbourg",
                "Q": "Q — Queenstown"
            }[x]
        )

    st.markdown("---")
    submitted = st.form_submit_button("🔮 Predict Survival")


# ─────────────────────────────────────────────────────────────
#  PREDICTION LOGIC
# ─────────────────────────────────────────────────────────────
if submitted:
    # Encode inputs using the saved label encoders
    sex_enc = le_sex.transform([sex])[0]
    emb_enc = le_emb.transform([embarked])[0]

    # Build input array — same feature order as training
    input_array = np.array([[pclass, sex_enc, age, sibsp, parch, fare, emb_enc]])

    # Scale only if the best model needs it
    SCALED_MODELS = {"Logistic Regression", "K-Nearest Neighbors", "Support Vector Machine"}
    if best_model_name in SCALED_MODELS:
        input_final = scaler.transform(input_array)
    else:
        input_final = input_array

    # Predict
    prediction = model.predict(input_final)[0]

    # Probability (if supported)
    try:
        probability  = model.predict_proba(input_final)[0]
        prob_survive = probability[1] * 100
        prob_die     = probability[0] * 100
        has_proba    = True
    except AttributeError:
        has_proba = False

    # ── Display Result ──
    st.markdown("---")
    st.markdown("### 🔍 Prediction Result")

    if prediction == 1:
        st.markdown("""
        <div class="result-survived">
            ✅ &nbsp; SURVIVED
        </div>
        """, unsafe_allow_html=True)
        st.success("This passenger would likely have **survived** the Titanic disaster.")
    else:
        st.markdown("""
        <div class="result-died">
            ❌ &nbsp; DID NOT SURVIVE
        </div>
        """, unsafe_allow_html=True)
        st.error("This passenger would likely **not have survived** the Titanic disaster.")

    # ── Confidence Scores ──
    if has_proba:
        st.markdown("#### 📈 Confidence Scores")
        col_a, col_b = st.columns(2)
        col_a.metric("✅ Survival Probability",     f"{prob_survive:.1f}%")
        col_b.metric("❌ Non-Survival Probability", f"{prob_die:.1f}%")
        st.progress(int(prob_survive))

    # ── Input Summary Table ──
    st.markdown("#### 📋 Input Summary")
    summary = pd.DataFrame({
        "Feature": [
            "Passenger Class", "Sex", "Age",
            "Siblings / Spouses", "Parents / Children",
            "Fare Paid", "Port of Embarkation"
        ],
        "Value": [
            f"{pclass}{'st' if pclass==1 else 'nd' if pclass==2 else 'rd'} Class",
            sex.capitalize(),
            f"{age:.1f} years",
            str(sibsp),
            str(parch),
            f"£{fare:.2f}",
            {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[embarked]
        ]
    })
    st.dataframe(summary.set_index("Feature"), use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  ABOUT SECTION
# ─────────────────────────────────────────────────────────────
with st.expander("ℹ️ About This App"):
    st.markdown(f"""
    **Model Used:** `{best_model_name}`

    **Features Used for Prediction:**
    - `pclass` — Passenger class (1st / 2nd / 3rd)
    - `sex` — Gender (encoded: female=0, male=1)
    - `age` — Age in years (missing values filled with median)
    - `sibsp` — Number of siblings or spouses aboard
    - `parch` — Number of parents or children aboard
    - `fare` — Ticket price in British pounds
    - `embarked` — Port of embarkation (C / Q / S)

    **Pipeline Steps:**
    1. Missing values → filled with median / mode
    2. Categorical encoding → LabelEncoder
    3. Feature scaling → StandardScaler (for applicable models)
    4. Model selection → GridSearchCV with 5-fold cross-validation
    5. Best model saved → `pickle`

    **Dataset:** Titanic (public domain)  
    **Framework:** Scikit-Learn + Streamlit
    """)


# ─────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; font-size:0.85rem; padding:1rem 0;">
    🚢 Titanic ML Project &nbsp;|&nbsp; Built with Scikit-Learn & Streamlit<br>
    End-to-End Classification Pipeline · Portfolio Project
</div>
""", unsafe_allow_html=True)