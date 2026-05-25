# ==========================================
# HEART DISEASE PREDICTION SYSTEM
# Logistic Regression + Streamlit
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ==========================================
# LOAD CSS
# ==========================================

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


load_css("styles/style.css")

# ==========================================
# CACHE MODEL & DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/logistic_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data/heart.csv")


model = load_model()
df = load_data()

# ==========================================
# HEADER
# ==========================================

st.markdown(
    "<h1>❤️ Heart Disease Prediction System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <p>
    Predict heart disease risk using
    <b>Logistic Regression</b> and
    patient health parameters.
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================
# DATASET METRICS
# ==========================================

st.subheader("📌 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Records",
        df.shape[0]
    )

with col2:
    st.metric(
        "Features",
        df.shape[1] - 1
    )

with col3:
    st.metric(
        "Target Classes",
        df["target"].nunique()
    )

st.markdown("---")

# ==========================================
# SIDEBAR INPUTS
# ==========================================

st.sidebar.title("🩺 Patient Details")

age = st.sidebar.slider(
    "Age",
    20,
    100,
    50
)

sex = st.sidebar.selectbox(
    "Gender",
    ["Female", "Male"]
)

cp = st.sidebar.slider(
    "Chest Pain Type",
    0,
    3,
    1
)

trestbps = st.sidebar.slider(
    "Resting Blood Pressure",
    80,
    200,
    120
)

chol = st.sidebar.slider(
    "Cholesterol Level",
    100,
    600,
    200
)

fbs = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    ["No", "Yes"]
)

restecg = st.sidebar.slider(
    "Rest ECG",
    0,
    2,
    1
)

thalach = st.sidebar.slider(
    "Maximum Heart Rate",
    60,
    220,
    150
)

exang = st.sidebar.selectbox(
    "Exercise Induced Angina",
    ["No", "Yes"]
)

oldpeak = st.sidebar.slider(
    "ST Depression (Oldpeak)",
    0.0,
    6.0,
    1.0
)

slope = st.sidebar.slider(
    "Slope",
    0,
    2,
    1
)

ca = st.sidebar.slider(
    "Number of Major Vessels (CA)",
    0,
    4,
    0
)

thal = st.sidebar.slider(
    "Thalassemia",
    0,
    3,
    1
)

# ==========================================
# CONVERT INPUTS
# ==========================================

sex = 1 if sex == "Male" else 0
fbs = 1 if fbs == "Yes" else 0
exang = 1 if exang == "Yes" else 0

input_data = np.array([[
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]])

# ==========================================
# PREDICTION SECTION
# ==========================================

st.subheader("🫀 Heart Disease Prediction")

if st.button("Predict Heart Disease"):

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.markdown("### Prediction Result")

    if prediction == 1:

        st.error(
            f"""
            ⚠️ High Risk of Heart Disease

            Prediction Probability:
            {probability:.2%}
            """
        )

    else:

        st.success(
            f"""
            ✅ Low Risk of Heart Disease

            Prediction Probability:
            {probability:.2%}
            """
        )

st.markdown("---")

# ==========================================
# VISUALIZATION SECTION
# ==========================================

st.subheader("📊 Dataset Visualizations")

col1, col2 = st.columns(2)

# Heart disease count
with col1:

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.countplot(
        x="target",
        data=df,
        ax=ax
    )

    ax.set_title("Heart Disease Count")
    ax.set_xlabel("Target")
    ax.set_ylabel("Count")

    st.pyplot(fig)

# Age distribution
with col2:

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(
        df["age"],
        bins=20
    )

    ax.set_title("Age Distribution")
    ax.set_xlabel("Age")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

col3, col4 = st.columns(2)

# Cholesterol distribution
with col3:

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.histplot(
        df["chol"],
        bins=20,
        ax=ax
    )

    ax.set_title(
        "Cholesterol Distribution"
    )

    st.pyplot(fig)

# Correlation heatmap
with col4:

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        df.corr(),
        annot=False,
        cmap="Blues",
        ax=ax
    )

    ax.set_title(
        "Feature Correlation Heatmap"
    )

    st.pyplot(fig)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Built with Streamlit | Logistic Regression | Heart Disease Dataset"
)