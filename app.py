import streamlit as st
import numpy as np
import joblib

# -------------------------------------------------
# PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# -------------------------------------------------
st.set_page_config(
    page_title="ATS Detection System",
    page_icon="🧠",
    layout="centered"
)

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------
lr_model = joblib.load("lr_model.pkl")
svm_model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.title("🧠 ATS Detection System")
st.caption("Autism Trait Screening using Logistic Regression & SVM")
st.markdown("---")

# -------------------------------------------------
# MODEL SELECTION
# -------------------------------------------------
st.subheader("🔍 Model Selection")
model_choice = st.radio(
    "Choose classification model:",
    ["Logistic Regression", "Support Vector Machine (SVM)"]
)

# -------------------------------------------------
# PATIENT DETAILS
# -------------------------------------------------
st.subheader("👤 Patient Details")

age = st.number_input("Age", min_value=1, max_value=100, value=10)

gender = st.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender == "Male" else 0

# -------------------------------------------------
# AQ-10 QUESTIONS
# -------------------------------------------------
st.markdown("---")
st.subheader("📝 AQ-10 Questionnaire")
st.caption("0 = No  1 = Yes")

scores = []
for i in range(1, 11):
    scores.append(
        st.selectbox(f"A{i} Question", [0, 1], key=f"A{i}")
    )

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
if st.button("Predict ATS"):
    input_data = np.array([[ 
        scores[0], scores[1], scores[2], scores[3], scores[4],
        scores[5], scores[6], scores[7], scores[8], scores[9],
        age, gender
    ]])

    input_scaled = scaler.transform(input_data)

    if model_choice == "Logistic Regression":
        pred = lr_model.predict(input_scaled)[0]
    else:
        pred = svm_model.predict(input_scaled)[0]

    st.markdown("---")
    st.subheader("📊 Result")

    if pred == 1:
        st.error("❌ ATS HAI")
    else:
        st.success("✅ ATS NAHI HAI")

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption("Final Year Project | ATS Detection System")

