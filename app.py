import streamlit as st
import joblib
import pandas as pd
import random

# Load model
model = joblib.load("model.pkl")

st.set_page_config(
    page_title="Breast Cancer Detection",
    page_icon="🩺",
    layout="wide"
)

# Feature names
features_names = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness',
    'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry', 'mean fractal dimension',
    'radius error', 'texture error', 'perimeter error', 'area error', 'smoothness error',
    'compactness error', 'concavity error', 'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness',
    'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension'
]

# Ready-made examples
examples = {
    "Manual Input": [1.0] * 30,

    "🟢 Benign Case - Low Risk": [
        12,14,78,450,0.09,0.08,0.05,0.02,0.18,0.06,
        0.3,1.2,2,20,0.005,0.02,0.02,0.01,0.02,0.003,
        14,18,90,600,0.12,0.15,0.10,0.05,0.25,0.08
    ],

    "🟢 Benign Case - Very Low Risk": [
        10.5,13,68,340,0.08,0.05,0.02,0.01,0.16,0.055,
        0.2,0.8,1.5,12,0.004,0.012,0.01,0.005,0.015,0.002,
        12,16,75,420,0.10,0.09,0.05,0.025,0.21,0.065
    ],

    "🟡 Medium Risk Case 1": [
        15,20,98,700,0.10,0.13,0.12,0.07,0.21,0.065,
        0.5,1.3,3.5,45,0.007,0.03,0.03,0.014,0.025,0.004,
        18,25,120,950,0.14,0.28,0.25,0.12,0.32,0.09
    ],

    "🟡 Medium Risk Case 2": [
        16,22,105,800,0.105,0.16,0.18,0.09,0.23,0.07,
        0.65,1.4,4.5,60,0.008,0.04,0.04,0.018,0.028,0.005,
        20,27,135,1200,0.145,0.35,0.35,0.18,0.35,0.10
    ],

    "🔴 Malignant Case - High Risk": [
        18,25,120,1000,0.11,0.2,0.3,0.15,0.25,0.08,
        1,1.5,7,100,0.01,0.05,0.05,0.02,0.03,0.005,
        25,30,170,2000,0.15,0.5,0.6,0.3,0.4,0.12
    ],

    "🔴 Malignant Case - Very High Risk": [
        22,30,145,1500,0.13,0.28,0.42,0.22,0.30,0.09,
        1.5,2.0,10,150,0.012,0.07,0.08,0.03,0.04,0.007,
        30,38,200,3000,0.18,0.70,0.85,0.40,0.50,0.15
    ]
}

examples_list = list(examples.values())[1:]

# Header
st.title("🩺 Breast Cancer Detection Using Machine Learning")
st.info("ℹ️ These inputs are derived from medical imaging and lab analysis systems.")
st.markdown(
    "This intelligent system predicts whether a breast tumor is **Benign** or **Malignant** "
    "based on clinical diagnostic features."
)

# Project overview
st.subheader("📌 Project Overview")
st.info(
    "This project uses Machine Learning to support early detection of breast cancer. "
    "The model analyzes tumor characteristics and provides prediction, probability, "
    "risk level, and visual explanation."
)

# Metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Used", "Logistic Regression")

with col2:
    st.metric("Accuracy", "98%")

with col3:
    st.metric("Dataset Size", "569 Samples")

# Sidebar
st.sidebar.header("🧾 Patient Diagnostic Inputs")

selected_example = st.sidebar.selectbox(
    "Choose Example",
    list(examples.keys())
)

selected_values = examples[selected_example]

# Random patient button
if st.sidebar.button("🎲 Generate Random Patient Example"):
    random_values = random.choice(examples_list)

    for i, feature in enumerate(features_names):
        st.session_state[feature] = float(random_values[i])

    # مهم: نخلي selected_example نفس اختيار القائمة عشان ما يرجعش يكتب فوق القيم
    st.session_state.selected_example = selected_example

    st.rerun()

# Auto-fill logic
if "selected_example" not in st.session_state:
    st.session_state.selected_example = selected_example

if selected_example != st.session_state.selected_example and selected_example in examples:
    for i, feature in enumerate(features_names):
        st.session_state[feature] = float(selected_values[i])

    st.session_state.selected_example = selected_example

# Inputs
input_data = []

for i, feature in enumerate(features_names):
    if feature not in st.session_state:
        st.session_state[feature] = float(selected_values[i])

    value = st.sidebar.number_input(
        feature,
        min_value=0.0,
        step=0.1,
        key=feature
    )

    input_data.append(value)

# Prediction
if st.button("🔍 Predict Result"):

    if all(v == 0 for v in input_data):
        st.warning("⚠️ Please enter valid medical values.")

    else:
        input_df = pd.DataFrame([input_data], columns=features_names)

        prediction = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0]

        malignant_prob = prob[0]
        benign_prob = prob[1]

        st.subheader("📊 Prediction Result")

        if prediction == 0:
            st.error("⚠️ Diagnosis: Malignant Tumor (Cancer Detected)")
        else:
            st.success("✅ Diagnosis: Benign Tumor (No Cancer Detected)")

        st.write(f"**Malignant Probability:** {malignant_prob:.2%}")
        st.write(f"**Benign Probability:** {benign_prob:.2%}")

        st.subheader("🚦 Risk Level")

        if malignant_prob >= 0.75:
            st.error("High Risk")
        elif malignant_prob >= 0.40:
            st.warning("Medium Risk")
        else:
            st.success("Low Risk")

        st.subheader("📈 Probability Distribution")

        chart_data = pd.DataFrame({
            "Class": ["Malignant", "Benign"],
            "Probability": [malignant_prob, benign_prob]
        })

        st.bar_chart(chart_data.set_index("Class"))

        st.subheader("🧠 Model Explanation")
        st.write(
            "The model evaluates tumor characteristics such as radius, texture, concavity, "
            "area, perimeter, and symmetry to support the prediction."
        )

        st.caption(
            "⚠️ This system is for educational purposes only and should not replace professional medical diagnosis."
        )
