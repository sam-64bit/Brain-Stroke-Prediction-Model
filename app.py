import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("stroke_prediction_model.pkl")

st.set_page_config(
    page_title="Brain Stroke Prediction",
    page_icon="ðŸ§ ",
    layout="centered"
)

st.title("Brain Stroke Prediction System")
st.write("Enter the patient information below to generate a model prediction.")

st.warning(
    "This application is an academic machine learning project. "
    "It is not a medical diagnosis or a substitute for professional advice."
)

# Patient information form
with st.form("stroke_prediction_form"):

    st.subheader("Personal Information")

    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=45.0
    )

    ever_married = st.selectbox(
        "Ever Married",
        ["Yes", "No"]
    )

    work_type = st.selectbox(
        "Work Type",
        ["Private", "Self-employed", "Govt_job",
         "children", "Never_worked"]
    )

    residence_type = st.selectbox(
        "Residence Type",
        ["Urban", "Rural"]
    )

    st.subheader("Medical Information")

    hypertension = st.selectbox(
        "Hypertension",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    heart_disease = st.selectbox(
        "Heart Disease",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    avg_glucose_level = st.number_input(
        "Average Glucose Level",
        min_value=0.0,
        max_value=500.0,
        value=100.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=100.0,
        value=25.0
    )

    smoking_status = st.selectbox(
        "Smoking Status",
        ["never smoked", "formerly smoked",
         "smokes", "Unknown"]
    )

    submitted = st.form_submit_button(
        "Predict Stroke"
    )

# Generate prediction
if submitted:

    patient_data = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status
    }])

    prediction = model.predict(patient_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("The model predicted: Stroke")
    else:
        st.success("The model predicted: No Stroke")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(patient_data)[0][1]

        st.metric(
            "Model-estimated Stroke Probability",
            f"{probability * 100:.2f}%"
        )

    st.caption(
        "This output is an experimental model prediction, "
        "not an individual's clinically validated stroke risk."
    )