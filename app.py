
import streamlit as st
import numpy as np
import pandas as pd
import pickle

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------
# 2. Application Heading
# --------------------------------

st.title("🩺 Diabetes Prediction System")

st.write(
    "A machine learning application for diabetes "
    "classification using Logistic Regression "
    "and Random Forest. This application was created as part of the Introduction to Biomedical" \
    "Informatics course at the School of Computing, Amrita Vishwa Vidyapeetham, Amritapuri Campus. The application is intended for educational purposes only and should not be used for medical diagnosis or treatment."
)

st.info(
    "Enter the required health attributes and "
    "select a machine learning model to generate "
    "a prediction."
)

# --------------------------------
# 3. Load Trained Models
# --------------------------------

@st.cache_resource
def load_models():

    with open("random_forest_model.pkl", "rb") as file:
        random_forest_model = pickle.load(file)

    return random_forest_model


random_forest_model = load_models()

model = random_forest_model

# --------------------------------
# 5. User Input Section
# --------------------------------

st.subheader("Enter Health Attributes")

col1, col2 = st.columns(2)

with col1:

    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        value=1,
        step=1
    )

    glucose = st.number_input(
        "Glucose",
        min_value=0.0,
        value=120.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0.0,
        value=70.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0.0,
        value=20.0
    )

with col2:

    insulin = st.number_input(
        "Insulin",
        min_value=0.0,
        value=79.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        value=25.0
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        value=0.5
    )

    age = st.number_input(
        "Age",
        min_value=1,
        value=30,
        step=1
    )

# --------------------------------
# 6. Prediction
# --------------------------------

if st.button("Predict Diabetes", type="primary"):

    # Arrange input in the same order
    # as the model training dataset

    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]
    )

    # Generate prediction

    prediction = model.predict(input_data.to_numpy())[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("Prediction: Diabetes")

        st.write(
            "The selected model predicts class 1 "
            "(diabetes)."
        )

    else:

        st.success("Prediction: No Diabetes")

        st.write(
            "The selected model predicts class 0 "
            "(no diabetes)."
        )

    # Display prediction probability if supported

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data.to_numpy())[0]

        st.write("### Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Class": ["No Diabetes", "Diabetes"],
            "Probability (%)": probabilities * 100
        })

        st.dataframe(
            probability_df,
            hide_index=True,
            width="stretch"
        )

        st.write(
            f"Estimated probability of diabetes: "
            f"**{probabilities[1] * 100:.2f}%**"
        )

# --------------------------------
# 7. Footer
# --------------------------------

st.divider()

st.caption(
    "Educational machine learning demonstration. "
    "This application is not a medical diagnostic tool."
)
