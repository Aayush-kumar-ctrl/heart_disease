import streamlit as st
import pandas as pd
import joblib

# load model
model = joblib.load("models/heart_model.pkl")
model_columns = joblib.load("models/model_columns.pkl")

st.title("❤️ Heart Disease Prediction App")

age = st.number_input("Age")
chol = st.number_input("Cholesterol")
bp = st.number_input("Blood Pressure")
hr = st.number_input("Heart Rate")
exercise = st.number_input("Exercise Hours")
stress = st.number_input("Stress Level")
sugar = st.number_input("Blood Sugar")

if st.button("Predict"):

    input_data = {
        "Age": age,
        "Cholesterol": chol,
        "Blood_Pressure": bp,
        "Heart_Rate": hr,
        "Exercise_Hours": exercise,
        "Stress_Level": stress,
        "Blood_Sugar": sugar
    }

    df = pd.DataFrame([input_data])

    df = df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(df)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")