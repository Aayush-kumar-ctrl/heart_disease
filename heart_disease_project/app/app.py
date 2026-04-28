import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# load model

base = os.path.dirname(__file__)

model = joblib.load(os.path.join(base, "..", "models", "heart_model.pkl"))
model_columns = joblib.load(os.path.join(base, "..", "models", "model_columns.pkl"))

st.title("❤️ Heart Disease Prediction System")

# User inputs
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

    # Show prediction
    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    # -------- Feature Importance Graph --------
    st.subheader("Feature Importance")

    importances = model.feature_importances_
    features = model_columns

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(by="Importance", ascending=False)

    fig, ax = plt.subplots()
    ax.barh(importance_df["Feature"], importance_df["Importance"])
    ax.set_xlabel("Importance Score")
    ax.set_title("Factors Influencing Heart Disease Prediction")
    ax.invert_yaxis()

    st.pyplot(fig)