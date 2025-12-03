import streamlit as st
import pandas as pd
import joblib as jl
import numpy as np

model = jl.load("KNN_HEART.pkl")
scaler = jl.load("scaler.pkl")
expected_columns = jl.load("columns.pkl")



st.title("Heart Attack Prediction App")
st.markdown("This app predicts the presence of heart disease using KNN algorithm.")
age = st.number_input("Age", min_value=0, max_value=120, value=30)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
trestbps = st.number_input("Resting Blood Pressure (in mm Hg)", min_value=50, max_value=250, value=120)
chol = st.number_input("Serum Cholesterol (in mg/dl)", min_value=100, max_value=700, value=200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
restecg = st.selectbox("Resting Electrocardiographic Results", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"])
max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=1.0)
st_slope = st.selectbox("Slope of the Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])


if st.button("Predict"):
        raw_input = {
'Age' : age,
'RestingBP': trestbps,
'Cholesterol': chol,
'FastingBS': fasting_bs,
'MaxHR': max_hr,
'Oldpeak': oldpeak,
'Sex_' + sex: 1,
'ChestPainType_' + cp: 1,
'RestingECG_' + restecg: 1,
'ExerciseAngina_' + exercise_angina: 1,
'ST_Slope_' + st_slope: 1
        }
        input_df = pd.DataFrame([raw_input])
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[expected_columns]
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        if prediction == 1:
            st.error(" DangerZone!! you may have heart disease. Please consult a doctor.")
        else:
            st.success("you do not have heart disease.")
        
