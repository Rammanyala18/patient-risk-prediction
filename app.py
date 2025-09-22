import streamlit as st
import pandas as pd
import joblib

# --- Load trained pipeline (only 20 features) ---
model = joblib.load("patient_risk_pipeline.pkl")

st.set_page_config(page_title="🏥 Patient Risk Predictor (Top 20 Features)", page_icon="💉", layout="centered")
st.title("🏥 Patient Readmission Risk Predictor")
st.write("Model trained only on the **20 most important features**.")

# --- Input fields ---

st.subheader("🏥 Hospitalization & Procedures")
num_lab_procedures = st.slider("Number of Lab Procedures", 0, 150, 40)
num_medications = st.slider("Number of Medications", 1, 50, 10)
time_in_hospital = st.slider("Time in Hospital (days)", 1, 14, 3)
num_procedures = st.slider("Number of Procedures", 0, 10, 1)
number_diagnoses = st.slider("Number of Diagnoses", 1, 20, 5)

st.subheader("🏥 Visits")
number_inpatient = st.slider("Number of Inpatient Visits", 0, 20, 0)
number_outpatient = st.slider("Number of Outpatient Visits", 0, 20, 0)
number_emergency = st.slider("Number of Emergency Visits", 0, 20, 0)

st.subheader("⚙️ Admission Info")
admission_type_id = st.number_input("Admission Type ID", min_value=1, max_value=8, step=1)
discharge_disposition_id = st.number_input("Discharge Disposition ID", min_value=1, step=1)
admission_source_id = st.number_input("Admission Source ID", min_value=1, step=1)

st.subheader("👤 Demographics")
gender = st.selectbox("Gender", ["Male", "Female"])
race = st.selectbox("Race", ["Caucasian", "AfricanAmerican", "Asian", "Hispanic", "Other"])
age = st.selectbox("Age Group", [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
])

st.subheader("💳 Payer & Specialty")
payer_code = st.selectbox("Payer Code", ["?", "MC", "HM", "BC"])  # extend as per dataset
medical_specialty = st.text_input("Medical Specialty", value="?")

st.subheader("💉 Medications")
insulin = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])

# --- Build Input DataFrame with only 20 features ---
input_data = pd.DataFrame([{
    "num_lab_procedures": num_lab_procedures,
    "num_medications": num_medications,
    "time_in_hospital": time_in_hospital,
    "number_inpatient": number_inpatient,
    "discharge_disposition_id": discharge_disposition_id,
    "num_procedures": num_procedures,
    "number_diagnoses": number_diagnoses,
    "admission_type_id": admission_type_id,
    "admission_source_id": admission_source_id,
    "number_outpatient": number_outpatient,
    "number_emergency": number_emergency,
    "gender": gender,
    "race": race,
    "medical_specialty": medical_specialty,
    "age": age,
    "payer_code": payer_code,
    "insulin": insulin
}])

# --- Prediction ---
if st.button("🔮 Predict Risk"):
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error(f"🔴 High Risk of Readmission ({prob*100:.2f}% confidence)")
    else:
        st.success(f"🟢 Low Risk of Readmission ({(1-prob)*100:.2f}% confidence)")

    with st.expander("🔍 Input Data Used for Prediction"):
        st.dataframe(input_data)
