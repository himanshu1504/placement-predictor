import streamlit as st
import pandas as pd
import joblib

# Load Model
model = joblib.load("model.pkl")

st.title("🎓 Placement Prediction App")

st.write("Enter Student Details")

cgpa = st.number_input("CGPA", 0.0, 10.0, 7.0)

internships = st.number_input("Internships", 0, 10, 1)

projects = st.number_input("Projects", 0, 20, 1)

workshops = st.number_input("Workshops/Certifications", 0, 20, 1)

aptitude = st.number_input("Aptitude Test Score", 0, 100, 70)

softskills = st.slider("Soft Skills Rating", 0.0, 5.0, 3.0)

extracurricular = st.selectbox(
    "Extracurricular Activities",
    ["No", "Yes"]
)

training = st.selectbox(
    "Placement Training",
    ["No", "Yes"]
)

ssc = st.number_input("SSC Marks", 0, 100, 75)

hsc = st.number_input("HSC Marks", 0, 100, 75)

# Encoding
extra = 1 if extracurricular == "Yes" else 0
train = 1 if training == "Yes" else 0

if st.button("Predict Placement"):

    sample = pd.DataFrame({
        "CGPA": [cgpa],
        "Internships": [internships],
        "Projects": [projects],
        "Workshops/Certifications": [workshops],
        "AptitudeTestScore": [aptitude],
        "SoftSkillsRating": [softskills],
        "ExtracurricularActivities": [extra],
        "PlacementTraining": [train],
        "SSC_Marks": [ssc],
        "HSC_Marks": [hsc]
    })

    prediction = model.predict(sample)

    if prediction[0] == 1:
        st.success("Student is likely to be PLACED")
    else:
        st.error("Student is likely to be NOT PLACED")