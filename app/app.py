import streamlit as st
import joblib
import pandas as pd

model = joblib.load("models/model.pkl")

st.title("Student Performance Predictor")

gender = st.selectbox("Gender", ["male", "female"])

race = st.selectbox(
    "Race/Ethnicity",
    ["group A", "group B", "group C", "group D", "group E"]
)

parent_edu = st.selectbox(
    "Parental Education",
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.selectbox("Lunch", ["standard", "free/reduced"])

prep = st.selectbox(
    "Test Preparation Course",
    ["none", "completed"]
)

math = st.slider("Math Score", 0, 100, 50)
reading = st.slider("Reading Score", 0, 100, 50)
writing = st.slider("Writing Score", 0, 100, 50)

if st.button("Predict"):

    input_data = pd.DataFrame([{
        "gender": gender,
        "race/ethnicity": race,
        "parental level of education": parent_edu,
        "lunch": lunch,
        "test preparation course": prep,
        "math score": math,
        "reading score": reading,
        "writing score": writing
    }])

    prediction = model.predict(input_data)

    st.success(f"Predicted Performance: {prediction[0]}")