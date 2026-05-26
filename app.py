import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Title
st.title("Student Performance Prediction Dashboard")

st.write("Enter student details to predict Math Score")

# User Inputs
gender = st.selectbox(
    "Gender",
    ["male", "female"]
)

race_ethnicity = st.selectbox(
    "Race/Ethnicity",
    ["group A", "group B", "group C", "group D", "group E"]
)

parental_level_of_education = st.selectbox(
    "Parental Level of Education",
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.selectbox(
    "Lunch",
    ["standard", "free/reduced"]
)

test_preparation_course = st.selectbox(
    "Test Preparation Course",
    ["none", "completed"]
)

reading_score = st.slider(
    "Reading Score",
    0, 100, 70
)

writing_score = st.slider(
    "Writing Score",
    0, 100, 70
)

# Prediction
if st.button("Predict Math Score"):

    input_data = pd.DataFrame({
        "gender": [gender],
        "race_ethnicity": [race_ethnicity],
        "parental_level_of_education": [parental_level_of_education],
        "lunch": [lunch],
        "test_preparation_course": [test_preparation_course],
        "reading_score": [reading_score],
        "writing_score": [writing_score]
    })

    prediction = model.predict(input_data)

    predicted_score = prediction[0]

    st.success(f"Predicted Math Score: {predicted_score:.2f}")

    # Graph 1
    st.subheader("Score Comparison")

    scores = {
        "Reading Score": reading_score,
        "Writing Score": writing_score,
        "Predicted Math Score": predicted_score
    }

    fig, ax = plt.subplots()

    ax.bar(scores.keys(), scores.values())

    ax.set_ylabel("Scores")
    ax.set_title("Student Performance Analysis")

    st.pyplot(fig)

    # Graph 2
    st.subheader("Performance Pie Chart")

    labels = ["Reading", "Writing", "Math Prediction"]
    values = [reading_score, writing_score, predicted_score]

    fig2, ax2 = plt.subplots()

    ax2.pie(values, labels=labels, autopct='%1.1f%%')

    st.pyplot(fig2)