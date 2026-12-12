import streamlit as st 
import requests

API_URL = "http://127.0.0.1:8000/predict-dropout"

st.title("Student Dropout Risk Dashboard")
st.write("Enter the student's first-semester information.")

age = st.number_input("Age at enrollment", min_value=16, max_value=70, value=20)
admission = st.number_input("Admission grade", min_value=0.0, max_value=200.0, value=120.0)
scholarship = st.selectbox("Scholarship holder", ["No", "Yes"])
debtor = st.selectbox("Debtor", ["No", "Yes"])
fees = st.selectbox("Tuition fees up to date", ["Yes", "No"])
enrolled = st.number_input("1st semester units enrolled", min_value=0, max_value=30, value=6)
approved = st.number_input("1st semester units approved", min_value=0, max_value=30, value=5)
grade = st.number_input("1st semester average grade", min_value=0.0, max_value=20.0, value=12.0)

if st.button("Predict"):
    payload = {
        "age_at_enrollment": age, 
        "admission_grade": admission, 
        "scholarship_holder": 1 if scholarship == "Yes" else 0,
        "debtor": 1 if debtor == "Yes" else 0,
        "tuition_fees_up_to_date": 1 if fees == "Yes" else 0,
        "units_enrolled": enrolled,
        "units_approved": approved,
        "first_sem_grade": grade,
    }

    try: 
        response = requests.post(API_URL, json=payload, timeout=10)
        st.write(response.text)
        response.raise_for_status()
        result = response.json()
    except requests.exceptions.RequestException:
        st.error("Could not reach the API. Is uvicorn running?")
    else:
        st.metric("Dropout probability", f"{result['dropout_probability']:.0%}")

        if result["risk"] == "High":
            st.error("High risk")
        elif result["risk"] == "Medium":
            st.warning("Medium risk")
        else:
            st.success("Low risk")

        st.write("Recommended action:", result["action"])